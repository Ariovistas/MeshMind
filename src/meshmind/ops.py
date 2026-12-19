"""Workspace operations: integrity check, garbage collection, backup and restore (plan C18).

* ``fsck`` re-hashes every stored object and checks every reference (artifact -> blob, revision -> parent,
  asset -> active revision, export -> bundle). It never repairs anything on its own.
* ``gc`` finds blob rows nothing references (no artifact, export, or pin) and orphan object files. It is a
  dry run unless ``apply`` is set, and it never touches a referenced or pinned blob.
* ``backup`` writes a ZIP with a consistent SQLite snapshot (SQLite's online backup API), every object, and
  a manifest of digests. ``verify_backup`` checks it without restoring. ``restore`` only writes into an empty
  directory and runs ``fsck`` before reporting success.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path

from . import __version__
from .canonical import canonical_json, sha256
from .errors import Conflict, InvalidInput
from .store import SCHEMA_VERSION, Workspace

BACKUP_FORMAT = "meshmind-backup-v1"


def fsck(ws: Workspace) -> dict:
    problems: list[dict] = []
    con = ws.connect()
    try:
        blobs = [dict(r) for r in con.execute("SELECT sha256, bytes, relative_object_path FROM blob")]
        known = {b["sha256"] for b in blobs}
        for b in blobs:
            p = ws.root / b["relative_object_path"]
            if not p.is_file():
                problems.append({"code": "blob.missing_file", "ref": b["sha256"]})
                continue
            data = p.read_bytes()
            if len(data) != b["bytes"] or sha256(data) != b["sha256"]:
                problems.append({"code": "blob.corrupt", "ref": b["sha256"]})
        for r in con.execute("SELECT revision_id, role, blob_sha256 FROM artifact"):
            if r["blob_sha256"] not in known:
                problems.append({"code": "artifact.dangling", "ref": f"{r['revision_id']}/{r['role']}"})
        revs = {r["id"]: r for r in con.execute("SELECT id, asset_id, parent_ids FROM revision")}
        for rid, r in revs.items():
            for p in json.loads(r["parent_ids"]):
                if p not in revs:
                    problems.append({"code": "revision.parent_missing", "ref": rid})
        for a in con.execute("SELECT id, active_revision FROM asset"):
            ar = a["active_revision"]
            if ar is not None and (ar not in revs or revs[ar]["asset_id"] != a["id"]):
                problems.append({"code": "asset.bad_pointer", "ref": a["id"]})
        for e in con.execute("SELECT id, bundle_sha256 FROM export"):
            if e["bundle_sha256"] not in known:
                problems.append({"code": "export.bundle_missing", "ref": e["id"]})
        integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            problems.append({"code": "sqlite.integrity", "ref": integrity[:200]})
    finally:
        con.close()
    return {"ok": not problems, "blobs_checked": len(blobs), "revisions": len(revs), "problems": problems}


def gc(ws: Workspace, *, apply: bool = False, grace_seconds: float = 3600) -> dict:
    files = ws.gc(grace_seconds=grace_seconds, apply=apply)
    con = ws.connect()
    try:
        rows = [dict(r) for r in con.execute(
            "SELECT sha256, bytes, relative_object_path, created_at FROM blob WHERE sha256 NOT IN "
            "(SELECT blob_sha256 FROM artifact) AND sha256 NOT IN (SELECT bundle_sha256 FROM export) "
            "AND sha256 NOT IN (SELECT blob_sha256 FROM pin)")]
    finally:
        con.close()
    now = time.time()
    unreferenced = [r for r in rows if now - r["created_at"] > grace_seconds]
    if apply and unreferenced:
        with ws.tx() as con:
            for r in unreferenced:
                con.execute("DELETE FROM blob WHERE sha256=? AND sha256 NOT IN (SELECT blob_sha256 FROM artifact) "
                            "AND sha256 NOT IN (SELECT bundle_sha256 FROM export) "
                            "AND sha256 NOT IN (SELECT blob_sha256 FROM pin)", (r["sha256"],))
        for r in unreferenced:
            p = ws.root / r["relative_object_path"]
            if p.exists():
                os.chmod(p, 0o644)
                p.unlink()
    return {"dry_run": not apply, "unreferenced_blobs": [r["sha256"] for r in unreferenced],
            "bytes_reclaimable": sum(r["bytes"] for r in unreferenced), **files}


def pin(ws: Workspace, digest: str, reason: str) -> None:
    ws.get_blob(digest, verify=False)
    with ws.tx() as con:
        con.execute("INSERT OR REPLACE INTO pin VALUES (?,?,?)", (digest, reason[:200], time.time()))


def unpin(ws: Workspace, digest: str) -> bool:
    with ws.tx() as con:
        return con.execute("DELETE FROM pin WHERE blob_sha256=?", (digest,)).rowcount == 1


def _snapshot_db(ws: Workspace) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        dst_path = Path(d) / "snap.sqlite3"
        src = sqlite3.connect(ws.db_path)
        dst = sqlite3.connect(dst_path)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        return dst_path.read_bytes()


def backup(ws: Workspace, out_path: str | os.PathLike) -> dict:
    check = fsck(ws)
    if not check["ok"]:
        raise Conflict("backup.unhealthy", "The workspace failed its integrity check; fix it before backing up.",
                       detail=check)
    db = _snapshot_db(ws)
    files = {"meshmind.sqlite3": sha256(db)}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("meshmind.sqlite3", db)
        for p in sorted(ws.objects.glob("*/*")):
            rel = f"objects/{p.parent.name}/{p.name}"
            data = p.read_bytes()
            files[rel] = sha256(data)
            z.writestr(rel, data)
        manifest = {"format": BACKUP_FORMAT, "generator": f"MeshMind {__version__}", "schema_version": SCHEMA_VERSION,
                    "created_at": time.time(), "files": files}
        z.writestr("backup_manifest.json", canonical_json(manifest))
    os.replace(tmp, out)
    return {"path": str(out), "files": len(files), "bytes": out.stat().st_size, "sha256": sha256(out.read_bytes())}


def verify_backup(path: str | os.PathLike) -> dict:
    problems: list[str] = []
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        return {"ok": False, "problems": ["not a readable ZIP"]}
    with z:
        names = set(z.namelist())
        if "backup_manifest.json" not in names:
            return {"ok": False, "problems": ["no backup_manifest.json"]}
        manifest = json.loads(z.read("backup_manifest.json"))
        if manifest.get("format") != BACKUP_FORMAT:
            problems.append("unknown backup format")
        if int(manifest.get("schema_version", 0)) > SCHEMA_VERSION:
            problems.append("backup is from a newer MeshMind schema")
        listed = set(manifest.get("files", {}))
        for name in names - listed - {"backup_manifest.json"}:
            problems.append(f"unlisted entry {name}")
        for name, digest in manifest.get("files", {}).items():
            if ".." in name or name.startswith("/") or not (name == "meshmind.sqlite3" or name.startswith("objects/")):
                problems.append(f"unsafe entry name {name}")
                continue
            if name not in names:
                problems.append(f"missing {name}")
            elif sha256(z.read(name)) != digest:
                problems.append(f"digest mismatch {name}")
            elif name.startswith("objects/") and name.rsplit("/", 1)[-1] != digest:
                problems.append(f"object name does not match content {name}")
    return {"ok": not problems, "problems": problems, "files": len(manifest.get("files", {}))}


def restore(path: str | os.PathLike, dest: str | os.PathLike) -> dict:
    v = verify_backup(path)
    if not v["ok"]:
        raise InvalidInput("restore.bad_backup", "The backup failed verification; nothing was restored.", detail=v)
    target = Path(dest)
    if target.exists() and any(target.iterdir()):
        raise Conflict("restore.not_empty", "Restore only writes into a new or empty directory.")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name == "backup_manifest.json":
                continue
            out = target / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(name))
            if name.startswith("objects/"):
                os.chmod(out, 0o444)
    ws = Workspace.open(target, create=False)
    check = fsck(ws)
    return {"restored_to": str(target), "fsck": check}

