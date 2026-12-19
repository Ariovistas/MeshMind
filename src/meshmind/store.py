"""Workspace: SQLite metadata + a content-addressed, immutable blob store (plan S04 / DATA and STORAGE).

Write path for every blob: reserve intent -> write to a random staging file -> hash -> fsync -> rename
into objects/<2-hex>/<sha256> on the same volume -> only then insert the database row. A crash between
rename and commit leaves an unreferenced object (found by `gc`), never a committed row that points at a
missing or half-written file. Revisions, blobs and artifacts are immutable: SQLite triggers refuse updates.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .canonical import sha256
from .errors import Conflict, InvalidInput, NotFound

SCHEMA = [
    (
        1,
        """
        CREATE TABLE project (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, profile_id TEXT NOT NULL,
            created_at REAL NOT NULL, settings_version INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE blob (
            sha256 TEXT PRIMARY KEY, bytes INTEGER NOT NULL, mime TEXT NOT NULL,
            relative_object_path TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'committed', created_at REAL NOT NULL
        );
        CREATE TABLE asset (
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES project(id), title TEXT NOT NULL,
            active_revision TEXT, version INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL
        );
        CREATE TABLE revision (
            id TEXT PRIMARY KEY, asset_id TEXT NOT NULL REFERENCES asset(id), parent_ids TEXT NOT NULL,
            recipe_hash TEXT NOT NULL, source_kind TEXT NOT NULL, meta TEXT NOT NULL, created_at REAL NOT NULL
        );
        CREATE TABLE artifact (
            revision_id TEXT NOT NULL REFERENCES revision(id), role TEXT NOT NULL,
            blob_sha256 TEXT NOT NULL REFERENCES blob(sha256), schema_version INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (revision_id, role)
        );
        CREATE TABLE job (
            id TEXT PRIMARY KEY, asset_id TEXT NOT NULL REFERENCES asset(id), stage TEXT NOT NULL,
            input_digest TEXT NOT NULL, idempotency_key TEXT, state TEXT NOT NULL, attempt_no INTEGER NOT NULL DEFAULT 0,
            lease_token TEXT, deadline REAL, error_code TEXT, error_message TEXT, result_revision TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0, params TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL
        );
        CREATE UNIQUE INDEX job_idem ON job(stage, idempotency_key) WHERE idempotency_key IS NOT NULL;
        CREATE TABLE job_event (
            job_id TEXT NOT NULL REFERENCES job(id), seq INTEGER NOT NULL, state TEXT NOT NULL,
            attempt_no INTEGER NOT NULL, note TEXT, at REAL NOT NULL, PRIMARY KEY (job_id, seq)
        );
        CREATE TABLE review (
            id TEXT PRIMARY KEY, revision_id TEXT NOT NULL REFERENCES revision(id), reviewer TEXT NOT NULL,
            decision TEXT NOT NULL CHECK (decision IN ('approve','reject')), report_hash TEXT NOT NULL,
            note TEXT, created_at REAL NOT NULL
        );
        CREATE TABLE export (
            id TEXT PRIMARY KEY, revision_id TEXT NOT NULL REFERENCES revision(id), profile_hash TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL, bundle_sha256 TEXT NOT NULL REFERENCES blob(sha256),
            verification_state TEXT NOT NULL, verification TEXT, created_at REAL NOT NULL
        );
        CREATE TRIGGER revision_immutable BEFORE UPDATE ON revision BEGIN SELECT RAISE(ABORT, 'revision is immutable'); END;
        CREATE TRIGGER revision_nodelete BEFORE DELETE ON revision BEGIN SELECT RAISE(ABORT, 'revision is immutable'); END;
        CREATE TRIGGER artifact_immutable BEFORE UPDATE ON artifact BEGIN SELECT RAISE(ABORT, 'artifact is immutable'); END;
        CREATE TRIGGER blob_immutable BEFORE UPDATE OF sha256, bytes, relative_object_path ON blob
            BEGIN SELECT RAISE(ABORT, 'blob is immutable'); END;
        """,
    ),
    (
        2,
        """
        ALTER TABLE project ADD COLUMN archived INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE asset ADD COLUMN archived INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE job ADD COLUMN depends_on TEXT REFERENCES job(id);
        CREATE TABLE event_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, asset_id TEXT, stage TEXT,
            state TEXT NOT NULL, attempt_no INTEGER NOT NULL, note TEXT, at REAL NOT NULL
        );
        CREATE TABLE device_reservation (
            device TEXT PRIMARY KEY, job_id TEXT NOT NULL, token TEXT NOT NULL, reserved_at REAL NOT NULL
        );
        CREATE TABLE style_preset (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL,
            preset_hash TEXT NOT NULL, created_at REAL NOT NULL, UNIQUE(name, version)
        );
        CREATE TABLE pointer_event (
            id INTEGER PRIMARY KEY AUTOINCREMENT, asset_id TEXT NOT NULL REFERENCES asset(id),
            from_revision TEXT, to_revision TEXT NOT NULL, reason TEXT NOT NULL, at REAL NOT NULL
        );
        CREATE TABLE pin (
            blob_sha256 TEXT PRIMARY KEY REFERENCES blob(sha256), reason TEXT NOT NULL, at REAL NOT NULL
        );
        CREATE TRIGGER preset_immutable BEFORE UPDATE ON style_preset BEGIN SELECT RAISE(ABORT, 'preset versions are immutable'); END;
        """,
    ),
    (
        3,
        """
        ALTER TABLE review ADD COLUMN override INTEGER NOT NULL DEFAULT 0;
        CREATE TABLE engine_check (
            id TEXT PRIMARY KEY, export_id TEXT NOT NULL REFERENCES export(id), engine TEXT NOT NULL,
            engine_version TEXT, status TEXT NOT NULL CHECK (status IN ('pass','fail','unknown')),
            detail TEXT, at REAL NOT NULL
        );
        """,
    ),
]

SCHEMA_VERSION = SCHEMA[-1][0]


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(6)}"


class Workspace:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.objects = self.root / "objects"
        self.staging = self.root / "staging"
        self.db_path = self.root / "meshmind.sqlite3"

    # ------------------------------------------------------------------ setup

    @classmethod
    def open(cls, root: str | os.PathLike, create: bool = True) -> Workspace:
        ws = cls(root)
        if not ws.db_path.exists():
            if not create:
                raise InvalidInput("workspace.missing", "No workspace here. Run `meshmind init` first.")
            ws.root.mkdir(parents=True, exist_ok=True)
        ws.objects.mkdir(parents=True, exist_ok=True)
        ws.staging.mkdir(parents=True, exist_ok=True)
        ws._migrate()
        return ws

    def connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=10, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
        con.execute("PRAGMA synchronous = FULL")
        return con

    @contextmanager
    def tx(self):
        con = self.connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def _migrate(self) -> None:
        con = self.connect()
        try:
            con.execute("CREATE TABLE IF NOT EXISTS migration (version INTEGER PRIMARY KEY, applied_at REAL NOT NULL)")
            have = {r[0] for r in con.execute("SELECT version FROM migration")}
            newer = [v for v in have if v > SCHEMA_VERSION]
            if newer:
                raise InvalidInput("workspace.too_new", f"This workspace uses schema v{max(newer)}; upgrade MeshMind.")
            for version, sql in SCHEMA:
                if version in have:
                    continue
                con.executescript("BEGIN;" + sql + f"INSERT INTO migration VALUES ({version}, {time.time()});COMMIT;")
        finally:
            con.close()

    # ------------------------------------------------------------------ blobs

    def object_path(self, digest: str) -> Path:
        return self.objects / digest[:2] / digest

    def put_blob(self, data: bytes, mime: str) -> str:
        digest = sha256(data)
        final = self.object_path(digest)
        if not final.exists():
            tmp = self.staging / f"{secrets.token_hex(8)}.part"
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp, final)
            os.chmod(final, 0o444)
        with self.tx() as con:
            con.execute(
                "INSERT OR IGNORE INTO blob(sha256, bytes, mime, relative_object_path, created_at) VALUES (?,?,?,?,?)",
                (digest, len(data), mime, str(final.relative_to(self.root)), time.time()),
            )
        return digest

    def get_blob(self, digest: str, verify: bool = True) -> bytes:
        con = self.connect()
        try:
            row = con.execute("SELECT * FROM blob WHERE sha256=?", (digest,)).fetchone()
        finally:
            con.close()
        if row is None:
            raise NotFound("blob.not_found", "No such artifact.")
        data = (self.root / row["relative_object_path"]).read_bytes()
        if verify and sha256(data) != digest:
            raise Conflict("blob.corrupt", "Stored artifact failed its hash check.")
        return data

    def gc(self, grace_seconds: float = 3600, apply: bool = False) -> dict:
        """Find objects with no blob row (orphans from interrupted writes) and stale staging files."""
        con = self.connect()
        try:
            known = {r[0] for r in con.execute("SELECT sha256 FROM blob")}
        finally:
            con.close()
        now = time.time()
        orphans, staging = [], []
        for p in self.objects.glob("*/*"):
            if p.name not in known and now - p.stat().st_mtime > grace_seconds:
                orphans.append(p)
        for p in self.staging.glob("*.part"):
            if now - p.stat().st_mtime > grace_seconds:
                staging.append(p)
        if apply:
            for p in orphans + staging:
                os.chmod(p, 0o644)
                p.unlink()
        return {"orphan_objects": [p.name for p in orphans], "stale_staging": [p.name for p in staging], "deleted": apply}

    # ------------------------------------------------------------------ projects, assets, revisions

    def create_project(self, name: str, profile_id: str) -> str:
        pid = new_id("prj")
        with self.tx() as con:
            con.execute("INSERT INTO project(id, name, profile_id, created_at) VALUES (?,?,?,?)",
                        (pid, name[:200], profile_id, time.time()))
        return pid

    def get_project(self, pid: str) -> dict:
        con = self.connect()
        try:
            row = con.execute("SELECT * FROM project WHERE id=?", (pid,)).fetchone()
        finally:
            con.close()
        if row is None:
            raise NotFound("project.not_found", "No such project.")
        return dict(row)

    def list_projects(self, include_archived: bool = False) -> list[dict]:
        con = self.connect()
        try:
            q = "SELECT * FROM project" + ("" if include_archived else " WHERE archived=0") + " ORDER BY created_at"
            return [dict(r) for r in con.execute(q)]
        finally:
            con.close()

    def rename_project(self, pid: str, name: str) -> dict:
        name = name.strip()
        if not name:
            raise InvalidInput("project.name", "Name cannot be empty.")
        self.get_project(pid)
        with self.tx() as con:
            con.execute("UPDATE project SET name=? WHERE id=?", (name[:200], pid))
        return self.get_project(pid)

    def archive_project(self, pid: str, archived: bool = True) -> dict:
        """Archive hides a project from default lists. It never deletes revisions or blobs."""
        self.get_project(pid)
        with self.tx() as con:
            con.execute("UPDATE project SET archived=? WHERE id=?", (1 if archived else 0, pid))
        return self.get_project(pid)

    def rename_asset(self, aid: str, title: str) -> dict:
        title = title.strip()
        if not title:
            raise InvalidInput("asset.title", "Title cannot be empty.")
        self.get_asset(aid)
        with self.tx() as con:
            con.execute("UPDATE asset SET title=? WHERE id=?", (title[:200], aid))
        return self.get_asset(aid)

    def archive_asset(self, aid: str, archived: bool = True) -> dict:
        self.get_asset(aid)
        with self.tx() as con:
            con.execute("UPDATE asset SET archived=? WHERE id=?", (1 if archived else 0, aid))
        return self.get_asset(aid)

    def set_active(self, aid: str, rid: str, expected_version: int, reason: str = "restore") -> dict:
        """Move the active pointer to an existing revision of this asset (compare-and-set). Pointer only:
        no revision or blob is touched, so a restore can itself be undone."""
        with self.tx() as con:
            asset = con.execute("SELECT * FROM asset WHERE id=?", (aid,)).fetchone()
            if asset is None:
                raise NotFound("asset.not_found", "No such asset.")
            rev = con.execute("SELECT asset_id FROM revision WHERE id=?", (rid,)).fetchone()
            if rev is None or rev["asset_id"] != aid:
                raise NotFound("revision.not_found", "That revision does not belong to this asset.")
            cur = con.execute("UPDATE asset SET active_revision=?, version=version+1 WHERE id=? AND version=?",
                              (rid, aid, int(expected_version)))
            if cur.rowcount != 1:
                raise Conflict("asset.stale_version", "The asset changed since you looked; reload and retry.")
            con.execute("INSERT INTO pointer_event(asset_id, from_revision, to_revision, reason, at) VALUES (?,?,?,?,?)",
                        (aid, asset["active_revision"], rid, reason[:40], time.time()))
        return self.get_asset(aid)

    def pointer_history(self, aid: str) -> list[dict]:
        con = self.connect()
        try:
            return [dict(r) for r in con.execute("SELECT * FROM pointer_event WHERE asset_id=? ORDER BY id", (aid,))]
        finally:
            con.close()

    def revision_graph(self, aid: str) -> dict:
        """Nodes and parent edges of an asset's immutable revision DAG (for the studio's history view)."""
        asset = self.get_asset(aid)
        revs = self.list_revisions(aid)
        nodes = [{"id": r["id"], "source_kind": r["source_kind"], "created_at": r["created_at"],
                  "active": r["id"] == asset["active_revision"], "triangles": (r["meta"].get("stats") or {}).get("triangles"),
                  "approved": bool(r["reviews"]) and r["reviews"][-1]["decision"] == "approve"} for r in revs]
        edges = [{"from": p, "to": r["id"]} for r in revs for p in r["parent_ids"]]
        return {"asset": asset, "nodes": nodes, "edges": edges}

    def create_asset(self, project_id: str, title: str) -> str:
        self.get_project(project_id)
        aid = new_id("ast")
        with self.tx() as con:
            con.execute("INSERT INTO asset(id, project_id, title, created_at) VALUES (?,?,?,?)",
                        (aid, project_id, title[:200], time.time()))
        return aid

    def get_asset(self, aid: str) -> dict:
        con = self.connect()
        try:
            row = con.execute("SELECT * FROM asset WHERE id=?", (aid,)).fetchone()
        finally:
            con.close()
        if row is None:
            raise NotFound("asset.not_found", "No such asset.")
        return dict(row)

    def list_assets(self, project_id: str | None = None, include_archived: bool = False) -> list[dict]:
        con = self.connect()
        arch = "" if include_archived else " AND archived=0"
        try:
            if project_id:
                rows = con.execute("SELECT * FROM asset WHERE project_id=?" + arch + " ORDER BY created_at", (project_id,))
            else:
                rows = con.execute("SELECT * FROM asset WHERE 1=1" + arch + " ORDER BY created_at")
            return [dict(r) for r in rows]
        finally:
            con.close()

    def add_revision(self, asset_id: str, parent_ids: list[str], recipe_hash: str, source_kind: str, meta: dict,
                     artifacts: dict[str, str], *, expected_version: int | None = None, activate: bool = True) -> str:
        """Insert an immutable revision whose artifacts are already durable blobs, and optionally move the
        asset's active pointer with compare-and-set on the asset version."""
        with self.tx() as con:
            return insert_revision(con, asset_id, parent_ids, recipe_hash, source_kind, meta, artifacts,
                                   expected_version=expected_version, activate=activate)

    def get_revision(self, rid: str) -> dict:
        con = self.connect()
        try:
            row = con.execute("SELECT * FROM revision WHERE id=?", (rid,)).fetchone()
            if row is None:
                raise NotFound("revision.not_found", "No such revision.")
            arts = {r["role"]: r["blob_sha256"] for r in con.execute("SELECT * FROM artifact WHERE revision_id=?", (rid,))}
            reviews = [dict(r) for r in con.execute("SELECT * FROM review WHERE revision_id=? ORDER BY created_at", (rid,))]
        finally:
            con.close()
        d = dict(row)
        d["parent_ids"] = json.loads(d["parent_ids"])
        d["meta"] = json.loads(d["meta"])
        d["artifacts"] = arts
        d["reviews"] = reviews
        return d

    def list_revisions(self, asset_id: str) -> list[dict]:
        con = self.connect()
        try:
            ids = [r[0] for r in con.execute("SELECT id FROM revision WHERE asset_id=? ORDER BY created_at, rowid", (asset_id,))]
        finally:
            con.close()
        return [self.get_revision(i) for i in ids]

    def artifact(self, rid: str, role: str) -> bytes:
        rev = self.get_revision(rid)
        if role not in rev["artifacts"]:
            raise NotFound("artifact.not_found", f"Revision has no '{role}' artifact.")
        return self.get_blob(rev["artifacts"][role])

    # ------------------------------------------------------------------ reviews and exports

    def add_review(self, rid: str, decision: str, report_hash: str, reviewer: str, note: str = "",
                   override: bool = False) -> str:
        if decision not in ("approve", "reject"):
            raise InvalidInput("review.decision", "Decision must be 'approve' or 'reject'.")
        rev = self.get_revision(rid)
        actual = rev["artifacts"].get("report")
        if actual is None or actual != report_hash:
            raise Conflict("review.stale_report", "That report is not the one stored for this revision; reload it.")
        vid = new_id("rvw")
        with self.tx() as con:
            con.execute("INSERT INTO review(id, revision_id, reviewer, decision, report_hash, note, created_at, override) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (vid, rid, reviewer[:80], decision, report_hash, note[:500], time.time(), int(bool(override))))
        return vid

    def add_export(self, rid: str, profile_hash: str, manifest_sha: str, bundle_sha: str, state: str, verification: dict) -> str:
        eid = new_id("exp")
        with self.tx() as con:
            con.execute("INSERT INTO export VALUES (?,?,?,?,?,?,?,?)",
                        (eid, rid, profile_hash, manifest_sha, bundle_sha, state, json.dumps(verification), time.time()))
        return eid

    def get_export(self, eid: str) -> dict:
        con = self.connect()
        try:
            row = con.execute("SELECT * FROM export WHERE id=?", (eid,)).fetchone()
        finally:
            con.close()
        if row is None:
            raise NotFound("export.not_found", "No such export.")
        d = dict(row)
        d["verification"] = json.loads(d["verification"] or "{}")
        return d

    def add_engine_check(self, eid: str, engine: str, version: str, status: str, detail: str) -> str:
        cid = new_id("eng")
        self.get_export(eid)
        with self.tx() as con:
            con.execute("INSERT INTO engine_check VALUES (?,?,?,?,?,?,?)",
                        (cid, eid, engine[:20], (version or "")[:80], status, (detail or "")[:2000], time.time()))
        return cid

    def engine_checks(self, eid: str) -> list[dict]:
        con = self.connect()
        try:
            return [dict(r) for r in con.execute("SELECT * FROM engine_check WHERE export_id=? ORDER BY at", (eid,))]
        finally:
            con.close()

    def list_exports(self, rid: str | None = None) -> list[dict]:
        con = self.connect()
        try:
            q = "SELECT id FROM export" + (" WHERE revision_id=?" if rid else "") + " ORDER BY created_at"
            ids = [r[0] for r in con.execute(q, (rid,) if rid else ())]
        finally:
            con.close()
        return [self.get_export(i) for i in ids]


def insert_revision(con: sqlite3.Connection, asset_id: str, parent_ids: list[str], recipe_hash: str, source_kind: str,
                    meta: dict, artifacts: dict[str, str], *, expected_version: int | None = None,
                    activate: bool = True) -> str:
    """Revision insert inside the caller's transaction (used by the job publisher for one atomic commit)."""
    rid = new_id("rev")
    asset = con.execute("SELECT * FROM asset WHERE id=?", (asset_id,)).fetchone()
    if asset is None:
        raise NotFound("asset.not_found", "No such asset.")
    for p in parent_ids:
        if con.execute("SELECT 1 FROM revision WHERE id=?", (p,)).fetchone() is None:
            raise NotFound("revision.parent_missing", "Parent revision does not exist.")
    for digest in artifacts.values():
        if con.execute("SELECT 1 FROM blob WHERE sha256=?", (digest,)).fetchone() is None:
            raise Conflict("blob.not_durable", "Artifact blob was not durably stored before commit.")
    con.execute(
        "INSERT INTO revision VALUES (?,?,?,?,?,?,?)",
        (rid, asset_id, json.dumps(parent_ids), recipe_hash, source_kind, json.dumps(meta, sort_keys=True), time.time()),
    )
    for role, digest in artifacts.items():
        con.execute("INSERT INTO artifact(revision_id, role, blob_sha256) VALUES (?,?,?)", (rid, role, digest))
    if activate:
        ev = asset["version"] if expected_version is None else expected_version
        cur = con.execute("UPDATE asset SET active_revision=?, version=version+1 WHERE id=? AND version=?", (rid, asset_id, ev))
        if cur.rowcount != 1:
            raise Conflict("asset.stale_version", "The asset changed since you looked; reload and retry.")
        con.execute("INSERT INTO pointer_event(asset_id, from_revision, to_revision, reason, at) VALUES (?,?,?,?,?)",
                    (asset_id, asset["active_revision"], rid, f"new {source_kind}"[:40], time.time()))
    return rid
