"""Model registry and hardware admission (plan C03).

Only a registered model profile whose license is cleared, whose weight files match pinned digests and
whose worker host has enough free GPU memory may run. Anything else is refused *before* a job is
dispatched, with an actionable list of blockers. There is no silent fallback to a different model, a
lower resolution, CPU emulation or a paid service.

Built-in profiles live in `meshmind/models/*.json`. Operators add their own (with real digests) in
`<workspace>/models/*.json`; a workspace profile with the same id overrides the built-in one.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from importlib import resources
from pathlib import Path

from .errors import Conflict, InvalidInput, NotFound, WorkerUnavailable
from .store import Workspace

CLEARED = ("cleared", "test-only")
REQUIRED = ("id", "stage", "model", "model_revision", "ai_generated", "requires_gpu", "min_vram_mb",
            "license_status", "weights")
STAGES = ("concept", "image_to_3d")


def _validate(p: dict, where: str) -> dict:
    missing = [k for k in REQUIRED if k not in p]
    if missing:
        raise InvalidInput("registry.invalid", f"Model profile {where} is missing {', '.join(missing)}.")
    if p["stage"] not in STAGES:
        raise InvalidInput("registry.invalid", f"Model profile {where} has an unknown stage.")
    if not isinstance(p["weights"], list):
        raise InvalidInput("registry.invalid", f"Model profile {where}: weights must be a list.")
    for w in p["weights"]:
        path = str(w.get("path", ""))
        if not path or path.startswith(("/", "\\")) or ".." in Path(path).parts:
            raise InvalidInput("registry.invalid", f"Model profile {where}: weight paths must be relative.")
    return p


def load_profiles(ws: Workspace | None = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted(resources.files("meshmind").joinpath("models").iterdir(), key=lambda x: x.name):
        if f.name.endswith(".json"):
            p = _validate(json.loads(f.read_text(encoding="utf-8")), f.name)
            out[p["id"]] = dict(p, source="built-in")
    if ws is not None:
        local = ws.root / "models"
        if local.is_dir():
            for f in sorted(local.glob("*.json")):
                try:
                    p = _validate(json.loads(f.read_text(encoding="utf-8")), f.name)
                except json.JSONDecodeError:
                    raise InvalidInput("registry.invalid", f"Model profile {f.name} is not valid JSON.") from None
                out[p["id"]] = dict(p, source="workspace")
    return out


def get_profile(profile_id: str, ws: Workspace | None = None) -> dict:
    profiles = load_profiles(ws)
    if profile_id not in profiles:
        raise NotFound("registry.unknown_model", f"No registered model profile '{profile_id}'.")
    return profiles[profile_id]


def probe_gpus(timeout: float = 5.0) -> list[dict]:
    """Lightweight device probe via nvidia-smi. Returns [] when there is no NVIDIA GPU or driver."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    devices = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5 and parts[2].isdigit() and parts[3].isdigit():
            devices.append({"device": f"gpu{parts[0]}", "name": parts[1][:80], "vram_mb": int(parts[2]),
                            "free_mb": int(parts[3]), "driver": parts[4][:40]})
    return devices


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def readiness(profile: dict, *, cache_dir: str | Path | None = None, devices: list[dict] | None = None,
              worker_url: str | None = None) -> dict:
    """Every reason this profile cannot run right now. `ready` is true only when the list is empty."""
    blockers: list[dict] = []

    def block(code: str, message: str) -> None:
        blockers.append({"code": code, "message": message})

    if profile["license_status"] not in CLEARED:
        block("license.not_cleared", f"License review is '{profile['license_status']}'. Record a cleared review first.")
    if profile.get("model_revision") in (None, "", "UNPINNED"):
        block("model.unpinned", "No exact model revision is pinned.")
    weights = profile.get("weights") or []
    if weights:
        if any(not w.get("sha256") for w in weights):
            block("weights.unpinned", "The weights manifest has no pinned SHA-256 digests.")
        elif cache_dir is None:
            block("weights.no_cache", "No model cache directory is configured.")
        else:
            root = Path(cache_dir) / profile["id"]
            for w in weights:
                f = root / w["path"]
                if not f.is_file():
                    block("weights.missing", f"Missing weight file {w['path']}.")
                elif w.get("bytes") is not None and f.stat().st_size != int(w["bytes"]):
                    block("weights.changed", f"Weight file {w['path']} has the wrong size.")
                elif file_digest(f) != w["sha256"]:
                    block("weights.changed", f"Weight file {w['path']} does not match its pinned digest.")
    chosen = None
    if profile["requires_gpu"]:
        devs = devices if devices is not None else probe_gpus()
        if not devs:
            block("gpu.none", "No CUDA GPU was found. Generation does not fall back to the CPU.")
        else:
            fits = [d for d in devs if d.get("free_mb", 0) >= int(profile["min_vram_mb"])]
            if not fits:
                best = max(d.get("free_mb", 0) for d in devs)
                block("gpu.insufficient_vram",
                      f"Needs {profile['min_vram_mb']} MB free GPU memory; the best device has {best} MB.")
            else:
                chosen = fits[0]["device"]
        if not worker_url:
            block("worker.not_configured", "No GPU worker URL is configured for this profile.")
    return {"profile": profile["id"], "stage": profile["stage"], "ready": not blockers, "blockers": blockers,
            "device": chosen, "ai_generated": bool(profile["ai_generated"]), "checked_at": time.time()}


def admit(profile: dict, **kw) -> dict:
    r = readiness(profile, **kw)
    if not r["ready"]:
        codes = ", ".join(b["code"] for b in r["blockers"])
        raise WorkerUnavailable("admission.blocked", f"Model profile '{profile['id']}' is not ready ({codes}).",
                                detail={"readiness": r})
    return r


# ------------------------------------------------------------------ one active job per device


def reserve_device(ws: Workspace, device: str, job_id: str) -> str:
    """Reserve a device for one job. A second reservation on the same device is refused."""
    import secrets

    token = secrets.token_hex(8)
    with ws.tx() as con:
        row = con.execute("SELECT * FROM device_reservation WHERE device=?", (device,)).fetchone()
        if row is not None:
            raise Conflict("device.busy", f"{device} is reserved by another job.", retryable=True)
        con.execute("INSERT INTO device_reservation VALUES (?,?,?,?)", (device, job_id, token, time.time()))
    return token


def release_device(ws: Workspace, device: str, token: str) -> bool:
    with ws.tx() as con:
        cur = con.execute("DELETE FROM device_reservation WHERE device=? AND token=?", (device, token))
        return cur.rowcount == 1


def reservations(ws: Workspace) -> list[dict]:
    con = ws.connect()
    try:
        return [dict(r) for r in con.execute("SELECT device, job_id, reserved_at FROM device_reservation")]
    finally:
        con.close()
