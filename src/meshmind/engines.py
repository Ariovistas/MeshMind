"""Optional engine import checks (plan C17). Blender and Godot are not bundled.

``check_bundle`` writes the bundle's GLBs to a temporary folder and, for each engine it can find on PATH,
runs the matching script in scripts/ headless with a timeout. An engine that is not installed is recorded
as ``unknown``, never as a pass.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import zipfile
from importlib import resources
from pathlib import Path

SCRIPTS = {"blender": "blender_check.py", "godot": "godot_check.gd"}


def _script(name: str) -> Path | None:
    here = Path(__file__).resolve().parents[2] / "scripts" / name
    if here.is_file():
        return here
    try:
        p = resources.files("meshmind").joinpath(f"engine_scripts/{name}")
        return Path(str(p)) if p.is_file() else None
    except (FileNotFoundError, ModuleNotFoundError):
        return None


def find(engine: str) -> str | None:
    names = {"blender": ["blender"], "godot": ["godot", "godot4"]}[engine]
    return next((shutil.which(n) for n in names if shutil.which(n)), None)


def _parse(stdout: str) -> list[dict]:
    out = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def check_bundle(bundle: bytes, *, timeout: float = 180) -> dict[str, dict]:
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        bpath = Path(tmp) / "bundle.zip"
        bpath.write_bytes(bundle)
        with zipfile.ZipFile(io.BytesIO(bundle)) as z:
            glbs = [n for n in z.namelist() if n.endswith(".glb")]
            for n in glbs:
                (Path(tmp) / n).write_bytes(z.read(n))
        for engine in ("blender", "godot"):
            exe, script = find(engine), _script(SCRIPTS[engine])
            if exe is None:
                results[engine] = {"status": "unknown", "detail": f"{engine} not found on PATH; not run"}
                continue
            if script is None:
                results[engine] = {"status": "unknown", "detail": f"{SCRIPTS[engine]} not found; not run"}
                continue
            if engine == "blender":
                cmd = [exe, "--background", "--factory-startup", "--python", str(script), "--", str(bpath)]
            else:
                cmd = [exe, "--headless", "--script", str(script), "--", *[str(Path(tmp) / n) for n in glbs]]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
            except subprocess.TimeoutExpired:
                results[engine] = {"status": "unknown", "detail": f"timed out after {timeout:.0f} s"}
                continue
            lines = _parse(proc.stdout)
            ok = proc.returncode == 0 and bool(lines) and all(x.get("ok") for x in lines)
            results[engine] = {"status": "pass" if ok else "fail", "files": lines,
                               "version": next((x.get(engine) for x in lines if x.get(engine)), None),
                               "detail": f"{len(lines)} files imported, exit {proc.returncode}"}
    return results
