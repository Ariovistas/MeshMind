"""Versioned style presets (plan C14).

A preset is an immutable, hashed recipe fragment: a prompt suffix for concept profiles, a colour tint and
bounded material factor biases. Saving a preset with an existing name creates the next version; old
versions stay readable so every revision that used one can be reproduced.
"""

from __future__ import annotations

import json
import re
import time

from .canonical import canonical_hash, canonical_json
from .errors import InvalidInput, NotFound
from .store import Workspace, new_id

BUILTIN: dict[str, dict] = {
    "neutral": {"prompt_suffix": "", "tint": [1.0, 1.0, 1.0], "roughness_bias": 0.0, "metallic_bias": 0.0,
                "description": "No change. The reference point for comparisons."},
    "weathered": {"prompt_suffix": "weathered, worn edges, faded paint", "tint": [0.86, 0.84, 0.78],
                  "roughness_bias": 0.15, "metallic_bias": 0.0, "description": "Dusty, sun-faded and rougher."},
    "frontier-rust": {"prompt_suffix": "rusted iron fittings, warm desert light", "tint": [1.0, 0.72, 0.52],
                      "roughness_bias": 0.1, "metallic_bias": 0.1, "description": "Warm rust tones."},
    "arcane-blue": {"prompt_suffix": "cool blue enamel, polished trim", "tint": [0.62, 0.74, 1.0],
                    "roughness_bias": -0.2, "metallic_bias": 0.05, "description": "Cool and glossier."},
}
FIELDS = {"prompt_suffix", "tint", "roughness_bias", "metallic_bias", "description"}


def _validate(body: dict) -> dict:
    if not isinstance(body, dict) or set(body) - FIELDS:
        raise InvalidInput("style.fields", f"Style fields are: {', '.join(sorted(FIELDS))}.")
    out = {"prompt_suffix": str(body.get("prompt_suffix", ""))[:200], "description": str(body.get("description", ""))[:200]}
    tint = body.get("tint", [1.0, 1.0, 1.0])
    if not isinstance(tint, (list, tuple)) or len(tint) != 3:
        raise InvalidInput("style.tint", "tint needs three numbers between 0 and 1.")
    try:
        out["tint"] = [min(max(float(x), 0.0), 1.0) for x in tint]
        out["roughness_bias"] = min(max(float(body.get("roughness_bias", 0.0)), -0.5), 0.5)
        out["metallic_bias"] = min(max(float(body.get("metallic_bias", 0.0)), -0.5), 0.5)
    except (TypeError, ValueError):
        raise InvalidInput("style.number", "Style values must be numbers.") from None
    return out


def builtin(name: str) -> dict:
    body = _validate({k: v for k, v in BUILTIN[name].items()})
    return dict(body, id=f"builtin:{name}", name=name, version=1, preset_hash=canonical_hash(body), source="built-in")


def save(ws: Workspace, name: str, body: dict) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9\-]{0,39}", name or ""):
        raise InvalidInput("style.name", "Style names use lower-case letters, digits and dashes (max 40).")
    if name in BUILTIN:
        raise InvalidInput("style.builtin", "That name belongs to a built-in style. Pick another name.")
    clean = _validate(body)
    with ws.tx() as con:
        row = con.execute("SELECT MAX(version) FROM style_preset WHERE name=?", (name,)).fetchone()
        version = (row[0] or 0) + 1
        sid = new_id("sty")
        con.execute("INSERT INTO style_preset VALUES (?,?,?,?,?,?)",
                    (sid, name, version, canonical_json(clean).decode(), canonical_hash(clean), time.time()))
    return get(ws, sid)


def get(ws: Workspace, ref: str) -> dict:
    """ref: 'builtin:<name>', a bare built-in name, a preset id, or '<name>@<version>' / '<name>' (latest)."""
    if ref.startswith("builtin:"):
        ref = ref.split(":", 1)[1]
    if ref in BUILTIN:
        return builtin(ref)
    con = ws.connect()
    try:
        if ref.startswith("sty_"):
            row = con.execute("SELECT * FROM style_preset WHERE id=?", (ref,)).fetchone()
        elif "@" in ref:
            name, _, ver = ref.partition("@")
            row = con.execute("SELECT * FROM style_preset WHERE name=? AND version=?", (name, int(ver) if ver.isdigit() else -1)).fetchone()
        else:
            row = con.execute("SELECT * FROM style_preset WHERE name=? ORDER BY version DESC LIMIT 1", (ref,)).fetchone()
    finally:
        con.close()
    if row is None:
        raise NotFound("style.not_found", f"No style preset '{ref}'.")
    return dict(json.loads(row["body"]), id=row["id"], name=row["name"], version=row["version"],
                preset_hash=row["preset_hash"], source="workspace")


def list_all(ws: Workspace) -> list[dict]:
    out = [builtin(n) for n in BUILTIN]
    con = ws.connect()
    try:
        ids = [r[0] for r in con.execute("SELECT id FROM style_preset ORDER BY name, version")]
    finally:
        con.close()
    return out + [get(ws, i) for i in ids]


def apply_to_mesh(mesh, style: dict):
    """Return a copy with the style's tint and bounded factor biases applied to every material."""
    from .mesh import Material

    out = mesh.copy()
    out.materials = []
    for m in mesh.materials:
        n = Material(**vars(m))
        f, t = n.base_color_factor, style["tint"]
        n.base_color_factor = (f[0] * t[0], f[1] * t[1], f[2] * t[2], 1.0)
        n.roughness_factor = min(max(n.roughness_factor + style["roughness_bias"], 0.0), 1.0)
        n.metallic_factor = min(max(n.metallic_factor + style["metallic_bias"], 0.0), 1.0)
        out.materials.append(n)
    return out
