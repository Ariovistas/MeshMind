"""PBR material inspection and bounded edits (plan C12).

Scope: opaque glTF metallic-roughness materials. Base colour is sRGB; the packed metallic-roughness map is
linear data with roughness in G and metallic in B (occlusion, if used, in R). Every channel keeps its
origin (authored, model-derived, procedural, default, user-authored, baked) so a predicted value is never
presented as a measured one. Edits only change factors, are clamped to valid ranges, refuse transparency
(out of scope), and record before/after values.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from .errors import InvalidInput
from .mesh import Material, Mesh

EDITABLE = ("base_color_factor", "metallic_factor", "roughness_factor")


def _decode(png: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(png)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0


def sample_channels(material: Material, uv: tuple[float, float]) -> dict:
    """Read the stored texel values at one UV (nearest). Used by the channel-order fixture tests."""
    out: dict = {}
    if material.base_color_png is not None:
        t = _decode(material.base_color_png)
        h, w = t.shape[:2]
        x, y = min(int(uv[0] * w), w - 1), min(int(uv[1] * h), h - 1)
        out["base_color_srgb"] = [round(float(v), 4) for v in t[y, x]]
    if material.metallic_roughness_png is not None:
        t = _decode(material.metallic_roughness_png)
        h, w = t.shape[:2]
        x, y = min(int(uv[0] * w), w - 1), min(int(uv[1] * h), h - 1)
        out["occlusion_R"] = round(float(t[y, x, 0]), 4)
        out["roughness_G"] = round(float(t[y, x, 1]) * material.roughness_factor, 4)
        out["metallic_B"] = round(float(t[y, x, 2]) * material.metallic_factor, 4)
    return out


def channel_report(mesh: Mesh) -> list[dict]:
    """Per material: which channels exist, where each came from, and value ranges of the linear maps."""
    out = []
    for i, m in enumerate(mesh.materials):
        entry = {
            "index": i,
            "name": m.name,
            "origin": m.origin,
            "opaque": float(m.base_color_factor[3]) >= 1.0,
            "channels": {
                "base_color": {"source": "texture" if m.base_color_png else "factor", "color_space": "sRGB",
                               "factor": [round(float(x), 4) for x in m.base_color_factor]},
                "roughness": {"source": "texture.G" if m.metallic_roughness_png else "factor", "color_space": "linear",
                              "factor": round(float(m.roughness_factor), 4)},
                "metallic": {"source": "texture.B" if m.metallic_roughness_png else "factor", "color_space": "linear",
                             "factor": round(float(m.metallic_factor), 4)},
                "normal": {"source": "none", "note": "No normal map is generated or claimed; shading uses mesh normals."},
            },
        }
        if m.metallic_roughness_png is not None:
            t = _decode(m.metallic_roughness_png)
            g, b = t[..., 1] * m.roughness_factor, t[..., 2] * m.metallic_factor
            entry["channels"]["roughness"]["range"] = [round(float(g.min()), 3), round(float(g.max()), 3)]
            entry["channels"]["metallic"]["range"] = [round(float(b.min()), 3), round(float(b.max()), 3)]
            entry["channels"]["metallic"]["fraction_metal"] = round(float((b > 0.5).mean()), 4)
        out.append(entry)
    return out


def _clamp01(x: float) -> tuple[float, bool]:
    v = float(x)
    if not np.isfinite(v):
        raise InvalidInput("material.nonfinite", "Material values must be finite numbers.")
    c = min(max(v, 0.0), 1.0)
    return c, c != v


def edit(mesh: Mesh, edits: dict) -> tuple[Mesh, dict]:
    """Apply factor edits by material name. Returns (new mesh, audit). Never edits textures in place."""
    if not isinstance(edits, dict) or not edits:
        raise InvalidInput("material.no_edits", "Give at least one material edit.")
    names = {m.name: i for i, m in enumerate(mesh.materials)}
    out = mesh.copy()
    out.materials = [Material(**vars(m)) for m in mesh.materials]
    audit = []
    for name, change in edits.items():
        if name not in names:
            raise InvalidInput("material.unknown", f"No material named '{name}'.")
        if not isinstance(change, dict) or not change or set(change) - set(EDITABLE):
            raise InvalidInput("material.field", f"Editable fields are: {', '.join(EDITABLE)}.")
        m = out.materials[names[name]]
        for field, value in change.items():
            before = getattr(m, field)
            if field == "base_color_factor":
                if not isinstance(value, (list, tuple)) or len(value) not in (3, 4):
                    raise InvalidInput("material.base_color", "base_color_factor needs 3 or 4 numbers.")
                if len(value) == 4 and float(value[3]) < 1.0:
                    raise InvalidInput("material.transparency_unsupported",
                                       "Transparent materials are out of scope for this profile (plan S00).")
                vals = [_clamp01(v) for v in list(value)[:3]]
                after = (vals[0][0], vals[1][0], vals[2][0], 1.0)
                clamped = any(c for _, c in vals)
            else:
                after, clamped = _clamp01(value)
            setattr(m, field, after)
            audit.append({"material": name, "field": field, "before": before, "after": after, "clamped": clamped})
        m.origin = "user-authored" if m.origin in ("default", "user-authored") else f"{m.origin}+user-edit"
    return out, {"edits": audit, "note": "Factor edits only; textures are unchanged and keep their origin."}
