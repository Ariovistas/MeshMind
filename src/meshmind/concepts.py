"""Concept candidates and image-to-3D reconstruction (plan C04 / C05 / C06).

The concept stage turns a literal brief into 1-4 candidate images, one per seed. The bundled adapter is
the *reference-procedural* profile: it builds the procedural prop for the brief and renders it with the
built-in rasterizer. That is a stand-in, not a diffusion model, and every record says
``ai_generated: false``. A registered diffusion profile (for example FLUX.1 [schnell]) can only run after
model admission passes (see registry.py); there is no silent fallback.

Reconstruction takes one *conditioning* revision (a selected concept or an uploaded reference image,
normalized by images.condition) and asks an admitted image_to_3d profile for a mesh. The reference
profile derives the prop from the brief stored with the conditioning record and tints it with the
image's mean colour, so a different image visibly changes the result while staying honest.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from . import generate, render
from .canonical import sha256
from .errors import InvalidInput
from .mesh import Mesh

PROMPT_TEMPLATE_VERSION = "concept-template-v1"
NEGATIVE_TEMPLATE = "background clutter, text, watermark, multiple objects, cropped object"
MAX_SEEDS = 4
CONCEPT_SIZE = 384
CONCEPT_VIEW = render.Camera(yaw=35.0, pitch=22.0)


def prompt_for(brief: str, style: dict | None = None) -> dict:
    """The exact prompt a diffusion profile would receive. The brief stays literal; style adds a suffix."""
    suffix = (style or {}).get("prompt_suffix", "")
    positive = f"single game prop, {brief.strip()}, centered, neutral grey studio background, three-quarter view"
    if suffix:
        positive += f", {suffix}"
    return {"template_version": PROMPT_TEMPLATE_VERSION, "brief": brief, "positive": positive,
            "negative": NEGATIVE_TEMPLATE, "style_preset": (style or {}).get("id")}


def _tint(mesh: Mesh, rgb: tuple[float, float, float]) -> None:
    for m in mesh.materials:
        f = m.base_color_factor
        m.base_color_factor = (float(f[0] * rgb[0]), float(f[1] * rgb[1]), float(f[2] * rgb[2]), 1.0)


def concepts(brief: str, seeds: list[int], *, style: dict | None = None, size: int = CONCEPT_SIZE) -> dict:
    """Render one stand-in concept per seed. Returns {'images': [png...], 'record': {...}}."""
    if not 1 <= len(seeds) <= MAX_SEEDS:
        raise InvalidInput("concept.seeds", f"Ask for 1 to {MAX_SEEDS} concept seeds.")
    if len(set(seeds)) != len(seeds):
        raise InvalidInput("concept.seeds", "Concept seeds must be different from each other.")
    prompt = prompt_for(brief, style)
    tint = tuple((style or {}).get("tint", (1.0, 1.0, 1.0)))
    images, entries = [], []
    for seed in seeds:
        mesh, recipe = generate.procedural(brief, int(seed))
        if tint != (1.0, 1.0, 1.0):
            _tint(mesh, tint)
        # Each seed gets its own three-quarter angle so the sheet reads as distinct candidates.
        view = render.Camera(yaw=CONCEPT_VIEW.yaw - 20.0 + (int(seed) * 37) % 50, pitch=CONCEPT_VIEW.pitch)
        img = render.render(mesh, view, size=size, mode="shaded")
        data = render.png(img)
        images.append(data)
        entries.append({"seed": int(seed), "sha256": sha256(data), "category": recipe["category"],
                        "width": size, "height": size})
    record = {"adapter": "reference-procedural", "ai_generated": False, "prompt": prompt, "candidates": entries,
              "note": "Stand-in concepts rendered from the procedural generator. Not a diffusion model."}
    return {"images": images, "record": record}


def mean_color(png: bytes) -> tuple[float, float, float]:
    """Mean sRGB colour of the non-background pixels (falls back to the whole image)."""
    with Image.open(io.BytesIO(png)) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    bg = np.array(render.BACKGROUND) / 255.0
    fg = np.abs(a - bg).sum(axis=2) > 0.06
    pix = a[fg] if fg.sum() > 16 else a.reshape(-1, 3)
    return tuple(float(x) for x in pix.mean(axis=0))


def reconstruct_reference(brief: str, image_png: bytes, seed: int = 0) -> tuple[Mesh, dict]:
    """Reference image_to_3d: procedural prop for the brief, tinted toward the image's mean colour."""
    mesh, recipe = generate.procedural(brief, int(seed))
    c = np.array(mean_color(image_png))
    tint = tuple(float(x) for x in np.clip(0.55 + 0.9 * (c - c.mean()) + 0.45 * c / max(c.mean(), 1e-3), 0.35, 1.0))
    _tint(mesh, tint)
    for m in mesh.materials:
        m.origin = "procedural"
    recipe = dict(recipe, adapter="reference-procedural", image_sha256=sha256(image_png),
                  image_tint=[round(x, 4) for x in tint], ai_generated=False)
    return mesh, recipe
