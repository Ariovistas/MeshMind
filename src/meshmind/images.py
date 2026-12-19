"""Safe reference-image ingestion (plan C02) and conditioning (plan C05).

Ingestion checks the magic bytes, reads the declared dimensions *before* decoding pixels, caps file size
and pixel count, applies EXIF orientation, converts to RGB/RGBA and re-encodes as PNG, which strips EXIF,
GPS, ICC comments and any other metadata. Only PNG and JPEG are accepted.

Conditioning turns the chosen image into the fixed-size square input a model expects. Crop rectangles are
recorded in *original* pixel coordinates, the resize kernel and padding colour are recorded, and the
whole operation is a pure function of (image bytes, settings), so replaying it gives the same digest.
"""

from __future__ import annotations

import io
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

from .canonical import sha256
from .errors import InvalidInput

MAX_IMAGE_BYTES = 16 * 1024 * 1024  # plan S00 operating envelope
MAX_IMAGE_SIDE = 4096
MAX_PIXELS = MAX_IMAGE_SIDE * MAX_IMAGE_SIDE
CONDITIONING_VERSION = "cond-v1"
CONDITIONING_SIZES = (256, 512, 1024)

_MAGIC = {b"\x89PNG\r\n\x1a\n": "png", b"\xff\xd8\xff": "jpeg"}


def sniff(data: bytes) -> str:
    for magic, kind in _MAGIC.items():
        if data.startswith(magic):
            return kind
    raise InvalidInput("image.format", "Only PNG and JPEG reference images are accepted.")


def ingest(data: bytes) -> tuple[bytes, dict]:
    """Validate and normalise an uploaded reference image. Returns (clean_png, record)."""
    if not data:
        raise InvalidInput("image.empty", "The image is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise InvalidInput("image.too_large", "Reference images are limited to 16 MiB.")
    kind = sniff(data)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(data))
            w, h = im.size  # header only: no pixel data decoded yet
            if w <= 0 or h <= 0 or w > MAX_IMAGE_SIDE or h > MAX_IMAGE_SIDE or w * h > MAX_PIXELS:
                raise InvalidInput("image.dimensions", f"Image is {w}x{h}; the limit is {MAX_IMAGE_SIDE} per side.")
            exif_orientation = None
            try:
                exif_orientation = im.getexif().get(0x0112)
            except Exception:  # noqa: BLE001 - malformed EXIF is ignored, never trusted
                exif_orientation = None
            im.load()
            im = ImageOps.exif_transpose(im)
    except InvalidInput:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombWarning,
            Image.DecompressionBombError):
        raise InvalidInput("image.decode", "The image could not be decoded safely.") from None
    has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
    im = im.convert("RGBA" if has_alpha else "RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")  # fresh container: no EXIF, XMP, ICC or text chunks are carried over
    clean = buf.getvalue()
    record = {
        "source_format": kind,
        "source_sha256": sha256(data),
        "source_bytes": len(data),
        "width": im.width,
        "height": im.height,
        "mode": im.mode,
        "exif_orientation_applied": exif_orientation if exif_orientation not in (None, 1) else None,
        "metadata_stripped": True,
        "clean_sha256": sha256(clean),
    }
    return clean, record


def condition(png: bytes, *, size: int = 512, crop: tuple[int, int, int, int] | None = None,
              background: tuple[int, int, int] = (128, 128, 128)) -> tuple[bytes, dict]:
    """Crop (optional, original pixel coords x0,y0,x1,y1), fit the long side to `size` with a Lanczos
    kernel, pad to a square with a flat background, composite alpha over that background."""
    if size not in CONDITIONING_SIZES:
        raise InvalidInput("condition.size", f"Conditioning size must be one of {CONDITIONING_SIZES}.")
    if any(not (0 <= c <= 255) for c in background):
        raise InvalidInput("condition.background", "Background must be three 0-255 values.")
    with Image.open(io.BytesIO(png)) as im:
        im.load()
        W, H = im.size
        if crop is not None:
            x0, y0, x1, y1 = (int(c) for c in crop)
            if not (0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H):
                raise InvalidInput("condition.crop", f"Crop must lie inside the {W}x{H} image.")
            im = im.crop((x0, y0, x1, y1))
        else:
            x0, y0, x1, y1 = 0, 0, W, H
        rgba = im.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (*background, 255))
    flat = Image.alpha_composite(bg, rgba).convert("RGB")
    w, h = flat.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = flat.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), background)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (ox, oy))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    out = buf.getvalue()
    record = {
        "version": CONDITIONING_VERSION,
        "input_sha256": sha256(png),
        "crop_px": [x0, y0, x1, y1],
        "resize_kernel": "lanczos",
        "scale": round(scale, 9),
        "padding_px": [ox, oy, size - nw - ox, size - nh - oy],
        "background": list(background),
        "alpha": "composited over background",
        "size": size,
        "output_sha256": sha256(out),
        "note": "Aspect preserved; no automatic background removal or segmentation is claimed.",
    }
    return out, record
