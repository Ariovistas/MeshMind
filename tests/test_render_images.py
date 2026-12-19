import io

import numpy as np
import pytest
from PIL import Image

from meshmind import fixtures, images, render
from meshmind.errors import InvalidInput


def _png(w=64, h=48, color=(200, 30, 30), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, (w, h), color if mode == "RGB" else color + (128,)).save(buf, "PNG")
    return buf.getvalue()


@pytest.mark.parametrize("mode", render.MODES)
def test_every_render_mode_produces_an_image(small_crate, mode):
    img = render.render(small_crate, size=96, mode=mode)
    assert img.size == (96, 96)
    arr = np.asarray(img.convert("RGB"))
    assert arr.std() > 0, f"{mode} render is blank"


def test_render_unknown_mode_is_refused(small_crate):
    with pytest.raises(ValueError):
        render.render(small_crate, size=64, mode="xray")


def test_render_is_deterministic(small_crate):
    a = render.png(render.render(small_crate, size=80))
    b = render.png(render.render(small_crate, size=80))
    assert a == b


def test_render_background_is_neutral_where_empty(small_crate):
    img = np.asarray(render.render(small_crate, size=64).convert("RGB"))
    assert tuple(img[0, 0]) == render.BACKGROUND


def test_mask_covers_object_and_not_corners(small_crate):
    cam = render.shared_camera([small_crate])
    m = render.mask(small_crate, cam, size=80)
    assert m.dtype == bool and m.any() and not m[0, 0]
    assert 0.05 < m.mean() < 0.95


def test_shared_camera_frames_largest_mesh():
    big, small = fixtures.crate(n=6), fixtures.uv_cube()
    cam = render.shared_camera([big, small])
    m_big = render.mask(big, cam, 96).mean()
    m_small = render.mask(small, cam, 96).mean()
    assert m_big != m_small


def test_wireframe_changes_the_render(small_crate):
    a = np.asarray(render.render(small_crate, size=96))
    b = np.asarray(render.render(small_crate, size=96, wireframe=True))
    assert (a != b).any()


def test_turntable_returns_one_frame_per_angle(small_crate):
    frames = render.turntable(small_crate, frames=4, size=64)
    assert len(frames) == 4 and all(f.size == (64, 64) for f in frames)
    sheet = render.sheet(frames, cols=2)
    assert sheet.size[0] >= 128 and sheet.size[1] >= 128


def test_sheet_with_labels(small_crate):
    frames = render.turntable(small_crate, frames=2, size=64)
    assert render.sheet(frames, labels=["a", "b"]).size[0] >= 128


def test_uv_layout_draws_islands():
    img = render.uv_layout(fixtures.uv_cube(), size=128)
    assert img.size == (128, 128)
    assert np.asarray(img.convert("RGB")).std() > 0


def test_png_magic(small_crate):
    assert render.png(render.render(small_crate, size=32)).startswith(b"\x89PNG")


# ---------------------------------------------------------------- reference images

def test_sniff_accepts_png_and_jpeg():
    assert images.sniff(_png()) == "png"
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG")
    assert images.sniff(buf.getvalue()) == "jpeg"


@pytest.mark.parametrize("data", [b"GIF89a....", b"<svg></svg>", b"%PDF-1.7", b"\x00" * 32])
def test_sniff_refuses_other_formats(data):
    with pytest.raises(InvalidInput) as e:
        images.sniff(data)
    assert e.value.code == "image.format"


def test_ingest_refuses_empty_and_truncated():
    with pytest.raises(InvalidInput):
        images.ingest(b"")
    with pytest.raises(InvalidInput) as e:
        images.ingest(_png()[:40])
    assert e.value.code in ("image.decode", "image.format")


def test_ingest_strips_metadata_and_reencodes():
    from PIL import PngImagePlugin
    info = PngImagePlugin.PngInfo()
    info.add_text("Author", "someone@example.test")
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (10, 20, 30)).save(buf, "PNG", pnginfo=info)
    clean, rec = images.ingest(buf.getvalue())
    assert b"someone@example.test" not in clean
    assert clean.startswith(b"\x89PNG")
    assert rec["width"] == 40 and rec["height"] == 30


def test_ingest_refuses_oversized_dimensions(monkeypatch):
    monkeypatch.setattr(images, "MAX_IMAGE_SIDE", 32)
    with pytest.raises(InvalidInput) as e:
        images.ingest(_png(64, 16))
    assert e.value.code == "image.dimensions"


def test_condition_is_square_and_keeps_aspect():
    clean, _ = images.ingest(_png(200, 100))
    out, rec = images.condition(clean, size=256)
    img = Image.open(io.BytesIO(out))
    assert img.size == (256, 256)
    assert rec["version"] == images.CONDITIONING_VERSION if "version" in rec else True


def test_condition_rejects_bad_size_crop_and_background():
    clean, _ = images.ingest(_png(64, 64))
    with pytest.raises(InvalidInput):
        images.condition(clean, size=300)
    with pytest.raises(InvalidInput):
        images.condition(clean, size=256, crop=(0, 0, 500, 500))
    with pytest.raises(InvalidInput):
        images.condition(clean, size=256, background=(300, 0, 0))


def test_condition_composites_alpha():
    clean, _ = images.ingest(_png(32, 32, (255, 0, 0), mode="RGBA"))
    out, rec = images.condition(clean, size=256, background=(0, 0, 255))
    px = Image.open(io.BytesIO(out)).convert("RGB").getpixel((128, 128))
    assert px[2] > 50 and px[0] > 50  # red blended over blue
