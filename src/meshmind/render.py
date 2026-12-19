"""CPU software rasterizer for previews, turntables, comparison sheets and stand-in concept images.

Plan C13/C14: renders use *shared* cameras, neutral lighting and a neutral background so material colour
judgment does not depend on the UI theme, and two variants can be compared from exactly the same view.
No GPU, OpenGL or browser is involved, so CI and headless machines produce the same pixels.

The rasterizer is fully vectorised: triangles are bucketed by screen-space size, every bucket emits
candidate fragments in one numpy pass, and a single sort resolves depth. Shading is deferred: only the
winning fragment of each pixel is shaded.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .mesh import Mesh

BACKGROUND = (38, 39, 43)  # neutral graphite, equal RGB on purpose
MODES = ("shaded", "albedo", "normals", "uv", "mask", "roughness", "metallic", "depth")
MAX_SIZE = 2048


@dataclass(frozen=True)
class Camera:
    """A fixed, reproducible view. `center`/`radius` may be shared between meshes for fair comparison."""

    yaw: float = 35.0
    pitch: float = 22.0
    projection: str = "ortho"  # ortho | persp
    center: tuple[float, float, float] | None = None
    radius: float | None = None
    fov: float = 35.0

    def frame(self, mesh: Mesh) -> tuple[np.ndarray, float]:
        lo, hi = mesh.bounds()
        c = np.array(self.center, dtype=np.float64) if self.center is not None else (lo + hi) / 2
        r = float(self.radius) if self.radius is not None else max(float(np.linalg.norm(hi - lo)) / 2, 1e-9)
        return c, r


def shared_camera(meshes: list[Mesh], **kw) -> Camera:
    """One camera framing every mesh, so pixels are comparable across variants (plan C14)."""
    los = np.array([m.bounds()[0] for m in meshes])
    his = np.array([m.bounds()[1] for m in meshes])
    lo, hi = los.min(axis=0), his.max(axis=0)
    return Camera(center=tuple(((lo + hi) / 2).tolist()), radius=max(float(np.linalg.norm(hi - lo)) / 2, 1e-9), **kw)


def _basis(yaw: float, pitch: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """right, up, and `to_cam` (unit vector from the target towards the camera), glTF Y-up."""
    y, p = math.radians(yaw), math.radians(pitch)
    to_cam = np.array([math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p)])
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(world_up, to_cam)
    if np.linalg.norm(right) < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(to_cam, right)
    return right, up, to_cam


def _srgb_to_linear(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(a: np.ndarray) -> np.ndarray:
    a = np.clip(a, 0.0, 1.0)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * np.power(a, 1 / 2.4) - 0.055)


def _decode(png: bytes | None) -> np.ndarray | None:
    if png is None:
        return None
    with Image.open(io.BytesIO(png)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def _sample(tex: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear, repeat-wrapped sampling. glTF UV origin is the image's top-left corner."""
    h, w = tex.shape[:2]
    x = uv[:, 0] * w - 0.5
    y = uv[:, 1] * h - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, x1 = x0 % w, (x0 + 1) % w
    y0, y1 = y0 % h, (y0 + 1) % h
    return (tex[y0, x0] * (1 - fx) * (1 - fy) + tex[y0, x1] * fx * (1 - fy)
            + tex[y1, x0] * (1 - fx) * fy + tex[y1, x1] * fx * fy)


def rasterize(mesh: Mesh, camera: Camera, size: int) -> dict:
    """Visibility pass. Returns per-pixel face id (-1 = background), barycentrics and depth."""
    if not (8 <= size <= MAX_SIZE):
        raise ValueError(f"render size must be 8..{MAX_SIZE}")
    right, up, to_cam = _basis(camera.yaw, camera.pitch)
    c, r = camera.frame(mesh)
    rel = mesh.positions - c
    vx, vy, vz = rel @ right, rel @ up, rel @ to_cam  # vz: larger = closer to the camera
    half = size / 2.0
    if camera.projection == "persp":
        dist = r / math.tan(math.radians(camera.fov) / 2) * 1.08
        w = np.maximum(dist - vz, 1e-6)
        f = half / math.tan(math.radians(camera.fov) / 2)
        sx, sy = half + vx / w * f, half - vy / w * f
        depth = w
    else:
        scale = half / (r * 1.08)
        sx, sy = half + vx * scale, half - vy * scale
        depth = -vz
    t = mesh.triangles
    X, Y, Z = sx[t], sy[t], depth[t]  # (F,3)
    xmin = np.clip(np.floor(X.min(1) - 0.5).astype(np.int64) + 1, 0, size)
    xmax = np.clip(np.floor(X.max(1) - 0.5).astype(np.int64) + 1, 0, size)
    ymin = np.clip(np.floor(Y.min(1) - 0.5).astype(np.int64) + 1, 0, size)
    ymax = np.clip(np.floor(Y.max(1) - 0.5).astype(np.int64) + 1, 0, size)
    area = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
    ext = np.maximum(xmax - xmin, ymax - ymin)
    live = (ext > 0) & (np.abs(area) > 1e-12)
    # per-face pixel-space gradient magnitudes of the barycentric functions (for wireframe distance)
    grad = np.zeros((len(t), 3))
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        edge = np.hypot(X[:, b] - X[:, a], Y[:, b] - Y[:, a])
        grad[:, k] = edge / np.maximum(np.abs(area), 1e-12)

    pix_all, z_all, f_all, b1_all, b2_all = [], [], [], [], []
    k = 1
    while True:
        sel = np.where(live & (ext <= k) & (ext > k // 2 if k > 1 else ext >= 1))[0]
        if len(sel):
            for chunk in np.array_split(sel, max(1, (len(sel) * k * k) // 2_000_000 + 1)):
                ox = np.arange(k)
                gx = xmin[chunk, None, None] + ox[None, None, :]
                gy = ymin[chunk, None, None] + ox[None, :, None]
                gx = np.broadcast_to(gx, (len(chunk), k, k)).reshape(len(chunk), -1)
                gy = np.broadcast_to(gy, (len(chunk), k, k)).reshape(len(chunk), -1)
                px, py = gx + 0.5, gy + 0.5
                x0, x1, x2 = (X[chunk, i][:, None] for i in range(3))
                y0, y1, y2 = (Y[chunk, i][:, None] for i in range(3))
                ar = area[chunk][:, None]
                w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / ar
                w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / ar
                w2 = 1.0 - w0 - w1
                inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
                inside &= (gx < xmax[chunk, None]) & (gy < ymax[chunk, None]) & (gx < size) & (gy < size)
                z = w0 * Z[chunk, 0][:, None] + w1 * Z[chunk, 1][:, None] + w2 * Z[chunk, 2][:, None]
                fi = np.broadcast_to(chunk[:, None], inside.shape)
                pix_all.append((gy * size + gx)[inside])
                z_all.append(z[inside])
                f_all.append(fi[inside])
                b1_all.append(w1[inside])
                b2_all.append(w2[inside])
        if k >= size or not np.any(live & (ext > k)):
            break
        k *= 2

    fid = -np.ones(size * size, dtype=np.int64)
    bary = np.zeros((size * size, 2))
    zbuf = np.full(size * size, np.inf)
    if pix_all:
        pix = np.concatenate(pix_all)
        if len(pix):
            z = np.concatenate(z_all)
            order = np.lexsort((z, pix))
            pix_s = pix[order]
            first = np.ones(len(pix_s), dtype=bool)
            first[1:] = pix_s[1:] != pix_s[:-1]
            win = order[first]
            p = pix[win]
            fid[p] = np.concatenate(f_all)[win]
            bary[p, 0] = np.concatenate(b1_all)[win]
            bary[p, 1] = np.concatenate(b2_all)[win]
            zbuf[p] = z[win]
    return {"fid": fid, "bary": bary, "z": zbuf, "grad": grad, "to_cam": to_cam, "size": size,
            "screen_area_sign": np.sign(area)}


def render(mesh: Mesh, camera: Camera | None = None, *, size: int = 256, mode: str = "shaded",
           wireframe: bool = False, background: tuple[int, int, int] = BACKGROUND) -> Image.Image:
    """Render one view to an RGB image."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    camera = camera or Camera()
    vis = rasterize(mesh, camera, size)
    fid, bary = vis["fid"], vis["bary"]
    img = np.empty((size * size, 3), dtype=np.float64)
    img[:] = np.array(background, dtype=np.float64) / 255.0
    hit = np.where(fid >= 0)[0]
    if len(hit) == 0:
        return Image.fromarray((img.reshape(size, size, 3) * 255).astype(np.uint8))
    f = fid[hit]
    b1, b2 = bary[hit, 0], bary[hit, 1]
    b0 = 1 - b1 - b2
    tri = mesh.triangles[f]
    p = mesh.positions
    fn = np.cross(p[mesh.triangles[:, 1]] - p[mesh.triangles[:, 0]], p[mesh.triangles[:, 2]] - p[mesh.triangles[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    face_n = fn[f]
    facing = face_n @ vis["to_cam"] >= 0
    vn = mesh.normals if mesh.normals is not None else mesh.compute_normals()
    n = vn[tri[:, 0]] * b0[:, None] + vn[tri[:, 1]] * b1[:, None] + vn[tri[:, 2]] * b2[:, None]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    n = np.where(facing[:, None], n, -n)  # two-sided shading for open surfaces
    uv = None
    if mesh.uvs is not None:
        u = mesh.uvs
        uv = u[tri[:, 0]] * b0[:, None] + u[tri[:, 1]] * b1[:, None] + u[tri[:, 2]] * b2[:, None]

    mats = mesh.materials
    mat_idx = mesh.face_material[f]
    if mode in ("shaded", "albedo", "roughness", "metallic"):
        col = np.zeros((len(hit), 3))
        for mi, m in enumerate(mats):
            sel = mat_idx == mi
            if not np.any(sel):
                continue
            if mode in ("shaded", "albedo"):
                base = np.array(m.base_color_factor[:3], dtype=np.float64)  # linear factor
                tex = _decode(m.base_color_png)
                if tex is not None and uv is not None:
                    col[sel] = _srgb_to_linear(_sample(tex, uv[sel]).astype(np.float64)) * base
                else:
                    col[sel] = base
            else:
                ch, factor = (1, m.roughness_factor) if mode == "roughness" else (2, m.metallic_factor)
                tex = _decode(m.metallic_roughness_png)
                if tex is not None and uv is not None:
                    val = _sample(tex, uv[sel])[:, ch] * factor
                else:
                    val = np.full(int(sel.sum()), factor)
                col[sel] = np.repeat(val[:, None], 3, axis=1)  # linear data shown as grey
        if mode == "shaded":
            right, up, to_cam = _basis(camera.yaw, camera.pitch)
            key = to_cam * 0.55 + up * 0.75 - right * 0.35
            fill = to_cam * 0.8 + right * 0.6 - up * 0.2
            key /= np.linalg.norm(key)
            fill /= np.linalg.norm(fill)
            light = 0.22 + 0.85 * np.clip(n @ key, 0, 1) + 0.28 * np.clip(n @ fill, 0, 1)
            out = _linear_to_srgb(col * light[:, None])
        elif mode == "albedo":
            out = _linear_to_srgb(col)
        else:
            out = col  # linear data maps are displayed as data, not colour-managed
    elif mode == "normals":
        out = n * 0.5 + 0.5
        out[~facing] = [0.85, 0.12, 0.12]  # back faces visible to the camera: red flags flipped winding
    elif mode == "uv":
        if uv is None:
            out = np.tile([0.6, 0.2, 0.6], (len(hit), 1))
        else:
            chk = ((np.floor(uv[:, 0] * 16) + np.floor(uv[:, 1] * 16)) % 2)[:, None]
            out = 0.25 + 0.55 * chk + np.stack([uv[:, 0], uv[:, 1], 1 - uv[:, 0]], axis=1) * 0.2
    elif mode == "depth":
        z = vis["z"][hit]
        zn = (z - z.min()) / max(float(np.ptp(z)), 1e-12)
        out = np.repeat((1 - zn)[:, None], 3, axis=1) * 0.85 + 0.1
    else:  # mask
        out = np.ones((len(hit), 3))
    if wireframe:
        g = vis["grad"][f]
        d = np.minimum.reduce([b0 / np.maximum(g[:, 0], 1e-12), b1 / np.maximum(g[:, 1], 1e-12),
                               b2 / np.maximum(g[:, 2], 1e-12)])
        edge = np.clip(1.2 - d * 1.0, 0, 1)[:, None] * 0.85
        out = out * (1 - edge) + np.array([0.95, 0.78, 0.45]) * edge
    img[hit] = np.clip(out, 0, 1)
    return Image.fromarray((img.reshape(size, size, 3) * 255 + 0.5).astype(np.uint8))


def mask(mesh: Mesh, camera: Camera, size: int = 160) -> np.ndarray:
    """Boolean coverage mask from the same rasterizer (independent of metrics.silhouette_mask)."""
    return (rasterize(mesh, camera, size)["fid"] >= 0).reshape(size, size)


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


def turntable(mesh: Mesh, frames: int = 8, *, size: int = 192, pitch: float = 20.0, mode: str = "shaded",
              camera: Camera | None = None) -> list[Image.Image]:
    """Deterministic turntable: `frames` evenly spaced yaw angles from a fixed pitch (plan C14)."""
    if not (1 <= frames <= 36):
        raise ValueError("frames must be 1..36")
    base = camera or shared_camera([mesh], pitch=pitch)
    out = []
    for i in range(frames):
        cam = Camera(yaw=360.0 * i / frames + 30.0, pitch=pitch, projection=base.projection,
                     center=base.center, radius=base.radius)
        out.append(render(mesh, cam, size=size, mode=mode))
    return out


def _font(px: int = 12):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def sheet(images: list[Image.Image], labels: list[str] | None = None, *, cols: int | None = None,
          gap: int = 6, label_h: int = 18, background: tuple[int, int, int] = (24, 25, 28)) -> Image.Image:
    """Contact sheet: equal tiles in a grid with an optional caption under each tile."""
    if not images:
        raise ValueError("no images")
    cols = cols or min(len(images), 4)
    rows = math.ceil(len(images) / cols)
    w, h = images[0].size
    lh = label_h if labels else 0
    canvas = Image.new("RGB", (cols * w + (cols + 1) * gap, rows * (h + lh) + (rows + 1) * gap), background)
    draw = ImageDraw.Draw(canvas)
    font = _font(12)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        x, y = gap + c * (w + gap), gap + r * (h + lh + gap)
        canvas.paste(im.resize((w, h)), (x, y))
        if labels and i < len(labels):
            draw.text((x + 4, y + h + 3), labels[i][:60], fill=(214, 208, 196), font=font)
    return canvas


def uv_layout(mesh: Mesh, size: int = 512, *, with_texture: bool = True) -> Image.Image:
    """UV islands drawn over the base colour texture (plan C11 inspection view)."""
    img = Image.new("RGB", (size, size), (30, 31, 34))
    if with_texture:
        tex = next((m.base_color_png for m in mesh.materials if m.base_color_png), None)
        if tex is not None:
            with Image.open(io.BytesIO(tex)) as t:
                img = Image.blend(img, t.convert("RGB").resize((size, size)), 0.55)
    draw = ImageDraw.Draw(img)
    for x in range(0, size, max(size // 8, 1)):
        draw.line([(x, 0), (x, size)], fill=(58, 60, 66))
        draw.line([(0, x), (size, x)], fill=(58, 60, 66))
    if mesh.uvs is None:
        draw.text((10, 10), "no UVs", fill=(230, 120, 120), font=_font(14))
        return img
    uv = mesh.uvs * size
    for a, b, c in mesh.triangles.tolist():
        pts = [tuple(uv[a]), tuple(uv[b]), tuple(uv[c])]
        draw.polygon(pts, outline=(240, 196, 120))
    return img
