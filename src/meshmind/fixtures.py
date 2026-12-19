"""Original, locally authored fixtures and the procedural prop generator.

Nothing here is AI generation. The textured asymmetric crate is the plan's first-slice fixture
("Start with a locally authored textured asymmetric crate fixture"). The defect fixtures have known,
hand-counted topology so the diagnostics can be checked against exact expectations.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .mesh import Material, Mesh

ATLAS = 512
GUTTER_PX = 8


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _snap(p: np.ndarray) -> np.ndarray:
    # Snap fixture coordinates so faces that share an edge agree bit-for-bit after welding.
    return np.round(p, 9)


def _tile_uv(col: int, row: int, u: np.ndarray, v: np.ndarray, cols: int = 3, rows: int = 2) -> np.ndarray:
    """Map face-local (u, v) in [0,1] into one atlas tile with a pixel gutter. glTF UV origin is top-left."""
    tw, th = 1.0 / cols, 1.0 / rows
    g = GUTTER_PX / ATLAS
    x = col * tw + g + u * (tw - 2 * g)
    y = row * th + g + (1.0 - v) * (th - 2 * g)
    return np.stack([x, y], axis=-1)


# --------------------------------------------------------------------------------------------- crate

_CRATE_FACES = [
    # name, normal axis, tile (col,row), origin, U, V   (U x V points outward)
    ("+x", (0, 0), lambda a, b, c: ((a, -b, c), (0, 0, -2 * c), (0, 2 * b, 0))),
    ("-x", (1, 0), lambda a, b, c: ((-a, -b, -c), (0, 0, 2 * c), (0, 2 * b, 0))),
    ("+y", (2, 0), lambda a, b, c: ((-a, b, c), (2 * a, 0, 0), (0, 0, -2 * c))),
    ("-y", (0, 1), lambda a, b, c: ((-a, -b, -c), (2 * a, 0, 0), (0, 0, 2 * c))),
    ("+z", (1, 1), lambda a, b, c: ((-a, -b, c), (2 * a, 0, 0), (0, 2 * b, 0))),
    ("-z", (2, 1), lambda a, b, c: ((a, -b, -c), (-2 * a, 0, 0), (0, 2 * b, 0))),
]


def _crate_height(face: str, u: np.ndarray, v: np.ndarray, size_u: float, size_v: float) -> np.ndarray:
    """Relief in meters along the face normal. Exactly zero on the face border so faces weld closed."""
    du = np.minimum(u, 1 - u) * size_u
    dv = np.minimum(v, 1 - v) * size_v
    d = np.minimum(du, dv)
    frame_w = 0.06
    h = np.where(d < frame_w, 0.012 * np.clip(d / 0.012, 0, 1), 0.0)
    inner = d >= frame_w
    # plank grooves across the inner panel
    planks = 4
    t = (v * planks) % 1.0
    groove = np.exp(-(((t - 0.5) / 0.035) ** 2)) * 0.006
    h = np.where(inner, -groove, h)
    if face == "+z":  # asymmetric diagonal brace on the front face only
        dist = np.abs((u * size_u) - (v * size_v) * (size_u / size_v)) / math.hypot(1, size_u / size_v)
        brace = np.where(dist < 0.045, 0.010, 0.0)
        h = np.where(inner, np.maximum(h, brace), h)
    on_border = (u <= 1e-12) | (u >= 1 - 1e-12) | (v <= 1e-12) | (v >= 1 - 1e-12)
    return np.where(on_border, 0.0, h)


def _crate_textures() -> tuple[bytes, bytes]:
    rng = np.random.default_rng(1)
    base = np.zeros((ATLAS, ATLAS, 3), dtype=np.float64)
    mr = np.zeros((ATLAS, ATLAS, 3), dtype=np.float64)
    yy, xx = np.mgrid[0:ATLAS, 0:ATLAS] / ATLAS
    grain = 0.5 + 0.5 * np.sin(xx * 140 + 6 * np.sin(yy * 9)) * 0.6 + rng.normal(0, 0.05, (ATLAS, ATLAS))
    wood = np.array([0.55, 0.38, 0.20])
    base[:] = wood[None, None, :] * (0.8 + 0.25 * grain[..., None])
    mr[..., 0] = 1.0  # occlusion unused
    mr[..., 1] = np.clip(0.72 + 0.08 * grain, 0, 1)  # roughness (G)
    mr[..., 2] = 0.0  # metallic (B)
    img = Image.fromarray(np.clip(base * 255, 0, 255).astype(np.uint8))
    mri = Image.fromarray(np.clip(mr * 255, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    dm = ImageDraw.Draw(mri)
    tw, th = ATLAS // 3, ATLAS // 2
    for name, (col, row), _ in _CRATE_FACES:
        x0, y0 = col * tw + GUTTER_PX, row * th + GUTTER_PX
        x1, y1 = (col + 1) * tw - GUTTER_PX, (row + 1) * th - GUTTER_PX
        fw = 14
        d.rectangle([x0, y0, x1, y1], outline=(92, 60, 30), width=fw)  # darker frame
        for k in range(1, 4):  # plank grooves
            gy = y0 + (y1 - y0) * k // 4
            d.line([x0 + fw, gy, x1 - fw, gy], fill=(60, 38, 18), width=3)
        for cx, cy in ((x0, y0), (x1 - 22, y0), (x0, y1 - 22), (x1 - 22, y1 - 22)):  # metal corner brackets
            d.rectangle([cx, cy, cx + 22, cy + 22], fill=(150, 152, 158))
            dm.rectangle([cx, cy, cx + 22, cy + 22], fill=(255, 90, 255))  # roughness .35, metallic 1
        if name == "+z":
            d.line([x0 + fw, y1 - fw, x1 - fw, y0 + fw], fill=(78, 50, 24), width=16)
        if name == "+x":  # stencil only on one side: makes mirroring mistakes visible
            try:
                font = ImageFont.load_default(size=34)
            except TypeError:  # very old Pillow
                font = ImageFont.load_default()
            d.text(((x0 + x1) // 2, (y0 + y1) // 2), "MM-01", fill=(25, 25, 25), font=font, anchor="mm")
    return png_bytes(img), png_bytes(mri)


def crate(n: int = 24, size: tuple[float, float, float] = (1.0, 0.8, 0.7)) -> Mesh:
    """The textured asymmetric crate: about 6,900 triangles, one UV island per side, PBR textures."""
    a, b, c = size[0] / 2, size[1] / 2, size[2] / 2
    pos, uvs, tris = [], [], []
    base = 0
    g = np.linspace(0.0, 1.0, n + 1)
    uu, vv = np.meshgrid(g, g, indexing="xy")
    for name, (col, row), geo in _CRATE_FACES:
        o, U, V = (np.array(x, dtype=np.float64) for x in geo(a, b, c))
        normal = np.cross(U, V)
        normal /= np.linalg.norm(normal)
        su, sv = np.linalg.norm(U), np.linalg.norm(V)
        h = _crate_height(name, uu, vv, su, sv)
        p = o + uu[..., None] * U + vv[..., None] * V + h[..., None] * normal
        pos.append(p.reshape(-1, 3))
        uvs.append(_tile_uv(col, row, uu, vv).reshape(-1, 2))
        idx = np.arange((n + 1) * (n + 1)).reshape(n + 1, n + 1)
        v00, v10 = idx[:-1, :-1], idx[:-1, 1:]
        v01, v11 = idx[1:, :-1], idx[1:, 1:]
        t1 = np.stack([v00, v10, v11], axis=-1).reshape(-1, 3)
        t2 = np.stack([v00, v11, v01], axis=-1).reshape(-1, 3)
        tris.append(np.concatenate([t1, t2]) + base)
        base += (n + 1) * (n + 1)
    positions = _snap(np.concatenate(pos))
    positions[:, 1] += b  # rest on the ground plane (bottom-center pivot)
    bc, mrp = _crate_textures()
    mat = Material(
        name="crate_wood",
        base_color_png=bc,
        metallic_roughness_png=mrp,
        metallic_factor=1.0,
        roughness_factor=1.0,
        origin="authored",
    )
    m = Mesh(positions=positions, triangles=np.concatenate(tris), uvs=np.concatenate(uvs), materials=[mat])
    m.normals = m.compute_normals()
    return m


# --------------------------------------------------------------------------------------------- procedural props


def _box_projection(mesh_pos: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split vertices by dominant face axis and project each group into its own atlas tile."""
    fn = np.cross(mesh_pos[tris[:, 1]] - mesh_pos[tris[:, 0]], mesh_pos[tris[:, 2]] - mesh_pos[tris[:, 0]])
    axis = np.argmax(np.abs(fn), axis=1)
    sign = np.sign(fn[np.arange(len(fn)), axis]) >= 0
    group = axis * 2 + (~sign).astype(int)
    new_pos, new_uv, new_tris = [], [], []
    base = 0
    lo, hi = mesh_pos.min(axis=0), mesh_pos.max(axis=0)
    ext = np.maximum(hi - lo, 1e-9)
    for gi in range(6):
        sel = tris[group == gi]
        if len(sel) == 0:
            continue
        used, local = np.unique(sel, return_inverse=True)
        p = mesh_pos[used]
        ax = gi // 2
        others = [k for k in range(3) if k != ax]
        u = (p[:, others[0]] - lo[others[0]]) / ext[others[0]]
        v = (p[:, others[1]] - lo[others[1]]) / ext[others[1]]
        col, row = gi % 3, gi // 3
        new_pos.append(p)
        new_uv.append(_tile_uv(col, row, u, v))
        new_tris.append(local.reshape(-1, 3) + base)
        base += len(used)
    return np.concatenate(new_pos), np.concatenate(new_uv), np.concatenate(new_tris)


def _noise_texture(seed: int, color: tuple[float, float, float], rough: float, metal_bands: bool = False):
    rng = np.random.default_rng(seed)
    small = rng.normal(0, 1, (32, 32))
    big = np.array(Image.fromarray(((small - small.min()) / np.ptp(small) * 255).astype(np.uint8)).resize(
        (ATLAS, ATLAS), Image.BICUBIC), dtype=np.float64) / 255.0
    base = np.array(color)[None, None, :] * (0.75 + 0.5 * big[..., None])
    mr = np.zeros((ATLAS, ATLAS, 3))
    mr[..., 0] = 1.0
    mr[..., 1] = np.clip(rough + 0.15 * (big - 0.5), 0, 1)
    if metal_bands:
        yy = np.arange(ATLAS)[:, None] / ATLAS
        band = ((yy % (1 / 3)) > 0.05) & ((yy % (1 / 3)) < 0.08)
        band = np.broadcast_to(band, (ATLAS, ATLAS))
        base[band] = [0.45, 0.46, 0.48]
        mr[..., 2][band] = 1.0
        mr[..., 1][band] = 0.4
    return (
        png_bytes(Image.fromarray(np.clip(base * 255, 0, 255).astype(np.uint8))),
        png_bytes(Image.fromarray(np.clip(mr * 255, 0, 255).astype(np.uint8))),
    )


def icosphere(subdiv: int = 3) -> tuple[np.ndarray, np.ndarray]:
    t = (1 + 5**0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
         (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    verts = [np.array(p, dtype=np.float64) / np.linalg.norm(p) for p in v]
    faces = list(f)
    for _ in range(subdiv):
        cache: dict = {}

        def mid(i, j, cache=cache):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = verts[i] + verts[j]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        nf = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = nf
    return np.array(verts), np.array(faces, dtype=np.int64)


def rock(seed: int = 7, color=(0.42, 0.40, 0.37)) -> Mesh:
    p, f = icosphere(3)
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(12, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    amp = rng.uniform(0.05, 0.18, 12)
    r = 1.0 + (np.exp((p @ dirs.T - 1.0) * 4.0) * amp).sum(axis=1) - 0.12
    p = p * r[:, None] * np.array([0.6, 0.42, 0.5])
    p[:, 1] -= p[:, 1].min()
    pos, uv, tris = _box_projection(_snap(p), f)
    bc, mrp = _noise_texture(seed, color, 0.85)
    m = Mesh(positions=pos, triangles=tris, uvs=uv,
             materials=[Material(name="rock", base_color_png=bc, metallic_roughness_png=mrp, origin="authored")])
    m.normals = m.compute_normals()
    return m


def barrel(seed: int = 3, color=(0.50, 0.33, 0.18), segments: int = 32, rings: int = 16) -> Mesh:
    H, R = 0.9, 0.3
    ys = np.linspace(0, H, rings + 1)
    th = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    rad = R * (1 + 0.12 * np.sin(math.pi * ys / H))
    ring = np.stack([np.cos(th)[None, :] * rad[:, None], np.repeat(ys[:, None], segments, 1),
                     -np.sin(th)[None, :] * rad[:, None]], axis=-1).reshape(-1, 3)
    pts = [ring, np.array([[0, 0, 0], [0, H, 0]], dtype=np.float64)]
    p = np.concatenate(pts)
    bot_c, top_c = len(ring), len(ring) + 1
    f = []
    for i in range(rings):
        for j in range(segments):
            a = i * segments + j
            b = i * segments + (j + 1) % segments
            c = (i + 1) * segments + (j + 1) % segments
            d = (i + 1) * segments + j
            f += [(a, b, c), (a, c, d)]
    top = rings * segments
    for j in range(segments):
        f.append((bot_c, (j + 1) % segments, j))
        f.append((top_c, top + j, top + (j + 1) % segments))
    pos, uv, tris = _box_projection(_snap(p), np.array(f, dtype=np.int64))
    bc, mrp = _noise_texture(seed, color, 0.7, metal_bands=True)
    m = Mesh(positions=pos, triangles=tris, uvs=uv,
             materials=[Material(name="barrel", base_color_png=bc, metallic_roughness_png=mrp, origin="authored")])
    m.normals = m.compute_normals()
    return m


# --------------------------------------------------------------------------------------------- defect fixtures

_CUBE_V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
                   dtype=np.float64)
_CUBE_F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                    [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]], dtype=np.int64)


def cube() -> Mesh:
    """Closed manifold cube with 8 shared vertices (12 triangles, outward winding)."""
    return Mesh(positions=_CUBE_V.copy(), triangles=_CUBE_F.copy())


def uv_cube() -> Mesh:
    """Same cube stored glTF-style: 24 render vertices split at UV seams. Still closed after welding."""
    pos, uvs, tris = [], [], []
    for k in range(6):
        pair = _CUBE_F[2 * k : 2 * k + 2]
        corners = sorted(set(pair.reshape(-1).tolist()))
        p = _CUBE_V[corners]
        axis = int(np.argmin(np.ptp(p, axis=0)))  # the constant coordinate of this side
        others = [a for a in range(3) if a != axis]
        base = len(pos)
        local = {vi: base + n for n, vi in enumerate(corners)}
        for vi in corners:
            pos.append(_CUBE_V[vi])
            uvs.append(_tile_uv(k % 3, k // 3, _CUBE_V[vi][others[0]], _CUBE_V[vi][others[1]]))
        tris += [[local[v] for v in tri] for tri in pair.tolist()]
    return Mesh(positions=np.array(pos), triangles=np.array(tris), uvs=np.array(uvs))


def open_sheet(n: int = 4) -> Mesh:
    g = np.linspace(0, 1, n + 1)
    uu, vv = np.meshgrid(g, g)
    pos = np.stack([uu, np.zeros_like(uu), vv], axis=-1).reshape(-1, 3)
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    t1 = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:]], -1).reshape(-1, 3)
    t2 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 3)
    return Mesh(positions=pos, triangles=np.concatenate([t1, t2]))


def double_face() -> Mesh:
    m = cube()
    m.triangles = np.concatenate([m.triangles, m.triangles[:1, ::-1]])
    m.face_material = np.zeros(len(m.triangles), dtype=np.int64)
    return m


def zero_area() -> Mesh:
    m = cube()
    mid = np.array([[0.5, 0.0, 0.0]])
    m.positions = np.concatenate([m.positions, mid])
    extra = np.array([[0, 1, 8], [2, 2, 3]])  # collinear sliver + repeated index
    m.triangles = np.concatenate([m.triangles, extra])
    m.face_material = np.zeros(len(m.triangles), dtype=np.int64)
    return m


def flipped() -> Mesh:
    m = cube()
    m.triangles[[2, 3]] = m.triangles[[2, 3]][:, ::-1]  # reverse one side (2 triangles)
    return m


def fin() -> Mesh:
    m = cube()
    m.positions = np.concatenate([m.positions, [[0.5, -0.8, -0.5]]])
    m.triangles = np.concatenate([m.triangles, [[0, 1, 8]]])
    m.face_material = np.zeros(len(m.triangles), dtype=np.int64)
    return m


def bowtie() -> Mesh:
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    return Mesh(positions=pos, triangles=np.array([[0, 1, 2], [0, 3, 4]]))


def mr_ramp() -> Mesh:
    """A textured quad whose metallic-roughness map ramps G (roughness) left->right and B (metallic) top->bottom."""
    ramp = np.zeros((64, 64, 3), dtype=np.uint8)
    ramp[..., 0] = 255
    ramp[..., 1] = np.linspace(0, 255, 64)[None, :].astype(np.uint8)
    ramp[..., 2] = np.linspace(0, 255, 64)[:, None].astype(np.uint8)
    checker = ((np.indices((64, 64)).sum(axis=0) // 8) % 2 * 255).astype(np.uint8)
    base = np.stack([checker] * 3, axis=-1)
    m = Mesh(
        positions=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64),
        triangles=np.array([[0, 1, 2], [0, 2, 3]]),
        uvs=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=np.float64),
        materials=[Material(name="ramp", base_color_png=png_bytes(Image.fromarray(base)),
                            metallic_roughness_png=png_bytes(Image.fromarray(ramp)))],
    )
    return m


# --------------------------------------------------------------------------------------------- extra defect fixtures


def _offset_cube(offset, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    return _CUBE_V * scale + np.asarray(offset, dtype=np.float64), _CUBE_F.copy()


def intersecting_shells() -> Mesh:
    """Two closed cubes that pass through each other: each is a clean closed manifold, together they intersect."""
    p1, f1 = _offset_cube((0, 0, 0))
    p2, f2 = _offset_cube((0.5, 0.35, 0.4))
    return Mesh(positions=np.concatenate([p1, p2]), triangles=np.concatenate([f1, f2 + 8]))


def separate_shells() -> Mesh:
    """Two closed cubes with a gap between them: two components, no intersection."""
    p1, f1 = _offset_cube((0, 0, 0))
    p2, f2 = _offset_cube((1.5, 0, 0))
    return Mesh(positions=np.concatenate([p1, p2]), triangles=np.concatenate([f1, f2 + 8]))


def touching_shells() -> Mesh:
    """Two cubes whose faces lie in the same plane (contact, no penetration): numerically ambiguous."""
    p1, f1 = _offset_cube((0, 0, 0))
    p2, f2 = _offset_cube((1.0, 0.25, 0.25), 0.5)
    return Mesh(positions=np.concatenate([p1, p2]), triangles=np.concatenate([f1, f2 + 8]))


def mirrored_crate() -> Mesh:
    """The crate mirrored in X with winding corrected: the stencil must now read backwards in previews."""
    m = crate(n=8)
    m.positions = m.positions * np.array([-1.0, 1.0, 1.0])
    m.triangles = m.triangles[:, ::-1].copy()
    m.normals = m.compute_normals()
    return m


# --------------------------------------------------------------------------------------------- evaluation corpus
# Twelve authored props for experiment E04: four rounded, four angular, four with thin features.


def _box_grid(lo, hi, n: int) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    a, b, c = (hi - lo) / 2
    center = (hi + lo) / 2
    g = np.linspace(0.0, 1.0, n + 1)
    uu, vv = np.meshgrid(g, g, indexing="xy")
    pos, tris, base = [], [], 0
    for _name, _tile, geo in _CRATE_FACES:
        o, U, V = (np.array(x, dtype=np.float64) for x in geo(a, b, c))
        p = o + uu[..., None] * U + vv[..., None] * V + center
        pos.append(p.reshape(-1, 3))
        idx = np.arange((n + 1) * (n + 1)).reshape(n + 1, n + 1)
        t1 = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:]], axis=-1).reshape(-1, 3)
        t2 = np.stack([idx[:-1, :-1], idx[1:, 1:], idx[1:, :-1]], axis=-1).reshape(-1, 3)
        tris.append(np.concatenate([t1, t2]) + base)
        base += (n + 1) * (n + 1)
    return np.concatenate(pos), np.concatenate(tris)


def _cylinder(center, radius: float, height: float, segments: int = 24, rings: int = 6) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    ys = np.linspace(0, height, rings + 1)
    th = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    shape = (rings + 1, segments)
    ring = np.stack([np.broadcast_to(np.cos(th)[None, :] * radius + cx, shape), np.repeat(ys[:, None], segments, 1) + cy,
                     np.broadcast_to(-np.sin(th)[None, :] * radius + cz, shape)], axis=-1).reshape(-1, 3)
    p = np.concatenate([ring, [[cx, cy, cz], [cx, cy + height, cz]]])
    bot_c, top_c = len(ring), len(ring) + 1
    f = []
    for i in range(rings):
        for j in range(segments):
            a, b = i * segments + j, i * segments + (j + 1) % segments
            c, d = (i + 1) * segments + (j + 1) % segments, (i + 1) * segments + j
            f += [(a, b, c), (a, c, d)]
    top = rings * segments
    for j in range(segments):
        f.append((bot_c, (j + 1) % segments, j))
        f.append((top_c, top + j, top + (j + 1) % segments))
    return p, np.array(f, dtype=np.int64)


def _compound(parts: list[tuple[np.ndarray, np.ndarray]], seed: int, color, rough: float, name: str) -> Mesh:
    pos, tris, base = [], [], 0
    for p, f in parts:
        pos.append(p)
        tris.append(f + base)
        base += len(p)
    P, F = _snap(np.concatenate(pos)), np.concatenate(tris)
    P[:, 1] -= P[:, 1].min()
    p2, uv, t2 = _box_projection(P, F)
    bc, mrp = _noise_texture(seed, color, rough)
    m = Mesh(positions=p2, triangles=t2, uvs=uv,
             materials=[Material(name=name, base_color_png=bc, metallic_roughness_png=mrp, origin="authored")])
    m.normals = m.compute_normals()
    return m


def orb() -> Mesh:
    p, f = icosphere(4)
    return _compound([(p * 0.4, f)], 21, (0.55, 0.52, 0.6), 0.5, "orb")


def pillar() -> Mesh:
    return _compound([_cylinder((0, 0, 0), 0.22, 1.2, segments=40, rings=24)], 22, (0.7, 0.68, 0.62), 0.8, "pillar")


def pedestal() -> Mesh:
    return _compound([_box_grid((-0.5, 0, -0.5), (0.5, 0.2, 0.5), 10), _box_grid((-0.35, 0.205, -0.35), (0.35, 0.795, 0.35), 10),
                      _box_grid((-0.45, 0.8, -0.45), (0.45, 0.95, 0.45), 10)], 23, (0.62, 0.6, 0.58), 0.75, "pedestal")


def chest() -> Mesh:
    return _compound([_box_grid((-0.45, 0, -0.3), (0.45, 0.45, 0.3), 12), _box_grid((-0.47, 0.455, -0.32), (0.47, 0.6, 0.32), 12)],
                     24, (0.45, 0.28, 0.15), 0.7, "chest")


def anvil() -> Mesh:
    return _compound([_box_grid((-0.25, 0, -0.18), (0.25, 0.15, 0.18), 8), _box_grid((-0.12, 0.155, -0.1), (0.12, 0.345, 0.1), 8),
                      _box_grid((-0.4, 0.35, -0.14), (0.35, 0.5, 0.14), 10)], 25, (0.3, 0.31, 0.33), 0.45, "anvil")


def table() -> Mesh:
    legs = [_box_grid((x - 0.025, 0, z - 0.025), (x + 0.025, 0.695, z + 0.025), 6) for x in (-0.55, 0.55) for z in (-0.3, 0.3)]
    return _compound([_box_grid((-0.6, 0.7, -0.35), (0.6, 0.75, 0.35), 14), *legs], 26, (0.52, 0.36, 0.22), 0.7, "table")


def signpost() -> Mesh:
    return _compound([_box_grid((-0.02, 0, -0.02), (0.02, 1.5, 0.02), 8), _box_grid((-0.35, 1.1, 0.025), (0.35, 1.35, 0.055), 12)],
                     27, (0.5, 0.4, 0.3), 0.8, "signpost")


def stool() -> Mesh:
    legs = [_cylinder((0.18 * math.cos(a), 0, 0.18 * math.sin(a)), 0.018, 0.445, segments=10, rings=4)
            for a in (0.3, 0.3 + 2 * math.pi / 3, 0.3 + 4 * math.pi / 3)]
    return _compound([_cylinder((0, 0.45, 0), 0.22, 0.04, segments=36, rings=2), *legs], 28, (0.4, 0.3, 0.2), 0.75, "stool")


def fence() -> Mesh:
    posts = [_box_grid((x - 0.03, 0, -0.03), (x + 0.03, 0.9, 0.03), 6) for x in (-0.6, 0.0, 0.6)]
    rails = [_box_grid((-0.7, y, 0.035), (0.7, y + 0.08, 0.055), 10) for y in (0.25, 0.65)]
    return _compound([*posts, *rails], 29, (0.55, 0.5, 0.42), 0.85, "fence")


CORPUS = {
    "rounded": {"rock_a": lambda: rock(seed=7), "rock_b": lambda: rock(seed=11), "barrel": barrel, "orb": orb},
    "angular": {"crate": lambda: crate(n=16), "pedestal": pedestal, "chest": chest, "anvil": anvil},
    "thin": {"table": table, "signpost": signpost, "stool": stool, "fence": fence},
}
CORPUS_FLAT = {name: fn for group in CORPUS.values() for name, fn in group.items()}


DEFECT_FIXTURES = {
    "cube": cube,
    "uv_cube": uv_cube,
    "open_sheet": open_sheet,
    "double_face": double_face,
    "zero_area": zero_area,
    "flipped": flipped,
    "fin": fin,
    "bowtie": bowtie,
    "intersecting_shells": intersecting_shells,
    "separate_shells": separate_shells,
    "touching_shells": touching_shells,
    "mirrored_crate": mirrored_crate,
    "mr_ramp": mr_ramp,
}
