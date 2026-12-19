"""Measured geometric quality (plan S04 / ALGORITHMS, "Optimization and geometric quality").

* Bidirectional sampled surface distance, normalized by the original bounding diagonal D:
  RMS, p95 and sampled max. These are sampled estimates, not exact Hausdorff bounds.
* Silhouette IoU from 12 fixed orthographic cameras (8 azimuths + 4 elevated) with shared framing.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from .diagnostics import topology
from .mesh import Mesh


def sample_surface(mesh: Mesh, n: int, seed: int, min_per_component: int = 8) -> np.ndarray:
    """Area-weighted seeded samples, with a minimum allocation for every connected component."""
    rng = np.random.default_rng(seed)
    areas = mesh.face_areas()
    total = areas.sum()
    if total <= 0:
        return np.zeros((0, 3))
    counts = np.zeros(len(areas), dtype=np.int64)
    comps = topology(mesh)["_components"]
    reserve = min(min_per_component * len(comps), n // 2)
    per = reserve // max(len(comps), 1)
    for comp in comps:
        w = areas[comp]
        if w.sum() <= 0 or per == 0:
            continue
        picks = rng.choice(comp, size=per, p=w / w.sum())
        np.add.at(counts, picks, 1)
    rest = n - int(counts.sum())
    if rest > 0:
        picks = rng.choice(len(areas), size=rest, p=areas / total)
        np.add.at(counts, picks, 1)
    fi = np.repeat(np.arange(len(areas)), counts)
    r1 = np.sqrt(rng.random(len(fi)))
    r2 = rng.random(len(fi))
    p, t = mesh.positions, mesh.triangles[fi]
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    return (1 - r1)[:, None] * a + (r1 * (1 - r2))[:, None] * b + (r1 * r2)[:, None] * c


def _closest_dist(points: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance from each point (P,3) to the nearest triangle. Triangles are (F,3) shared by all
    points, or (P,K,3) per point (Ericson's closest-point regions, vectorized)."""
    P = points[:, None, :]
    if a.ndim == 2:
        a, b, c = a[None], b[None], c[None]
    ab, ac = b - a, c - a
    ap, bp, cp = P - a, P - b, P - c
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
    res = a + ab * (vb / denom)[..., None] + ac * (vc / denom)[..., None]  # face interior
    with np.errstate(divide="ignore", invalid="ignore"):
        m_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        res = np.where(m_ab[..., None], a + ab * np.nan_to_num(d1 / (d1 - d3))[..., None], res)
        m_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        res = np.where(m_ac[..., None], a + ac * np.nan_to_num(d2 / (d2 - d6))[..., None], res)
        m_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t_bc = np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))
        res = np.where(m_bc[..., None], b + (c - b) * t_bc[..., None], res)
    shape = np.broadcast_shapes(res.shape, a.shape)
    res = np.where(((d1 <= 0) & (d2 <= 0))[..., None], np.broadcast_to(a, shape), res)
    res = np.where(((d3 >= 0) & (d4 <= d3))[..., None], np.broadcast_to(b, shape), res)
    res = np.where(((d6 >= 0) & (d5 <= d6))[..., None], np.broadcast_to(c, shape), res)
    return np.sqrt(((P - res) ** 2).sum(-1)).min(axis=1)


def point_mesh_distance(points: np.ndarray, mesh: Mesh, k: int = 24, chunk: int = 256) -> np.ndarray:
    """Exact nearest-surface distance with an AABB lower-bound prefilter.

    For each point the K triangles with the smallest bounding-box distance are tested exactly. If the
    best exact distance is larger than the (K+1)-th lower bound, that point falls back to all triangles,
    so the result is exact either way."""
    p, t = mesh.positions, mesh.triangles
    a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    tmin = np.minimum(np.minimum(a, b), c)
    tmax = np.maximum(np.maximum(a, b), c)
    F = len(t)
    k = min(k, F)
    out = np.empty(len(points))
    for s in range(0, len(points), chunk):
        q = points[s : s + chunk]
        gap = np.maximum(np.maximum(tmin[None] - q[:, None], q[:, None] - tmax[None]), 0.0)
        lb = np.sqrt((gap**2).sum(-1))
        if k == F:
            out[s : s + chunk] = _closest_dist(q, a, b, c)
            continue
        part = np.argpartition(lb, k, axis=1)
        idx = part[:, :k]
        kth = np.take_along_axis(lb, part[:, k : k + 1], axis=1)[:, 0]
        exact = _closest_dist(q, a[idx], b[idx], c[idx])
        bad = exact > kth
        if bad.any():
            exact[bad] = np.array([_closest_dist(q[i : i + 1], a, b, c)[0] for i in np.where(bad)[0]])
        out[s : s + chunk] = exact
    return out


def surface_distance(original: Mesh, candidate: Mesh, samples: int = 2000, seed: int = 0) -> dict:
    D = original.diagonal()
    fwd = point_mesh_distance(sample_surface(original, samples, seed), candidate) / D
    back = point_mesh_distance(sample_surface(candidate, samples, seed + 1), original) / D
    both = np.concatenate([fwd, back])
    return {
        "samples_per_direction": samples,
        "seed": seed,
        "rms": float(np.sqrt(np.mean(both**2))),
        "p95": float(np.percentile(both, 95)),
        "max_sampled": float(both.max()),
        "original_to_candidate_p95": float(np.percentile(fwd, 95)),
        "candidate_to_original_p95": float(np.percentile(back, 95)),
        "normalized_by": "original bounding diagonal",
    }


def camera_directions() -> list[tuple[str, np.ndarray]]:
    cams = []
    for k in range(8):
        az = math.radians(45 * k)
        cams.append((f"az{45 * k:03d}", np.array([math.sin(az), 0.0, math.cos(az)])))
    el = math.radians(35)
    for k in range(4):
        az = math.radians(45 + 90 * k)
        cams.append((f"el35_az{45 + 90 * k:03d}",
                     np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])))
    return cams


def silhouette_mask(mesh: Mesh, direction: np.ndarray, center: np.ndarray, radius: float, res: int) -> np.ndarray:
    d = direction / np.linalg.norm(direction)
    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, d)
    right /= np.linalg.norm(right)
    up2 = np.cross(d, right)
    rel = mesh.positions - center
    x = (rel @ right / radius * 0.5 + 0.5) * res
    y = (0.5 - rel @ up2 / radius * 0.5) * res
    img = Image.new("1", (res, res), 0)
    draw = ImageDraw.Draw(img)
    for a, b, c in mesh.triangles.tolist():
        draw.polygon([(x[a], y[a]), (x[b], y[b]), (x[c], y[c])], fill=1)
    return np.asarray(img, dtype=bool)


def silhouette_iou(original: Mesh, candidate: Mesh, res: int = 160) -> dict:
    lo, hi = original.bounds()
    center = (lo + hi) / 2
    radius = 0.5 * original.diagonal() * 1.05
    views = {}
    for name, d in camera_directions():
        m1 = silhouette_mask(original, d, center, radius, res)
        m2 = silhouette_mask(candidate, d, center, radius, res)
        union = np.logical_or(m1, m2).sum()
        views[name] = float(np.logical_and(m1, m2).sum() / union) if union else 1.0
    vals = list(views.values())
    return {"cameras": len(vals), "resolution": res, "min": min(vals), "mean": float(np.mean(vals)), "views": views}
