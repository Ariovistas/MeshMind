"""Geometry, UV and material diagnostics (plan S04 / ALGORITHMS, canonical mesh and repair pages).

Topology is measured on a seam-aware *analysis graph*: render vertices are welded by position with a
scale-relative tolerance, so UV seams and material borders are not reported as holes. Counts on the
raw render mesh are kept alongside for comparison.
"""

from __future__ import annotations

import io
from collections import defaultdict

import numpy as np
from PIL import Image

from .errors import InvalidInput
from .mesh import Mesh

WELD_REL = 1e-6  # position weld tolerance x bounding diagonal
AREA_REL = 1e-12  # zero-area threshold x diagonal^2
UV_GRID = 256


def weld_map(mesh: Mesh, rel: float = WELD_REL) -> np.ndarray:
    diag = mesh.diagonal()
    if diag <= 0:
        raise InvalidInput("mesh.zero_extent", "The mesh has zero size, so scale-relative checks are undefined.")
    tol = rel * diag
    key = np.round(mesh.positions / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


class _UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def _edge_table(tris: np.ndarray):
    """Undirected edge key -> list of (face, directed (i,j))."""
    table: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(tris.tolist()):
        for i, j in ((a, b), (b, c), (c, a)):
            table[(i, j) if i < j else (j, i)].append((fi, i, j))
    return table


def topology(mesh: Mesh, tris_override: np.ndarray | None = None) -> dict:
    """Combinatorial topology on the welded analysis graph."""
    wmap = weld_map(mesh)
    raw = mesh.triangles if tris_override is None else tris_override
    wt = wmap[raw]
    diag = mesh.diagonal()
    area = mesh.face_areas() if tris_override is None else _areas(mesh.positions, raw)
    repeated = (wt[:, 0] == wt[:, 1]) | (wt[:, 1] == wt[:, 2]) | (wt[:, 0] == wt[:, 2])
    zero_area = (~repeated) & (area <= AREA_REL * diag * diag)
    degenerate = repeated | zero_area
    good = np.where(~degenerate)[0]
    st = np.sort(wt[good], axis=1)
    _, first_idx, counts = np.unique(st, axis=0, return_index=True, return_counts=True)
    dup_mask = np.ones(len(good), dtype=bool)
    dup_mask[first_idx] = False
    duplicate_faces = good[dup_mask]

    table = _edge_table(wt[good])
    boundary = nonmanifold = conflicts = 0
    uf = _UnionFind(len(good))
    for incid in table.values():
        k = len(incid)
        if k == 1:
            boundary += 1
        elif k > 2:
            nonmanifold += 1
        if k == 2:
            (f1, i1, j1), (f2, i2, j2) = incid
            if i1 == i2 and j1 == j2:
                conflicts += 1
        for x in range(1, k):
            uf.union(incid[0][0], incid[x][0])
    comps = defaultdict(list)
    for li in range(len(good)):
        comps[uf.find(li)].append(li)

    # Non-manifold ("bow-tie") vertices: faces around a vertex form more than one edge-connected fan.
    vert_faces: dict[int, list[int]] = defaultdict(list)
    for li, (a, b, c) in enumerate(wt[good].tolist()):
        for v in (a, b, c):
            vert_faces[v].append(li)
    nm_vertices = 0
    gt = wt[good]
    for v, fl in vert_faces.items():
        if len(fl) < 2:
            continue
        local = _UnionFind(len(fl))
        by_other: dict[int, list[int]] = defaultdict(list)
        for k, fidx in enumerate(fl):
            for o in gt[fidx].tolist():
                if o != v:
                    by_other[o].append(k)
        for ks in by_other.values():
            for x in range(1, len(ks)):
                local.union(ks[0], ks[x])
        if len({local.find(k) for k in range(len(fl))}) > 1:
            nm_vertices += 1

    raw_boundary = sum(1 for v in _edge_table(raw[~degenerate]).values() if len(v) == 1)
    if len(good) == 0:
        cls = "UNKNOWN"
    elif nonmanifold or nm_vertices:
        cls = "NON_MANIFOLD"
    elif boundary == 0:
        cls = "CLOSED_MANIFOLD"
    else:
        cls = "OPEN_MANIFOLD"

    signed_volume = None
    if cls == "CLOSED_MANIFOLD" and conflicts == 0:
        p = mesh.positions
        t = raw[good]
        signed_volume = float(np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6.0)
    return {
        "classification": cls,
        "consistent_winding": conflicts == 0,
        "faces": int(len(raw)),
        "render_vertices": int(len(mesh.positions)),
        "welded_vertices": int(len(np.unique(wmap[np.unique(raw)]))) if len(raw) else 0,
        "unreferenced_vertices": int(len(mesh.positions) - len(np.unique(raw))),
        "degenerate_faces": int(degenerate.sum()),
        "zero_area_faces": int(zero_area.sum()),
        "repeated_index_faces": int(repeated.sum()),
        "duplicate_faces": int(len(duplicate_faces)),
        "boundary_edges": int(boundary),
        "nonmanifold_edges": int(nonmanifold),
        "nonmanifold_vertices": int(nm_vertices),
        "orientation_conflicts": int(conflicts),
        "components": int(len(comps)),
        "seam_edges": int(max(raw_boundary - boundary, 0)),
        "signed_volume": signed_volume,
        "outward": None if signed_volume is None else signed_volume > 0,
        "self_intersections": "not_checked",
        "_degenerate_idx": np.where(degenerate)[0],
        "_duplicate_idx": duplicate_faces,
        "_components": [good[np.array(v)] for v in comps.values()],
    }


def _areas(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    if len(t) == 0:
        return np.zeros(0)
    return 0.5 * np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)


def public(d: dict) -> dict:
    """Drop private working arrays (keys starting with '_')."""
    return {k: v for k, v in d.items() if not k.startswith("_")}


def uv_report(mesh: Mesh, grid: int = UV_GRID) -> dict:
    if mesh.uvs is None:
        return {"has_uv": False}
    uv = mesh.uvs
    t = mesh.triangles
    a, b, c = uv[t[:, 0]], uv[t[:, 1]], uv[t[:, 2]]
    uv_area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    outside = int(np.sum((uv < 0) | (uv > 1)))
    zero_uv = int(np.sum(uv_area <= 1e-14))
    cover = np.zeros((grid, grid), dtype=np.int32)
    px = (np.arange(grid) + 0.5) / grid
    for (x0, y0), (x1, y1), (x2, y2) in zip(a.tolist(), b.tolist(), c.tolist(), strict=False):
        lo_x = max(int(np.floor(min(x0, x1, x2) * grid)), 0)
        hi_x = min(int(np.ceil(max(x0, x1, x2) * grid)), grid)
        lo_y = max(int(np.floor(min(y0, y1, y2) * grid)), 0)
        hi_y = min(int(np.ceil(max(y0, y1, y2) * grid)), grid)
        if hi_x <= lo_x or hi_y <= lo_y:
            continue
        X, Y = np.meshgrid(px[lo_x:hi_x], px[lo_y:hi_y])
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-18:
            continue
        l1 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / d
        l2 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / d
        l3 = 1 - l1 - l2
        eps = 1e-9  # strict interior: shared-edge contacts are not overlaps
        inside = (l1 > eps) & (l2 > eps) & (l3 > eps)
        cover[lo_y:hi_y, lo_x:hi_x] += inside
    covered = int((cover > 0).sum())
    overlapped = int((cover > 1).sum())
    world = mesh.face_areas()
    total_uv, total_world = float(uv_area.sum()), float(world.sum())
    ratio = None
    if total_uv > 0 and total_world > 0:
        r = (uv_area / total_uv) / np.maximum(world / total_world, 1e-30)
        ok = world > 0
        ratio = {"p05": float(np.percentile(r[ok], 5)), "median": float(np.median(r[ok])),
                 "p95": float(np.percentile(r[ok], 95))}
    return {
        "has_uv": True,
        "grid": grid,
        "corners_outside_0_1": outside,
        "zero_uv_area_faces": zero_uv,
        "atlas_coverage": covered / (grid * grid),
        "overlap_fraction_of_covered": (overlapped / covered) if covered else 0.0,
        "area_ratio_distribution": ratio,
        "note": "Sampled on a fixed grid; mirrored islands are not supported in this profile.",
    }


def material_report(mesh: Mesh) -> list[dict]:
    out = []
    for i, m in enumerate(mesh.materials):
        entry = {
            "index": i,
            "name": m.name,
            "origin": m.origin,
            "faces": int(np.sum(mesh.face_material == i)),
            "base_color_factor": [round(float(x), 4) for x in m.base_color_factor],
            "metallic_factor": float(m.metallic_factor),
            "roughness_factor": float(m.roughness_factor),
        }
        for key, png in (("base_color_texture", m.base_color_png), ("metallic_roughness_texture", m.metallic_roughness_png)):
            if png is None:
                entry[key] = None
                continue
            with Image.open(io.BytesIO(png)) as im:
                im = im.convert("RGB")
                arr = np.asarray(im, dtype=np.float64) / 255.0
                info = {"width": im.width, "height": im.height}
                if key == "metallic_roughness_texture":
                    info["roughness_G_mean"] = round(float(arr[..., 1].mean()), 3)
                    info["metallic_B_mean"] = round(float(arr[..., 2].mean()), 3)
                else:
                    info["mean_srgb"] = [round(float(x), 3) for x in arr.reshape(-1, 3).mean(axis=0)]
            entry[key] = info
        out.append(entry)
    return out


def inspect(mesh: Mesh, *, intersections: bool = True) -> dict:
    lo, hi = mesh.bounds()
    topo = public(topology(mesh))
    if intersections:
        from .intersect import self_intersections

        si = self_intersections(mesh)
        topo["self_intersections"] = si["status"]
        topo["self_intersection_detail"] = {k: si[k] for k in ("pairs", "faces_involved", "coplanar_contacts",
                                                               "candidate_pairs", "method") if k in si}
    return {
        "bounds_m": {"min": [round(float(x), 6) for x in lo], "max": [round(float(x), 6) for x in hi]},
        "size_m": [round(float(x), 6) for x in (hi - lo)],
        "diagonal_m": round(mesh.diagonal(), 6),
        "surface_area_m2": round(mesh.surface_area(), 6),
        "triangles": mesh.face_count,
        "topology": topo,
        "uv": uv_report(mesh),
        "materials": material_report(mesh),
    }
