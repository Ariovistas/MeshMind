"""Conservative repair (plan S04 / ALGORITHMS, "Conservative repair and topology").

Works on a copy, never on source bytes. Removes zero-area and duplicate faces, compacts unreferenced
vertices and makes winding consistent across shared edges. A closed component may be flipped outward by
signed volume; an open surface's outward side cannot be inferred and is left alone. Holes are never filled
and small parts are never deleted. If the change exceeds the tolerance the candidate is rejected.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .diagnostics import _edge_table, public, topology, weld_map
from .mesh import Mesh

MAX_AREA_CHANGE = 1e-3  # normalized surface-area change allowed by the default repair profile


def repair(mesh: Mesh, max_area_change: float = MAX_AREA_CHANGE) -> tuple[Mesh, dict]:
    before = topology(mesh)
    work = mesh.copy()
    remove = {int(i): "degenerate" for i in before["_degenerate_idx"]}
    for i in before["_duplicate_idx"]:
        remove.setdefault(int(i), "duplicate")
    keep = np.array([i for i in range(work.face_count) if i not in remove], dtype=np.int64)
    areas = mesh.face_areas()
    unique_area = float(areas[keep].sum()) if len(keep) else 0.0
    work.triangles = work.triangles[keep]
    work.face_material = work.face_material[keep]

    # Consistent winding by breadth-first propagation over manifold (2-face) edges.
    wt = weld_map(work)[work.triangles]
    table = _edge_table(wt)
    adj: list[list[tuple[int, bool]]] = [[] for _ in range(len(wt))]
    for incid in table.values():
        if len(incid) != 2:
            continue
        (f1, i1, j1), (f2, i2, j2) = incid
        same_direction = i1 == i2 and j1 == j2
        adj[f1].append((f2, same_direction))
        adj[f2].append((f1, same_direction))
    flip = np.zeros(len(wt), dtype=bool)
    seen = np.zeros(len(wt), dtype=bool)
    unresolved = 0
    comps: list[list[int]] = []
    for s in range(len(wt)):
        if seen[s]:
            continue
        seen[s] = True
        comp = [s]
        q = deque([s])
        while q:
            f = q.popleft()
            for g, same in adj[f]:
                want = flip[f] ^ same  # neighbor must traverse the shared edge the other way
                if not seen[g]:
                    seen[g] = True
                    flip[g] = want
                    comp.append(g)
                    q.append(g)
                elif flip[g] != want:
                    unresolved += 1
        comps.append(comp)
    tris = work.triangles.copy()
    tris[flip] = tris[flip][:, ::-1]
    outward_flips = 0
    p = work.positions
    for comp in comps:
        ci = np.array(comp)
        sub = wt[ci]
        closed = all(len(v) == 2 for v in _edge_table(sub).values())
        if not closed:
            continue
        t = tris[ci]
        vol = float(np.einsum("ij,ij->i", p[t[:, 0]], np.cross(p[t[:, 1]], p[t[:, 2]])).sum() / 6.0)
        if vol < 0:
            tris[ci] = t[:, ::-1]
            flip[ci] = ~flip[ci]
            outward_flips += len(ci)
    work.triangles = tris
    work, _ = work.compact()
    if work.normals is not None:
        work.normals = work.compute_normals()

    after = topology(work)
    area_after = work.surface_area()
    area_change = abs(area_after - unique_area) / unique_area if unique_area > 0 else 1.0
    lo0, hi0 = mesh.bounds()
    lo1, hi1 = work.bounds()
    diag = mesh.diagonal()
    bounds_change = float(max(np.abs(lo1 - lo0).max(), np.abs(hi1 - hi0).max()) / diag) if diag else 0.0
    accepted = area_change <= max_area_change and bounds_change <= max_area_change
    reasons_count: dict[str, int] = {}
    for r in remove.values():
        reasons_count[r] = reasons_count.get(r, 0) + 1
    audit = {
        "accepted": bool(accepted),
        "changed": bool(remove or flip.any()),
        "removed_faces": [{"face": k, "reason": v} for k, v in sorted(remove.items())][:500],
        "removed_by_reason": reasons_count,
        "flipped_faces": int(flip.sum()),
        "outward_flips": int(outward_flips),
        "unresolved_orientation": int(unresolved),
        "normalized_area_change": area_change,
        "normalized_bounds_change": bounds_change,
        "vertices": {"before": mesh.vertex_count, "after": work.vertex_count},
        "faces": {"before": mesh.face_count, "after": work.face_count},
        "before": public(before),
        "after": public(after),
        "holes_filled": 0,
        "parts_deleted": 0,
        "policy": "conservative: no hole filling, no part deletion, source bytes untouched",
    }
    if not accepted:
        audit["rejection"] = "Repair changed the surface more than the profile allows; the original is kept."
        return mesh, audit
    return work, audit
