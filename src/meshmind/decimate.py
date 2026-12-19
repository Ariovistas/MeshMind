"""Triangle reduction.

`qem_decimate` is a quadric-error half-edge collapse (Garland-Heckbert style) written in plain Python.
It is MeshMind's local stand-in for the plan's Blender collapse-decimation baseline. Vertices on render
boundaries (UV seams, material borders, open edges) are locked, so UV islands keep their outlines and
every surviving vertex keeps its original UV: no texture rebake is needed. A collapse is refused when it
would flip a face, create a sliver or break the link condition (which would make the mesh non-manifold).

`cluster_decimate` is the plan's "simple unvalidated decimation baseline": vertex clustering on a grid
that ignores seams. It exists only so reports can show what MeshMind's checks protect against.
"""

from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np

from .mesh import Mesh


def _render_boundary_vertices(tris: np.ndarray, n: int) -> np.ndarray:
    count: dict[tuple[int, int], int] = defaultdict(int)
    for a, b, c in tris.tolist():
        for i, j in ((a, b), (b, c), (c, a)):
            count[(i, j) if i < j else (j, i)] += 1
    locked = np.zeros(n, dtype=bool)
    for (i, j), k in count.items():
        if k != 2:
            locked[i] = locked[j] = True
    return locked


def qem_decimate(mesh: Mesh, targets: list[int], *, min_normal_dot: float = 0.2) -> list[Mesh | None]:
    """Collapse towards each target face count (descending). Returns a snapshot per target, or None
    for targets that could not be reached without breaking a constraint."""
    targets = sorted(set(int(t) for t in targets), reverse=True)
    P = mesh.positions
    T = mesh.triangles
    n = len(P)
    faces = [list(t) for t in T.tolist()]
    alive_f = [True] * len(faces)
    vf: list[set[int]] = [set() for _ in range(n)]
    for fi, (a, b, c) in enumerate(faces):
        vf[a].add(fi)
        vf[b].add(fi)
        vf[c].add(fi)
    locked = _render_boundary_vertices(T, n)

    # Per-vertex quadrics from area-weighted face planes.
    e1 = P[T[:, 1]] - P[T[:, 0]]
    e2 = P[T[:, 2]] - P[T[:, 0]]
    cr = np.cross(e1, e2)
    area2 = np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(area2, 1e-300)[:, None]
    d = -np.einsum("ij,ij->i", nrm, P[T[:, 0]])
    plane = np.concatenate([nrm, d[:, None]], axis=1)
    Kf = plane[:, :, None] * plane[:, None, :] * (area2 / 2)[:, None, None]
    Q = np.zeros((n, 4, 4))
    for k in range(3):
        np.add.at(Q, T[:, k], Kf)
    diag = mesh.diagonal() or 1.0

    version = [0] * n
    heap: list[tuple[float, int, int, int, int]] = []

    def neighbors(u: int) -> set[int]:
        s: set[int] = set()
        for f in vf[u]:
            s.update(faces[f])
        s.discard(u)
        return s

    def push(u: int, v: int) -> None:
        if locked[u]:
            return
        vh = np.append(P[v], 1.0)
        cost = float(vh @ (Q[u] + Q[v]) @ vh) / (diag * diag)
        heapq.heappush(heap, (cost, u, v, version[u], version[v]))

    for u in range(n):
        if locked[u]:
            continue
        for v in neighbors(u):
            push(u, v)

    def face_normal(a, b, c):
        return np.cross(P[b] - P[a], P[c] - P[a])

    face_count = len(faces)
    results: dict[int, Mesh | None] = {}
    ti = 0
    while ti < len(targets) and face_count <= targets[ti]:
        results[targets[ti]] = _snapshot(mesh, faces, alive_f)
        ti += 1
    while ti < len(targets) and heap:
        cost, u, v, vu, vv = heapq.heappop(heap)
        if vu != version[u] or vv != version[v] or not vf[u] or not vf[v]:
            continue
        shared = vf[u] & vf[v]
        if not shared:
            continue
        # Link condition: common neighbors must be exactly the opposite vertices of the shared faces.
        opposite = set()
        for f in shared:
            opposite.update(x for x in faces[f] if x != u and x != v)
        if (neighbors(u) & neighbors(v)) != opposite:
            continue
        ok = True
        for f in vf[u] - shared:
            a, b, c = faces[f]
            old = face_normal(a, b, c)
            na = [v if x == u else x for x in (a, b, c)]
            new = face_normal(*na)
            ln_old, ln_new = np.linalg.norm(old), np.linalg.norm(new)
            if ln_new <= 1e-12 * diag * diag or np.dot(old, new) < min_normal_dot * ln_old * ln_new:
                ok = False
                break
        if not ok:
            continue
        for f in shared:
            alive_f[f] = False
            for x in faces[f]:
                vf[x].discard(f)
            face_count -= 1
        for f in list(vf[u]):
            faces[f] = [v if x == u else x for x in faces[f]]
            vf[v].add(f)
        vf[u] = set()
        Q[v] += Q[u]
        # Only v's quadric changed, so only edges touching v need new costs.
        version[u] += 1
        version[v] += 1
        for w in neighbors(v):
            push(v, w)
            push(w, v)
        while ti < len(targets) and face_count <= targets[ti]:
            results[targets[ti]] = _snapshot(mesh, faces, alive_f)
            ti += 1
    return [results.get(t) for t in sorted(set(int(t) for t in targets), reverse=True)]


def _snapshot(src: Mesh, faces: list[list[int]], alive: list[bool]) -> Mesh:
    keep = [i for i, a in enumerate(alive) if a]
    tris = np.array([faces[i] for i in keep], dtype=np.int64).reshape(-1, 3)
    m = Mesh(
        positions=src.positions,
        triangles=tris,
        uvs=src.uvs,
        normals=None,
        face_material=src.face_material[np.array(keep, dtype=np.int64)],
        materials=src.materials,
    )
    m, _ = m.compact()
    m.normals = m.compute_normals()
    return m


def cluster_decimate(mesh: Mesh, target: int) -> Mesh:
    """Naive vertex clustering (ignores seams and UVs). Baseline for comparison only."""
    lo, hi = mesh.bounds()
    ext = np.maximum(hi - lo, 1e-12)
    best = None
    for cells in range(4, 129, 2):
        key = np.floor((mesh.positions - lo) / ext * cells).clip(0, cells - 1).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        k = inv.max() + 1
        cnt = np.bincount(inv, minlength=k).astype(np.float64)
        pos = np.stack([np.bincount(inv, weights=mesh.positions[:, a], minlength=k) for a in range(3)], 1) / cnt[:, None]
        uv = None
        if mesh.uvs is not None:
            uv = np.stack([np.bincount(inv, weights=mesh.uvs[:, a], minlength=k) for a in range(2)], 1) / cnt[:, None]
        t = inv[mesh.triangles]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        t, fm = t[ok], mesh.face_material[ok]
        _, first = np.unique(np.sort(t, axis=1), axis=0, return_index=True)
        first.sort()
        t, fm = t[first], fm[first]
        if len(t) > target:
            break
        best = (pos, uv, t, fm)
    if best is None:
        return mesh.copy()
    pos, uv, t, fm = best
    m = Mesh(positions=pos, triangles=t, uvs=uv, face_material=fm, materials=mesh.materials)
    m, _ = m.compact()
    m.normals = m.compute_normals()
    return m
