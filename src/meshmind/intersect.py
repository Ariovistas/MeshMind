"""Bounded self-intersection detection (plan S04 "Conservative repair and topology", C08).

Candidate pairs come from a sweep-and-prune over triangle bounding boxes; pairs that share a (welded)
vertex are adjacent simplices and are skipped. Each remaining pair is tested exactly:

* non-coplanar pairs: an edge of one triangle crossing the strict interior of the other (Moller-Trumbore
  with scale-relative tolerances), tested in both directions;
* coplanar pairs: overlap of the strict interiors in the dominant projection plane. Two surfaces lying in
  the same plane are contact, not penetration, and tolerance cannot tell them apart, so they are reported
  as `coplanar_contacts` and make the status UNKNOWN (plan: "near-contact ... flagged UNKNOWN").

Touching contacts within tolerance are *not* intersections. If the candidate budget or the time limit is
exceeded the result is UNKNOWN rather than a guess. This is bounded detection, not a proof of solidity.
"""

from __future__ import annotations

import time

import numpy as np

from .diagnostics import weld_map
from .mesh import Mesh

MAX_PAIRS = 2_000_000
DEFAULT_TIMEOUT = 20.0


def _candidate_pairs(lo: np.ndarray, hi: np.ndarray, deadline: float, max_pairs: int) -> tuple[np.ndarray, bool]:
    order = np.argsort(lo[:, 0], kind="stable")
    slo, shi = lo[order], hi[order]
    starts = slo[:, 0]
    out_i, out_j, total, complete = [], [], 0, True
    for a in range(len(order)):
        end = np.searchsorted(starts, shi[a, 0], side="left")
        if end <= a + 1:
            continue
        b = np.arange(a + 1, end)
        ok = (slo[b, 1] < shi[a, 1]) & (shi[b, 1] > slo[a, 1]) & (slo[b, 2] < shi[a, 2]) & (shi[b, 2] > slo[a, 2])
        ok &= slo[b, 0] < shi[a, 0]
        b = b[ok]
        if len(b):
            out_i.append(np.full(len(b), order[a]))
            out_j.append(order[b])
            total += len(b)
        if total > max_pairs or (a % 512 == 0 and time.monotonic() > deadline):
            complete = False
            break
    if not out_i:
        return np.zeros((0, 2), dtype=np.int64), complete
    return np.stack([np.concatenate(out_i), np.concatenate(out_j)], axis=1), complete


def _seg_hits_tri(p: np.ndarray, q: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray,
                  eps: float) -> np.ndarray:
    """Vectorised: does segment p->q cross the strict interior of triangle (v0, v1, v2)?"""
    d = q - p
    e1, e2 = v1 - v0, v2 - v0
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    scale = np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) + 1e-300
    ok = np.abs(det) > 1e-9 * scale
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p - v0
    u = inv * np.einsum("ij,ij->i", s, h)
    qv = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, qv)
    t = inv * np.einsum("ij,ij->i", e2, qv)
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def _coplanar_overlap(A: np.ndarray, B: np.ndarray, eps: float) -> np.ndarray:
    """Strict-interior overlap of coplanar triangle pairs, tested in the dominant 2D projection."""
    n = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    axis = np.argmax(np.abs(n), axis=1)
    keep = np.array([[1, 2], [0, 2], [0, 1]])[axis]  # drop the dominant axis
    rows = np.arange(len(A))[:, None]
    a2 = np.stack([A[rows, k, keep] for k in range(3)], axis=1)  # (P,3,2)
    b2 = np.stack([B[rows, k, keep] for k in range(3)], axis=1)

    def inside(pts, tri):
        def cross(o, a, b):
            return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])
        area = cross(tri[:, 0], tri[:, 1], tri[:, 2])[:, None]
        sgn = np.sign(area)
        c0 = cross(tri[:, None, 0], tri[:, None, 1], pts) * sgn
        c1 = cross(tri[:, None, 1], tri[:, None, 2], pts) * sgn
        c2 = cross(tri[:, None, 2], tri[:, None, 0], pts) * sgn
        tol = eps * np.abs(area)
        return ((c0 > tol) & (c1 > tol) & (c2 > tol)).any(axis=1)

    hit = inside(a2, b2) | inside(b2, a2)
    centroid_a = a2.mean(axis=1, keepdims=True)
    centroid_b = b2.mean(axis=1, keepdims=True)
    hit |= inside(centroid_a, b2) | inside(centroid_b, a2)

    def seg_cross(p1, p2, p3, p4):
        def orient(a, b, c):
            return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
        d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
        return (d1 * d2 < 0) & (d3 * d4 < 0)

    for i in range(3):
        for j in range(3):
            hit |= seg_cross(a2[:, i], a2[:, (i + 1) % 3], b2[:, j], b2[:, (j + 1) % 3])
    return hit


def self_intersections(mesh: Mesh, *, timeout: float = DEFAULT_TIMEOUT, max_pairs: int = MAX_PAIRS,
                       sample_limit: int = 20) -> dict:
    t0 = time.monotonic()
    deadline = t0 + timeout
    tris = mesh.triangles
    if len(tris) < 2:
        return {"status": "none", "pairs": 0, "candidate_pairs": 0, "checked": True, "sample": []}
    wt = weld_map(mesh)[tris]
    P = mesh.positions[tris]  # (F,3,3)
    diag = mesh.diagonal()
    pad = 1e-9 * diag
    lo, hi = P.min(axis=1) - pad, P.max(axis=1) + pad
    areas = mesh.face_areas()
    live = areas > 1e-12 * diag * diag
    pairs, complete = _candidate_pairs(lo, hi, deadline, max_pairs)
    if len(pairs):
        pairs = pairs[live[pairs[:, 0]] & live[pairs[:, 1]]]
        # adjacent simplices (sharing any welded vertex) are excluded by rule
        wa, wb = wt[pairs[:, 0]], wt[pairs[:, 1]]
        shared = (wa[:, :, None] == wb[:, None, :]).any(axis=(1, 2))
        pairs = pairs[~shared]
    n_cand = int(len(pairs))
    hits = np.zeros(n_cand, dtype=bool)
    contacts = np.zeros(n_cand, dtype=bool)
    eps = 1e-7
    chunk = 200_000
    for s in range(0, n_cand, chunk):
        if time.monotonic() > deadline:
            complete = False
            break
        pr = pairs[s:s + chunk]
        A, B = P[pr[:, 0]], P[pr[:, 1]]
        h = np.zeros(len(pr), dtype=bool)
        for k in range(3):
            h |= _seg_hits_tri(A[:, k], A[:, (k + 1) % 3], B[:, 0], B[:, 1], B[:, 2], eps)
            h |= _seg_hits_tri(B[:, k], B[:, (k + 1) % 3], A[:, 0], A[:, 1], A[:, 2], eps)
        na = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
        nb = np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0])
        la, lb = np.linalg.norm(na, axis=1), np.linalg.norm(nb, axis=1)
        parallel = np.linalg.norm(np.cross(na, nb), axis=1) <= 1e-9 * la * lb
        plane_d = np.abs(np.einsum("ij,ij->i", B[:, 0] - A[:, 0], na)) / np.maximum(la, 1e-300)
        cop = parallel & (plane_d <= 1e-7 * diag) & ~h
        if np.any(cop):
            idx = np.where(cop)[0]
            contacts[s + idx] = _coplanar_overlap(A[idx], B[idx], 1e-7)
        hits[s:s + len(pr)] = h
    found = pairs[hits]
    n_contact = int(contacts.sum())
    if len(found):
        status = "found"
    elif not complete or n_contact:
        status = "unknown"  # budget exhausted, or coplanar contact that tolerance cannot classify
    else:
        status = "none"
    faces = np.unique(found) if len(found) else np.zeros(0, dtype=np.int64)
    return {
        "status": status,
        "pairs": int(len(found)),
        "faces_involved": int(len(faces)),
        "coplanar_contacts": n_contact,
        "candidate_pairs": n_cand,
        "checked": bool(complete),
        "sample": found[:sample_limit].tolist(),
        "seconds": round(time.monotonic() - t0, 3),
        "method": "sweep-and-prune AABB candidates; exact edge/triangle and coplanar overlap tests; adjacent simplices excluded",
    }
