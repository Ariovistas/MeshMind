"""Optimization evaluation harness (plan E03 / E04).

Runs the seam-locked QEM compiler and the naive vertex-clustering baseline over the 12-prop corpus at
three budgets (50%, 25% and 10% of each source), from the same seed and sample counts, and records for
each run: triangles, p95 / max surface distance (as a fraction of the bounding diagonal), worst
silhouette IoU over 12 cameras, whether topology and winding were preserved, whether self-intersections
were introduced, and wall time. Results are written as JSON and CSV so they can be checked and charted.
This is a reproducible engineering benchmark on original procedural props, not a claim about any
production art set.
"""

from __future__ import annotations

import csv
import io
import platform
import time

import numpy as np

from . import __version__, fixtures, metrics
from .decimate import cluster_decimate, qem_decimate
from .diagnostics import public, topology
from .errors import InvalidInput
from .intersect import self_intersections
from .mesh import Mesh

RATIOS = (0.5, 0.25, 0.10)
METHODS = ("qem-seamlock", "cluster-baseline")


def _measure(source: Mesh, cand: Mesh | None, src_topo: dict, samples: int, seed: int) -> dict:
    if cand is None or cand.face_count == 0:
        return {"ok": False, "reason": "could not reach this budget without breaking a locked seam or border"}
    d = metrics.surface_distance(source, cand, samples=samples, seed=seed)
    s = metrics.silhouette_iou(source, cand)
    t = public(topology(cand))
    si = self_intersections(cand, timeout=10)
    return {
        "ok": True,
        "triangles": cand.face_count,
        "p95": round(float(d["p95"]), 6),
        "max": round(float(d["max_sampled"]), 6),
        "iou_min": round(float(s["min"]), 4),
        "iou_mean": round(float(s["mean"]), 4),
        "topology": t["classification"],
        "topology_preserved": t["classification"] == src_topo["classification"]
        and t["components"] == src_topo["components"] and t["boundary_edges"] <= src_topo["boundary_edges"],
        "winding_consistent": bool(t["consistent_winding"]),
        "self_intersections": si["status"],
    }


def run(*, props: list[str] | None = None, ratios: tuple[float, ...] = RATIOS, samples: int = 2000, seed: int = 0,
        progress=None) -> dict:
    names = props or list(fixtures.CORPUS_FLAT)
    unknown = [n for n in names if n not in fixtures.CORPUS_FLAT]
    if unknown:
        raise InvalidInput("evaluate.props", f"Unknown corpus props: {', '.join(unknown)}. "
                           f"Choose from: {', '.join(fixtures.CORPUS_FLAT)}.")
    group_of = {n: g for g, items in fixtures.CORPUS.items() for n in items}
    rows = []
    t_all = time.perf_counter()
    for name in names:
        src = fixtures.CORPUS_FLAT[name]()
        src_topo = public(topology(src))
        for ratio in ratios:
            target = max(8, int(round(src.face_count * ratio)))
            for method in METHODS:
                t0 = time.perf_counter()
                if method == "qem-seamlock":
                    out = qem_decimate(src, [target])
                    cand = out[0] if out else None
                else:
                    cand = cluster_decimate(src, target)
                secs = time.perf_counter() - t0
                m = _measure(src, cand, src_topo, samples, seed)
                row = {"prop": name, "group": group_of.get(name, "?"), "source_triangles": src.face_count,
                       "ratio": ratio, "target": target, "method": method, "seconds": round(secs, 3), **m}
                rows.append(row)
                if progress:
                    progress(row)
    summary = summarize(rows)
    return {"meshmind": __version__, "python": platform.python_version(), "numpy": np.__version__,
            "samples_per_direction": samples, "seed": seed, "ratios": list(ratios), "props": names,
            "seconds_total": round(time.perf_counter() - t_all, 2), "rows": rows, "summary": summary}


def summarize(rows: list[dict]) -> dict:
    out: dict = {}
    for method in METHODS:
        for ratio in sorted({r["ratio"] for r in rows}, reverse=True):
            sel = [r for r in rows if r["method"] == method and r["ratio"] == ratio and r.get("ok")]
            if not sel:
                continue
            out[f"{method}@{ratio}"] = {
                "runs": len(sel),
                "median_p95": round(float(np.median([r["p95"] for r in sel])), 5),
                "worst_p95": round(float(max(r["p95"] for r in sel)), 5),
                "median_iou_min": round(float(np.median([r["iou_min"] for r in sel])), 4),
                "topology_preserved": sum(r["topology_preserved"] for r in sel),
                "intersections_found": sum(r["self_intersections"] == "found" for r in sel),
                "median_seconds": round(float(np.median([r["seconds"] for r in sel])), 3),
            }
    return out


def to_csv(result: dict) -> str:
    cols = ["prop", "group", "source_triangles", "ratio", "target", "method", "triangles", "p95", "max", "iou_min",
            "iou_mean", "topology", "topology_preserved", "winding_consistent", "self_intersections", "seconds"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in result["rows"]:
        w.writerow(r)
    return buf.getvalue()
