"""Budget profiles and the quality-first LOD candidate compiler (plan S03 / S04).

A candidate is only *feasible* if it meets the triangle budget AND the geometric thresholds AND does
not introduce forbidden topology or UV overlap. Hitting a triangle count is never enough on its own.
"""

from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image

from . import metrics
from .canonical import canonical_hash
from .decimate import cluster_decimate, qem_decimate
from .diagnostics import public, topology, uv_report
from .errors import InvalidInput
from .intersect import self_intersections
from .mesh import Mesh

PROFILES: dict[str, dict] = {
    "lowpoly-prop": {
        "description": "Plan S03 proposed low-poly prop profile.",
        "lod_budgets": {"lod0": 20000, "lod1": 10000, "lod2": 5000},
        "max_p95": {"lod0": 0.01, "lod1": 0.01, "lod2": 0.025},
        "min_iou": {"lod0": 0.90, "lod1": 0.90, "lod2": 0.82},
        "max_texture": 2048,
        "allow_open_surfaces": False,
        "candidate_ratios": [1.0, 0.9, 0.8],
    },
    "mobile-prop": {
        "description": "Beta demo profile with tight budgets so the crate actually gets reduced.",
        "lod_budgets": {"lod0": 8000, "lod1": 1500, "lod2": 750},
        "max_p95": {"lod0": 0.01, "lod1": 0.01, "lod2": 0.025},
        "min_iou": {"lod0": 0.90, "lod1": 0.90, "lod2": 0.82},
        "max_texture": 2048,
        "allow_open_surfaces": False,
        "candidate_ratios": [1.0, 0.9, 0.8],
    },
}


def load_profile(name_or_path: str) -> dict:
    if name_or_path in PROFILES:
        prof = dict(PROFILES[name_or_path])
        prof["id"] = name_or_path
        return prof
    try:
        with open(name_or_path, encoding="utf-8") as fh:
            prof = json.load(fh)
    except (OSError, json.JSONDecodeError):
        raise InvalidInput("profile.unknown", f"Unknown profile '{name_or_path}' (not built in, not a JSON file).") from None
    for key in ("lod_budgets", "max_p95", "min_iou"):
        if not isinstance(prof.get(key), dict) or set(prof[key]) != {"lod0", "lod1", "lod2"}:
            raise InvalidInput("profile.invalid", f"Profile field '{key}' must give lod0, lod1 and lod2.")
    prof.setdefault("max_texture", 2048)
    prof.setdefault("allow_open_surfaces", False)
    prof.setdefault("candidate_ratios", [1.0, 0.9, 0.8])
    prof.setdefault("id", "custom")
    return prof


def profile_hash(profile: dict) -> str:
    return canonical_hash({k: v for k, v in profile.items() if k != "description"})


def _texture_check(mesh: Mesh, limit: int) -> list[str]:
    problems = []
    for m in mesh.materials:
        for png in (m.base_color_png, m.metallic_roughness_png):
            if png is None:
                continue
            with Image.open(io.BytesIO(png)) as im:
                if max(im.size) > limit:
                    problems.append(f"Texture {im.size[0]}x{im.size[1]} on '{m.name}' exceeds {limit}.")
    return problems


def _evaluate(source: Mesh, cand: Mesh | None, level: str, budget: int, profile: dict, src_topo: dict,
              src_overlap: float, samples: int, seed: int, src_si: str = "none") -> dict:
    if cand is None:
        return {"feasible": False, "reasons": ["Could not reach this triangle count without breaking a constraint."]}
    reasons = []
    if cand.face_count > budget:
        reasons.append(f"{cand.face_count} triangles is over the {budget} budget.")
    if not np.all(np.isfinite(cand.positions)):
        reasons.append("Non-finite positions.")
    dist = metrics.surface_distance(source, cand, samples=samples, seed=seed)
    sil = metrics.silhouette_iou(source, cand)
    if dist["p95"] > profile["max_p95"][level]:
        reasons.append(f"p95 surface distance {dist['p95']:.4f} D is over {profile['max_p95'][level]}.")
    if sil["min"] < profile["min_iou"][level]:
        reasons.append(f"Worst silhouette IoU {sil['min']:.3f} is under {profile['min_iou'][level]}.")
    topo = public(topology(cand))
    if topo["nonmanifold_edges"] > src_topo["nonmanifold_edges"] or topo["nonmanifold_vertices"] > src_topo["nonmanifold_vertices"]:
        reasons.append("Introduced non-manifold geometry.")
    if topo["boundary_edges"] > src_topo["boundary_edges"]:
        reasons.append("Opened new holes (more boundary edges than the source).")
    if src_topo["consistent_winding"] and not topo["consistent_winding"]:
        reasons.append("Broke consistent winding.")
    if topo["components"] < src_topo["components"]:
        reasons.append("Lost a connected part.")
    si = self_intersections(cand)
    if src_si == "none" and si["status"] == "found":
        reasons.append(f"Introduced {si['pairs']} self-intersecting face pairs.")
    uv = uv_report(cand)
    if uv.get("has_uv") and uv["overlap_fraction_of_covered"] > max(src_overlap, 0.0) + 0.01:
        reasons.append(f"UV overlap rose to {uv['overlap_fraction_of_covered']:.1%}.")
    return {
        "feasible": not reasons,
        "reasons": reasons,
        "triangles": cand.face_count,
        "distance": dist,
        "silhouette": {"min": sil["min"], "mean": sil["mean"], "cameras": sil["cameras"]},
        "topology": {k: topo[k] for k in ("classification", "consistent_winding", "boundary_edges",
                                          "nonmanifold_edges", "components", "seam_edges")},
        "uv_overlap": uv.get("overlap_fraction_of_covered"),
        "self_intersections": si["status"],
    }


def build_lods(source: Mesh, profile: dict, *, samples: int = 2000, seed: int = 0, baseline: bool = True) -> dict:
    """Compile LOD0/1/2 candidates and select the best feasible one per level."""
    src_topo = public(topology(source))
    if src_topo["classification"] == "NON_MANIFOLD":
        raise InvalidInput("lod.nonmanifold_source", "Repair or review the source first: it is non-manifold.")
    if src_topo["classification"] == "OPEN_MANIFOLD" and not profile.get("allow_open_surfaces"):
        raise InvalidInput("lod.open_source", "The source is an open surface and this profile requires closed props.")
    src_uv = uv_report(source)
    src_overlap = src_uv.get("overlap_fraction_of_covered") or 0.0
    texture_problems = _texture_check(source, profile["max_texture"])
    src_si = self_intersections(source)["status"]

    levels: dict[str, dict] = {}
    selected_meshes: dict[str, Mesh] = {}
    for level in ("lod0", "lod1", "lod2"):
        budget = int(profile["lod_budgets"][level])
        entry: dict = {"budget": budget, "candidates": []}
        if level == "lod0" and source.face_count <= budget:
            ev = _evaluate(source, source, level, budget, profile, src_topo, src_overlap, samples, seed, src_si)
            ev["target"] = source.face_count
            ev["method"] = "source (already within budget)"
            entry["candidates"].append(ev)
            cands = [(ev, source)]
        else:
            targets = [max(4, int(round(budget * r))) for r in profile["candidate_ratios"]]
            meshes = qem_decimate(source, targets)
            cands = []
            for tgt, cm in zip(sorted(set(targets), reverse=True), meshes, strict=False):
                ev = _evaluate(source, cm, level, budget, profile, src_topo, src_overlap, samples, seed, src_si)
                ev["target"] = tgt
                ev["method"] = "qem half-edge collapse, seams locked"
                entry["candidates"].append(ev)
                cands.append((ev, cm))
        feasible = [(ev, cm) for ev, cm in cands if ev["feasible"]]
        if feasible:
            ev, cm = min(feasible, key=lambda x: (x[0]["distance"]["p95"], x[0]["triangles"]))
            ev["selected"] = True
            entry["status"] = "pass"
            entry["selected"] = {"triangles": ev["triangles"], "p95": ev["distance"]["p95"],
                                 "silhouette_min": ev["silhouette"]["min"],
                                 "self_intersections": ev["self_intersections"]}
            selected_meshes[level] = cm
        else:
            entry["status"] = "fail"
            entry["selected"] = None
        levels[level] = entry

    report: dict = {
        "profile_id": profile.get("id"),
        "profile_hash": profile_hash(profile),
        "source": {"triangles": source.face_count, "topology": src_topo["classification"]},
        "levels": levels,
        "texture_problems": texture_problems,
        "self_intersections": {"source": src_si,
                               "note": "Exact triangle-triangle tests after a sweep-and-prune broad phase; "
                                       "a candidate that adds intersections to a clean source is rejected."},
        "metric_note": "Sampled estimates: bidirectional distance on "
        f"{samples} seeded samples per direction (plan qualification uses 50k), 12-camera silhouette IoU.",
    }
    if baseline:
        target = int(profile["lod_budgets"]["lod1"])
        b = cluster_decimate(source, target)
        bev = _evaluate(source, b, "lod1", target, profile, src_topo, src_overlap, samples, seed, src_si)
        bev["method"] = "naive vertex clustering (unvalidated baseline, not exported)"
        report["baseline"] = bev
    report["qualified"] = all(l["status"] == "pass" for l in levels.values()) and not texture_problems
    return {"report": report, "meshes": selected_meshes}
