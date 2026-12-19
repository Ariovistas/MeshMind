"""Quality check registry (plan C16).

Every check has a stable id, a severity (hard or advisory) and a status of pass, fail or unknown.
Unknown is never silently counted as pass: a hard check that is unknown blocks qualification the same way
a failure does. A reviewer may still approve an unqualified revision with an explicit override; the
bundle then says ``qualification: override`` and lists what was not met.
"""

from __future__ import annotations

from .canonical import canonical_hash

REGISTRY_VERSION = "checks-v1"

CHECKS: dict[str, dict] = {
    "rights.declared": {"severity": "hard", "title": "Rights declared for the source"},
    "source.closed": {"severity": "hard", "title": "Source is a closed manifold (or the profile allows open)"},
    "source.winding": {"severity": "hard", "title": "Consistent winding on the source"},
    "source.self_intersections": {"severity": "hard", "title": "No self-intersections on the source"},
    "textures.size": {"severity": "hard", "title": "Textures within the profile's size limit"},
    "materials.opaque": {"severity": "hard", "title": "Opaque materials only (transparency out of scope)"},
    "lod0.budget": {"severity": "hard", "title": "LOD0 within triangle budget"},
    "lod1.budget": {"severity": "hard", "title": "LOD1 within triangle budget"},
    "lod2.budget": {"severity": "hard", "title": "LOD2 within triangle budget"},
    "lod0.fidelity": {"severity": "hard", "title": "LOD0 surface distance and silhouette within limits"},
    "lod1.fidelity": {"severity": "hard", "title": "LOD1 surface distance and silhouette within limits"},
    "lod2.fidelity": {"severity": "hard", "title": "LOD2 surface distance and silhouette within limits"},
    "lods.self_intersections": {"severity": "hard", "title": "No LOD adds self-intersections"},
    "uv.present": {"severity": "advisory", "title": "Texture coordinates present"},
    "uv.overlap": {"severity": "advisory", "title": "UV overlap under 1% of covered texels"},
    "uv.inside_unit": {"severity": "advisory", "title": "UVs inside the 0-1 square"},
    "ai.disclosed": {"severity": "advisory", "title": "AI-generated flag recorded"},
    "engine.blender": {"severity": "advisory", "title": "Imported cleanly in Blender"},
    "engine.godot": {"severity": "advisory", "title": "Imported cleanly in Godot"},
}


def registry_hash() -> str:
    return canonical_hash({"version": REGISTRY_VERSION, "checks": CHECKS})


def _c(cid: str, status: str, detail: str = "") -> dict:
    spec = CHECKS[cid]
    return {"id": cid, "title": spec["title"], "severity": spec["severity"], "status": status, "detail": detail}


def evaluate(lod_report: dict, inspect_lod0: dict, meta: dict, profile: dict, engine: dict | None = None) -> dict:
    out = []
    rights = meta.get("rights")
    out.append(_c("rights.declared", "pass" if rights else "fail", rights or "no rights declaration"))
    src = lod_report.get("source", {})
    cls = src.get("topology", "UNKNOWN")
    if cls == "CLOSED_MANIFOLD" or (cls == "OPEN_MANIFOLD" and profile.get("allow_open_surfaces")):
        out.append(_c("source.closed", "pass", cls))
    else:
        out.append(_c("source.closed", "unknown" if cls == "UNKNOWN" else "fail", cls))
    topo = inspect_lod0.get("topology", {})
    out.append(_c("source.winding", "pass" if topo.get("consistent_winding") else "fail",
                  f"{topo.get('orientation_conflicts', '?')} conflicting edges on LOD0"))
    si = (lod_report.get("self_intersections") or {}).get("source", "unknown")
    out.append(_c("source.self_intersections", {"none": "pass", "found": "fail"}.get(si, "unknown"), si))
    tex = lod_report.get("texture_problems") or []
    out.append(_c("textures.size", "fail" if tex else "pass", "; ".join(tex) or f"max {profile.get('max_texture')} px"))
    mats = inspect_lod0.get("materials", [])
    opaque = all(float(m.get("base_color_factor", [1, 1, 1, 1])[3]) >= 1.0 for m in mats)
    out.append(_c("materials.opaque", "pass" if opaque else "fail", f"{len(mats)} materials"))
    lod_si = []
    for level in ("lod0", "lod1", "lod2"):
        lv = lod_report["levels"].get(level, {})
        sel = lv.get("selected")
        budget = lv.get("budget")
        if sel is None:
            out.append(_c(f"{level}.budget", "fail", "no feasible candidate"))
            out.append(_c(f"{level}.fidelity", "fail", "no feasible candidate"))
            continue
        out.append(_c(f"{level}.budget", "pass" if sel["triangles"] <= budget else "fail", f"{sel['triangles']} / {budget}"))
        ok = sel["p95"] <= profile["max_p95"][level] and sel["silhouette_min"] >= profile["min_iou"][level]
        out.append(_c(f"{level}.fidelity", "pass" if ok else "fail",
                      f"p95 {sel['p95']:.4f} D (max {profile['max_p95'][level]}), "
                      f"IoU {sel['silhouette_min']:.3f} (min {profile['min_iou'][level]})"))
        lod_si.append(sel.get("self_intersections", "unknown"))
    if si == "none":
        status = "fail" if "found" in lod_si else ("unknown" if "unknown" in lod_si or not lod_si else "pass")
    else:
        status = "unknown"
    out.append(_c("lods.self_intersections", status, ", ".join(lod_si) or "not measured"))
    uv = inspect_lod0.get("uv", {})
    if not uv.get("has_uv"):
        out.append(_c("uv.present", "fail", "no UVs"))
        out.append(_c("uv.overlap", "unknown", "no UVs"))
        out.append(_c("uv.inside_unit", "unknown", "no UVs"))
    else:
        out.append(_c("uv.present", "pass"))
        ov = uv.get("overlap_fraction_of_covered", 0.0)
        out.append(_c("uv.overlap", "pass" if ov <= 0.01 else "fail", f"{ov:.2%} of covered texels"))
        outside = uv.get("corners_outside_0_1", 0)
        out.append(_c("uv.inside_unit", "pass" if outside == 0 else "fail", f"{outside} corners outside"))
    out.append(_c("ai.disclosed", "pass" if "ai_generated" in meta else "unknown",
                  f"ai_generated={meta.get('ai_generated')}"))
    engine = engine or {}
    for eng in ("blender", "godot"):
        r = engine.get(eng)
        out.append(_c(f"engine.{eng}", r if r in ("pass", "fail") else "unknown", "not run" if r is None else str(r)))
    hard_blockers = [c["id"] for c in out if c["severity"] == "hard" and c["status"] != "pass"]
    return {
        "registry_version": REGISTRY_VERSION,
        "registry_hash": registry_hash(),
        "checks": out,
        "summary": {s: sum(1 for c in out if c["status"] == s) for s in ("pass", "fail", "unknown")},
        "hard_blockers": hard_blockers,
        "qualified": not hard_blockers,
    }
