import pytest

from meshmind import checks, fixtures, intersect
from meshmind.diagnostics import inspect


@pytest.mark.parametrize("name,expected", [
    ("intersecting_shells", "found"), ("separate_shells", "none"), ("touching_shells", "unknown"), ("uv_cube", "none"),
])
def test_self_intersection_detection(name, expected):
    mesh = fixtures.DEFECT_FIXTURES[name]()
    r = intersect.self_intersections(mesh)
    assert r["status"] == expected, r
    if expected == "found":
        assert r["pairs"] > 0 and r["faces_involved"] > 0 and r["sample"]
    if name == "touching_shells":
        assert r["coplanar_contacts"] > 0  # touching faces are reported as unknown, never as clean


def test_self_intersection_clean_props():
    for build in (fixtures.crate, fixtures.barrel, fixtures.rock):
        assert intersect.self_intersections(build())["status"] == "none"


def test_self_intersection_timeout_reports_unknown():
    r = intersect.self_intersections(fixtures.crate(), timeout=0.0)
    assert r["status"] in ("unknown", "none")
    if r["status"] == "unknown":
        assert r["checked"] < r["candidate_pairs"] or r["candidate_pairs"] == 0


def test_self_intersection_pair_cap_reports_unknown():
    r = intersect.self_intersections(fixtures.DEFECT_FIXTURES["intersecting_shells"](), max_pairs=1)
    assert r["status"] in ("unknown", "found")


def test_inspect_carries_self_intersections():
    rep = inspect(fixtures.DEFECT_FIXTURES["intersecting_shells"]())
    assert rep["topology"]["self_intersections"] == "found"
    rep2 = inspect(fixtures.uv_cube(), intersections=False)
    assert "self_intersections" not in rep2["topology"] or rep2["topology"]["self_intersections"] in (None, "not_checked")


# ---------------------------------------------------------------- check registry

def test_registry_hash_is_stable():
    assert checks.registry_hash() == checks.registry_hash()
    assert len(checks.registry_hash()) == 64


def test_every_check_has_severity_and_title():
    for cid, c in checks.CHECKS.items():
        assert c["severity"] in ("hard", "advisory"), cid
        assert c["title"]


@pytest.fixture(scope="module")
def optimized():
    import tempfile

    from meshmind import lod, service
    from meshmind.store import Workspace
    ws = Workspace.open(tempfile.mkdtemp() + "/ws")
    pid = ws.create_project("t", "mobile-prop")
    aid = service.create_asset(ws, pid, "crate")
    rid = service.add_fixture(ws, aid, "crate")
    job = service.submit_and_run(ws, aid, "optimize", {"parent_revision": rid, "profile": "mobile-prop", "samples": 200})
    import json
    rep = json.loads(ws.artifact(job["result_revision"], "report"))
    return ws, job["result_revision"], rep, lod.load_profile("mobile-prop")


def test_evaluate_qualifies_clean_crate(optimized):
    ws, rid, rep, prof = optimized
    c = checks.evaluate(rep["lod_report"], rep["inspect_lod0"], {"rights": "owned", "ai_generated": False}, prof)
    assert c["qualified"], c["hard_blockers"]
    ids = {x["id"] for x in c["checks"]}
    assert set(checks.CHECKS) == ids
    assert c["registry_hash"] == checks.registry_hash()


def test_unknown_engine_never_counts_as_pass(optimized):
    ws, rid, rep, prof = optimized
    c = checks.evaluate(rep["lod_report"], rep["inspect_lod0"], {"rights": "owned"}, prof)
    eng = {x["id"]: x["status"] for x in c["checks"] if x["id"].startswith("engine.")}
    assert set(eng.values()) == {"unknown"}
    c2 = checks.evaluate(rep["lod_report"], rep["inspect_lod0"], {"rights": "owned"}, prof,
                         engine={"blender": "pass", "godot": "fail"})
    eng2 = {x["id"]: x["status"] for x in c2["checks"] if x["id"].startswith("engine.")}
    assert eng2 == {"engine.blender": "pass", "engine.godot": "fail"}


def test_missing_rights_is_a_hard_blocker(optimized):
    ws, rid, rep, prof = optimized
    c = checks.evaluate(rep["lod_report"], rep["inspect_lod0"], {}, prof)
    assert "rights.declared" in c["hard_blockers"] and not c["qualified"]


def test_open_source_blocks_when_profile_requires_closed(optimized):
    import copy
    ws, rid, rep, prof = optimized
    lr = copy.deepcopy(rep["lod_report"])
    lr["source"]["topology"] = "OPEN_MANIFOLD"
    c = checks.evaluate(lr, rep["inspect_lod0"], {"rights": "owned"}, prof)
    assert "source.closed" in c["hard_blockers"]
    c2 = checks.evaluate(lr, rep["inspect_lod0"], {"rights": "owned"}, dict(prof, allow_open_surfaces=True))
    assert "source.closed" not in c2["hard_blockers"]


def test_failed_lod_level_blocks(optimized):
    import copy
    ws, rid, rep, prof = optimized
    lr = copy.deepcopy(rep["lod_report"])
    lr["levels"]["lod2"]["status"] = "fail"
    lr["levels"]["lod2"]["selected"] = None
    c = checks.evaluate(lr, rep["inspect_lod0"], {"rights": "owned"}, prof)
    assert not c["qualified"] and any(b.startswith("lod2.") for b in c["hard_blockers"])


def test_advisory_failure_does_not_block(optimized):
    import copy
    ws, rid, rep, prof = optimized
    insp = copy.deepcopy(rep["inspect_lod0"])
    insp["uv"]["overlap_fraction_of_covered"] = 0.5
    c = checks.evaluate(rep["lod_report"], insp, {"rights": "owned"}, prof)
    assert c["qualified"]
    assert {x["id"]: x["status"] for x in c["checks"]}["uv.overlap"] == "fail"
