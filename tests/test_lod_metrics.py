import json

import numpy as np
import pytest

from meshmind import fixtures
from meshmind.decimate import cluster_decimate, qem_decimate
from meshmind.diagnostics import public, topology, uv_report
from meshmind.errors import InvalidInput
from meshmind.lod import build_lods, load_profile
from meshmind.metrics import point_mesh_distance, silhouette_iou, surface_distance


def test_point_distance_is_exact_on_a_cube():
    cube = fixtures.cube()
    pts = np.array([[0.5, 0.5, 2.0], [2.0, 2.0, 2.0], [0.5, 0.5, 0.5], [-1.0, 0.5, 0.5]])
    d = point_mesh_distance(pts, cube)
    assert np.allclose(d, [1.0, np.sqrt(3.0), 0.5, 1.0])


def test_identical_meshes_score_perfectly(small_crate):
    d = surface_distance(small_crate, small_crate, samples=400)
    assert d["p95"] < 1e-9
    assert silhouette_iou(small_crate, small_crate, res=64)["min"] == pytest.approx(1.0)


def test_qem_hits_targets_and_keeps_seams(small_crate):
    target = small_crate.face_count // 3
    (out,) = qem_decimate(small_crate, [target])
    assert out is not None and out.face_count <= target
    t = public(topology(out))
    assert t["classification"] == "CLOSED_MANIFOLD"
    assert uv_report(out)["overlap_fraction_of_covered"] < 0.01


def test_naive_clustering_damages_uvs(small_crate):
    out = cluster_decimate(small_crate, small_crate.face_count // 3)
    assert uv_report(out)["overlap_fraction_of_covered"] > 0.05


def _profile(tmp_path, budgets, p95=0.025, iou=0.82):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"lod_budgets": budgets, "max_p95": {k: p95 for k in budgets},
                                "min_iou": {k: iou for k in budgets}}))
    return load_profile(str(path))


def test_build_lods_meets_profile(tmp_path, small_crate):
    n = small_crate.face_count
    prof = _profile(tmp_path, {"lod0": n, "lod1": n // 2, "lod2": n // 3})
    out = build_lods(small_crate, prof, samples=300)
    rep = out["report"]
    assert rep["qualified"]
    assert [rep["levels"][k]["selected"]["triangles"] <= rep["levels"][k]["budget"] for k in ("lod0", "lod1", "lod2")] == [True] * 3
    assert out["meshes"]["lod2"].face_count < out["meshes"]["lod1"].face_count <= out["meshes"]["lod0"].face_count


def test_impossible_budget_fails_honestly(tmp_path, small_crate):
    prof = _profile(tmp_path, {"lod0": 10_000, "lod1": 8, "lod2": 4})
    rep = build_lods(small_crate, prof, samples=200, baseline=False)["report"]
    assert not rep["qualified"]
    assert rep["levels"]["lod2"]["status"] != "pass"


def test_bad_profile_is_rejected(tmp_path):
    with pytest.raises(InvalidInput):
        load_profile("no-such-profile")
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"lod_budgets": {"lod0": 1}}))
    with pytest.raises(InvalidInput):
        load_profile(str(p))


def test_non_manifold_source_is_refused():
    with pytest.raises(InvalidInput):
        build_lods(fixtures.fin(), load_profile("mobile-prop"), samples=100)
