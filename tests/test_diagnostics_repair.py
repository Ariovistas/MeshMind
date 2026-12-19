import pytest

from meshmind import fixtures
from meshmind.diagnostics import inspect, public, topology
from meshmind.repair import repair


def test_crate_is_closed_and_seams_are_not_holes(small_crate):
    t = public(topology(small_crate))
    assert t["classification"] == "CLOSED_MANIFOLD"
    assert t["consistent_winding"]
    assert t["boundary_edges"] == 0
    assert t["seam_edges"] > 0


def test_crate_uv_atlas_has_no_overlap(small_crate):
    rep = inspect(small_crate)
    assert rep["uv"]["overlap_fraction_of_covered"] == 0
    assert rep["uv"]["atlas_coverage"] > 0.5


@pytest.mark.parametrize("name,cls,key,value", [
    ("open_sheet", "OPEN_MANIFOLD", "boundary_edges", 16),
    ("double_face", "NON_MANIFOLD", "duplicate_faces", 1),
    ("zero_area", "CLOSED_MANIFOLD", "degenerate_faces", 2),
    ("flipped", "CLOSED_MANIFOLD", "orientation_conflicts", 4),
    ("fin", "NON_MANIFOLD", "nonmanifold_edges", 1),
    ("bowtie", "NON_MANIFOLD", "nonmanifold_vertices", 1),
])
def test_defect_fixtures_are_detected(name, cls, key, value):
    t = public(topology(fixtures.DEFECT_FIXTURES[name]()))
    assert t["classification"] == cls
    assert t[key] == value


@pytest.mark.parametrize("name", ["double_face", "zero_area", "flipped"])
def test_repair_fixes_safe_defects(name):
    fixed, audit = repair(fixtures.DEFECT_FIXTURES[name]())
    assert audit["accepted"]
    t = public(topology(fixed))
    assert t["classification"] == "CLOSED_MANIFOLD" and t["consistent_winding"] and t["outward"]
    assert abs(t["signed_volume"] - 1.0) < 1e-9


@pytest.mark.parametrize("name", ["fin", "open_sheet", "bowtie"])
def test_repair_never_deletes_parts_or_fills_holes(name):
    mesh = fixtures.DEFECT_FIXTURES[name]()
    fixed, audit = repair(mesh)
    assert audit["holes_filled"] == 0 and audit["parts_deleted"] == 0
    assert fixed.face_count == mesh.face_count
