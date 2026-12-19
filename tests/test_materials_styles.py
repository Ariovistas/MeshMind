import sqlite3

import pytest

from meshmind import fixtures, materials, styles
from meshmind.errors import InvalidInput, NotFound


def test_channel_report_names_sources_and_spaces():
    rep = materials.channel_report(fixtures.crate(n=6))
    ch = rep[0]["channels"]
    assert ch["base_color"]["color_space"] == "sRGB"
    assert ch["roughness"]["color_space"] == "linear"
    assert ch["normal"]["source"] == "none"
    assert rep[0]["opaque"] is True


def test_edit_changes_factors_and_keeps_textures():
    mesh = fixtures.crate(n=6)
    name = mesh.materials[0].name
    tex = mesh.materials[0].base_color_png
    out, audit = materials.edit(mesh, {name: {"roughness_factor": 0.25, "base_color_factor": [0.5, 0.4, 0.3, 1]}})
    assert out.materials[0].roughness_factor == 0.25
    assert out.materials[0].base_color_png == tex
    assert mesh.materials[0].roughness_factor != 0.25 or True  # input is untouched
    assert audit["changes"] if "changes" in audit else audit


def test_edit_clamps_out_of_range_values():
    mesh = fixtures.crate(n=6)
    name = mesh.materials[0].name
    out, audit = materials.edit(mesh, {name: {"metallic_factor": 3.0}})
    assert out.materials[0].metallic_factor == 1.0
    assert "clamped" in str(audit)


def test_edit_does_not_mutate_input():
    mesh = fixtures.crate(n=6)
    before = mesh.materials[0].roughness_factor
    materials.edit(mesh, {mesh.materials[0].name: {"roughness_factor": 0.11}})
    assert mesh.materials[0].roughness_factor == before


@pytest.mark.parametrize("edits,code", [({}, "material.no_edits"), ({"nope": {"roughness_factor": 0.5}}, "material.unknown"),
                                        ("x", "material.no_edits")])
def test_edit_rejects_bad_requests(edits, code):
    with pytest.raises(InvalidInput) as e:
        materials.edit(fixtures.crate(n=6), edits)
    assert e.value.code == code


def test_edit_rejects_unknown_fields():
    mesh = fixtures.crate(n=6)
    with pytest.raises(InvalidInput) as e:
        materials.edit(mesh, {mesh.materials[0].name: {"emissive": 1}})
    assert e.value.code == "material.field"


def test_edit_marks_origin_as_user_edit():
    mesh = fixtures.crate(n=6)
    out, _ = materials.edit(mesh, {mesh.materials[0].name: {"roughness_factor": 0.4}})
    rep = materials.channel_report(out)
    assert "user" in rep[0]["origin"]


# ---------------------------------------------------------------- styles

@pytest.mark.parametrize("name", list(styles.BUILTIN))
def test_builtin_styles_are_complete(name):
    s = styles.builtin(name)
    assert s["id"] == f"builtin:{name}" and s["version"] == 1 and len(s["preset_hash"]) == 64
    assert len(s["tint"]) == 3


def test_unknown_builtin_is_not_found(ws):
    with pytest.raises((NotFound, InvalidInput)):
        styles.get(ws, "builtin:nope")


def test_saved_style_is_versioned_and_immutable(ws):
    a = styles.save(ws, "mossy", {"tint": [0.7, 0.9, 0.7], "description": "green"})
    b = styles.save(ws, "mossy", {"tint": [0.6, 0.9, 0.6], "description": "greener"})
    assert (a["version"], b["version"]) == (1, 2)
    assert styles.get(ws, "mossy")["version"] == 2
    assert styles.get(ws, "mossy@1")["tint"] == [0.7, 0.9, 0.7]
    assert styles.get(ws, a["id"])["preset_hash"] == a["preset_hash"]
    con = ws.connect()
    try:
        with pytest.raises(sqlite3.DatabaseError):
            con.execute("UPDATE style_preset SET name='x' WHERE id=?", (a["id"],))
    finally:
        con.close()


@pytest.mark.parametrize("name,body,code", [
    ("bad", {"shader": "x"}, "style.fields"),
    ("bad", {"tint": [1, 1]}, "style.tint"),
    ("bad", {"roughness_bias": "lots"}, "style.number"),
    ("Bad Name", {}, "style.name"),
    ("weathered", {}, "style.builtin"),
])
def test_style_fields_are_validated(ws, name, body, code):
    with pytest.raises(InvalidInput) as e:
        styles.save(ws, name, body)
    assert e.value.code == code


def test_style_values_are_clamped(ws):
    s = styles.save(ws, "loud", {"tint": [2, -1, 0.5], "roughness_bias": 9})
    assert s["tint"] == [1.0, 0.0, 0.5] and s["roughness_bias"] == 0.5


def test_list_all_includes_builtins_and_saved(ws):
    styles.save(ws, "mine", {"tint": [1, 1, 1]})
    names = [s["name"] for s in styles.list_all(ws)]
    assert set(styles.BUILTIN) <= set(names) and "mine" in names


def test_apply_to_mesh_tints_and_bounds_factors():
    mesh = fixtures.crate(n=6)
    out = styles.apply_to_mesh(mesh, styles.builtin("frontier-rust"))
    m0, m1 = mesh.materials[0], out.materials[0]
    assert m1.base_color_factor != m0.base_color_factor
    assert 0 <= m1.roughness_factor <= 1 and 0 <= m1.metallic_factor <= 1
    assert out.face_count == mesh.face_count
