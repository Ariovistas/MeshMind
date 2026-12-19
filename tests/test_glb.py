import json
import struct

import numpy as np
import pytest

from meshmind import fixtures
from meshmind.diagnostics import public, topology
from meshmind.errors import InvalidInput
from meshmind.glb import read_glb, validate_glb, write_glb


def _rebuild(data: bytes, mutate) -> bytes:
    """Edit the JSON chunk of a GLB and re-pack it."""
    jlen = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + jlen])
    rest = data[20 + jlen:]
    mutate(doc)
    j = json.dumps(doc).encode()
    j += b" " * (-len(j) % 4)
    out = struct.pack("<I", len(j)) + b"JSON" + j + rest
    return struct.pack("<III", 0x46546C67, 2, 12 + len(out)) + out


def test_round_trip_keeps_geometry_uvs_and_textures(small_crate):
    data = write_glb(small_crate)
    back = read_glb(data)
    assert back.face_count == small_crate.face_count
    assert np.allclose(back.positions, small_crate.positions, atol=1e-6)
    assert np.allclose(back.uvs, small_crate.uvs, atol=1e-6)
    assert back.materials[0].base_color_png and back.materials[0].metallic_roughness_png
    v = validate_glb(data)
    assert v["valid"], v["issues"]
    assert v["info"]["textured"] and v["info"]["has_uv"]


def test_negative_scale_node_flips_winding_back():
    data = write_glb(fixtures.cube(), node_transform={"scale": [-1, 1, 1]})
    t = public(topology(read_glb(data)))
    assert t["classification"] == "CLOSED_MANIFOLD"
    assert t["outward"] is True


@pytest.mark.parametrize("blob,code", [
    (b"", "glb.truncated"),
    (b"glTF" + b"\x00" * 8, "glb.truncated"),
    (b"NOPE" + b"\x00" * 30, "glb.magic"),
])
def test_rejects_garbage(blob, code):
    with pytest.raises(InvalidInput) as e:
        read_glb(blob)
    assert e.value.code.startswith("glb.")


def test_rejects_extensions_external_uris_and_out_of_range_indices():
    base = write_glb(fixtures.cube())

    def ext(doc):
        doc["extensionsUsed"] = ["KHR_draco_mesh_compression"]

    def uri(doc):
        doc["buffers"][0]["uri"] = "http://example.invalid/x.bin"

    def big(doc):
        doc["accessors"][0]["count"] = 10**7

    for mutate in (ext, uri, big):
        with pytest.raises(InvalidInput):
            read_glb(_rebuild(base, mutate))


def test_rejects_node_cycle():
    def cycle(doc):
        doc["nodes"].append({"children": [0]})
        doc["nodes"][0]["children"] = [len(doc["nodes"]) - 1]

    with pytest.raises(InvalidInput):
        read_glb(_rebuild(write_glb(fixtures.cube()), cycle))


def test_validate_reports_wrong_minmax():
    def wrong(doc):
        doc["accessors"][0]["max"] = [9, 9, 9]

    v = validate_glb(_rebuild(write_glb(fixtures.cube()), wrong))
    assert not v["valid"]
