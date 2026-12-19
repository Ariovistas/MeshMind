"""GLB 2.0 writer and a bounded, defensive GLB reader.

The reader treats every file as hostile: sizes are checked before allocation, every accessor and
buffer view is bounds-checked, external URIs and unsupported extensions are rejected explicitly, and
non-finite data or out-of-range indices fail with a typed error rather than being silently dropped.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass

import numpy as np

from .errors import InvalidInput
from .mesh import Material, Mesh

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

# Beta operating envelope (plan S00 / SCOPE proposes 512 MiB raw, 1M triangles, 4096 px textures).
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_TRIANGLES = 1_000_000
MAX_VERTICES = 3_000_000
MAX_TEXTURE_DIM = 4096
MAX_NODES = 4096
MAX_NODE_DEPTH = 64

COMPONENT = {
    5120: ("b", 1),
    5121: ("B", 1),
    5122: ("h", 2),
    5123: ("H", 2),
    5125: ("I", 4),
    5126: ("f", 4),
}
NUM_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
SUPPORTED_EXTENSIONS: set[str] = set()  # core glTF only in this beta


def _fail(code: str, msg: str, **detail) -> InvalidInput:
    return InvalidInput(f"glb.{code}", msg, detail=detail or None)


# --------------------------------------------------------------------------------------------- writer


def _pad4(b: bytes, fill: bytes = b"\x00") -> bytes:
    return b + fill * ((4 - len(b) % 4) % 4)


def write_glb(
    mesh: Mesh,
    *,
    generator: str = "MeshMind",
    extras: dict | None = None,
    node_transform: dict | None = None,
) -> bytes:
    """Write a core glTF 2.0 binary: one node, one mesh, one primitive per material."""
    if mesh.face_count == 0:
        raise _fail("no_geometry", "Cannot export a mesh with no triangles.")
    normals = mesh.normals if mesh.normals is not None else mesh.compute_normals()
    bin_parts: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []

    def add_view(data: bytes, target: int | None = None) -> int:
        offset = sum(len(p) for p in bin_parts)
        bin_parts.append(_pad4(data))
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        views.append(view)
        return len(views) - 1

    def add_accessor(arr: np.ndarray, ctype: int, atype: str, target: int, minmax: bool = False) -> int:
        data = np.ascontiguousarray(arr).tobytes()
        v = add_view(data, target)
        acc = {"bufferView": v, "componentType": ctype, "count": int(len(arr)), "type": atype}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    images: list[dict] = []
    textures: list[dict] = []

    def add_image(png: bytes) -> int:
        v = add_view(png)
        images.append({"bufferView": v, "mimeType": "image/png"})
        textures.append({"source": len(images) - 1, "sampler": 0})
        return len(textures) - 1

    materials_json = []
    for mat in mesh.materials:
        pbr: dict = {
            "baseColorFactor": [float(c) for c in mat.base_color_factor],
            "metallicFactor": float(mat.metallic_factor),
            "roughnessFactor": float(mat.roughness_factor),
        }
        if mat.base_color_png is not None:
            pbr["baseColorTexture"] = {"index": add_image(mat.base_color_png)}
        if mat.metallic_roughness_png is not None:
            pbr["metallicRoughnessTexture"] = {"index": add_image(mat.metallic_roughness_png)}
        materials_json.append({"name": mat.name, "pbrMetallicRoughness": pbr, "extras": {"origin": mat.origin}})

    primitives = []
    for mi in range(len(mesh.materials)):
        faces = mesh.triangles[mesh.face_material == mi]
        if len(faces) == 0:
            continue
        used, local = np.unique(faces, return_inverse=True)
        local = local.reshape(-1, 3).astype(np.uint32)
        attrs = {
            "POSITION": add_accessor(mesh.positions[used].astype(np.float32), 5126, "VEC3", 34962, minmax=True),
            "NORMAL": add_accessor(normals[used].astype(np.float32), 5126, "VEC3", 34962),
        }
        if mesh.uvs is not None:
            attrs["TEXCOORD_0"] = add_accessor(mesh.uvs[used].astype(np.float32), 5126, "VEC2", 34962)
        idx = add_accessor(local.reshape(-1), 5125, "SCALAR", 34963)
        primitives.append({"attributes": attrs, "indices": idx, "material": mi, "mode": 4})

    gltf: dict = {
        "asset": {"version": "2.0", "generator": generator},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "asset_root", **(node_transform or {})}],
        "meshes": [{"primitives": primitives}],
        "materials": materials_json,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": sum(len(p) for p in bin_parts)}],
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    if extras:
        gltf["asset"]["extras"] = extras
    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":"), sort_keys=True).encode("utf-8"), b" ")
    bin_bytes = b"".join(bin_parts)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    out = io.BytesIO()
    out.write(struct.pack("<III", GLB_MAGIC, 2, total))
    out.write(struct.pack("<II", len(json_bytes), CHUNK_JSON))
    out.write(json_bytes)
    out.write(struct.pack("<II", len(bin_bytes), CHUNK_BIN))
    out.write(bin_bytes)
    return out.getvalue()


# --------------------------------------------------------------------------------------------- reader


@dataclass
class GLBContainer:
    gltf: dict
    bin: bytes


def parse_container(data: bytes, *, max_bytes: int = MAX_FILE_BYTES) -> GLBContainer:
    if len(data) > max_bytes:
        raise _fail("too_large", f"GLB is larger than the {max_bytes // (1024 * 1024)} MiB limit.")
    if len(data) < 20:
        raise _fail("truncated", "File is too short to be a GLB.")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise _fail("bad_magic", "Not a binary glTF (GLB) file.")
    if version != 2:
        raise _fail("bad_version", f"Only GLB version 2 is supported (got {version}).")
    if length != len(data):
        raise _fail("length_mismatch", "GLB header length does not match the file size.")
    off = 12
    jlen, jtype = struct.unpack_from("<II", data, off)
    off += 8
    if jtype != CHUNK_JSON:
        raise _fail("chunk", "First GLB chunk must be JSON.")
    if jlen > MAX_JSON_BYTES or off + jlen > len(data):
        raise _fail("chunk", "JSON chunk is too large or runs past the end of the file.")
    try:
        gltf = json.loads(data[off : off + jlen].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise _fail("json", "JSON chunk is not valid UTF-8 JSON.") from None
    if not isinstance(gltf, dict):
        raise _fail("json", "glTF JSON root must be an object.")
    off += jlen
    binary = b""
    if off < len(data):
        if off + 8 > len(data):
            raise _fail("chunk", "Truncated BIN chunk header.")
        blen, btype = struct.unpack_from("<II", data, off)
        off += 8
        if btype != CHUNK_BIN:
            raise _fail("chunk", "Second GLB chunk must be BIN.")
        if off + blen > len(data):
            raise _fail("chunk", "BIN chunk runs past the end of the file.")
        binary = data[off : off + blen]
    return GLBContainer(gltf=gltf, bin=binary)


def _list(g: dict, key: str) -> list:
    v = g.get(key, [])
    if not isinstance(v, list):
        raise _fail("json", f"'{key}' must be an array.")
    return v


def _idx(value, n: int, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value >= n:
        raise _fail("bad_reference", f"Invalid {what} index.", reference=str(value))
    return value


def _check_structure(c: GLBContainer) -> None:
    g = c.gltf
    asset = g.get("asset")
    if not isinstance(asset, dict) or str(asset.get("version")) != "2.0":
        raise _fail("bad_version", "asset.version must be '2.0'.")
    used = set(g.get("extensionsUsed", []) or [])
    required = set(g.get("extensionsRequired", []) or [])
    unsupported = sorted((used | required) - SUPPORTED_EXTENSIONS)
    if unsupported:
        raise _fail(
            "unsupported_extension",
            "This file uses glTF extensions that MeshMind does not support (for example mesh compression).",
            extensions=unsupported,
        )
    buffers = _list(g, "buffers")
    if len(buffers) > 1:
        raise _fail("external_uri", "Only the single embedded GLB buffer is supported.")
    for b in buffers:
        if not isinstance(b, dict):
            raise _fail("json", "Buffer must be an object.")
        if "uri" in b:
            raise _fail("external_uri", "Buffers that reference external or data URIs are not accepted.")
        bl = b.get("byteLength")
        if not isinstance(bl, int) or bl < 0 or bl > len(c.bin):
            raise _fail("buffer_bounds", "Buffer byteLength is larger than the embedded BIN chunk.")
    for im in _list(g, "images"):
        if not isinstance(im, dict) or "uri" in im:
            raise _fail("external_uri", "Images must be embedded in the GLB, not referenced by URI.")
    for v in _list(g, "bufferViews"):
        if not isinstance(v, dict):
            raise _fail("json", "bufferView must be an object.")
        _idx(v.get("buffer"), len(buffers), "buffer")
        bo, bl = v.get("byteOffset", 0), v.get("byteLength")
        if not isinstance(bo, int) or not isinstance(bl, int) or bo < 0 or bl < 0:
            raise _fail("buffer_bounds", "bufferView offset/length must be non-negative integers.")
        if bo + bl > buffers[v["buffer"]]["byteLength"]:
            raise _fail("buffer_bounds", "bufferView runs past the end of its buffer.")
        bs = v.get("byteStride")
        if bs is not None and (not isinstance(bs, int) or bs < 4 or bs > 252 or bs % 4):
            raise _fail("buffer_bounds", "bufferView byteStride is invalid.")
    if len(_list(g, "nodes")) > MAX_NODES:
        raise _fail("too_complex", "Too many scene nodes.")


def _read_accessor(c: GLBContainer, index: int, *, allow_types: set[str], allow_ctypes: set[int]) -> np.ndarray:
    g = c.gltf
    accessors = _list(g, "accessors")
    acc = accessors[_idx(index, len(accessors), "accessor")]
    if not isinstance(acc, dict):
        raise _fail("json", "Accessor must be an object.")
    if "sparse" in acc:
        raise _fail("unsupported_feature", "Sparse accessors are not supported yet.")
    atype, ctype, count = acc.get("type"), acc.get("componentType"), acc.get("count")
    if atype not in allow_types or ctype not in allow_ctypes:
        raise _fail("accessor_type", f"Unsupported accessor layout {atype}/{ctype}.")
    if not isinstance(count, int) or count < 0 or count > MAX_VERTICES * 3:
        raise _fail("accessor_bounds", "Accessor count is invalid or too large.")
    if acc.get("normalized"):
        raise _fail("accessor_type", "Normalized integer attributes are not supported yet.")
    if "bufferView" not in acc:
        raise _fail("accessor_bounds", "Accessors without a bufferView are not supported.")
    views = _list(g, "bufferViews")
    view = views[_idx(acc["bufferView"], len(views), "bufferView")]
    fmt, size = COMPONENT[ctype]
    ncomp = NUM_COMPONENTS[atype]
    elem = size * ncomp
    stride = view.get("byteStride") or elem
    aoff = acc.get("byteOffset", 0)
    if not isinstance(aoff, int) or aoff < 0 or aoff % size:
        raise _fail("accessor_bounds", "Accessor byteOffset is invalid or misaligned.")
    if count and aoff + stride * (count - 1) + elem > view["byteLength"]:
        raise _fail("accessor_bounds", "Accessor reads past the end of its bufferView.")
    start = view.get("byteOffset", 0) + aoff
    dt = np.dtype("<" + fmt)
    if count == 0:
        return np.zeros((0, ncomp), dtype=dt)
    if stride == elem:
        arr = np.frombuffer(c.bin, dtype=dt, count=count * ncomp, offset=start).reshape(count, ncomp)
    else:
        rows = np.lib.stride_tricks.as_strided(
            np.frombuffer(c.bin, dtype=np.uint8, count=stride * (count - 1) + elem, offset=start),
            shape=(count, elem),
            strides=(stride, 1),
        )
        arr = np.frombuffer(np.ascontiguousarray(rows).tobytes(), dtype=dt).reshape(count, ncomp)
    return arr.copy()


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        m = node["matrix"]
        if not isinstance(m, list) or len(m) != 16:
            raise _fail("bad_transform", "Node matrix must have 16 numbers.")
        mat = np.array(m, dtype=np.float64).reshape(4, 4).T  # column-major
    else:
        t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
        q = np.array(node.get("rotation", [0, 0, 0, 1]), dtype=np.float64)
        s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
        if t.shape != (3,) or q.shape != (4,) or s.shape != (3,):
            raise _fail("bad_transform", "Node translation/rotation/scale have the wrong shape.")
        qn = np.linalg.norm(q)
        x, y, z, w = (q / qn) if qn > 0 else (0.0, 0.0, 0.0, 1.0)
        r = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        mat = np.eye(4)
        mat[:3, :3] = r * s[None, :]
        mat[:3, 3] = t
    if not np.all(np.isfinite(mat)):
        raise _fail("nonfinite", "Node transform contains non-finite values.")
    return mat


def _decode_png(png: bytes, what: str) -> tuple[int, int]:
    from PIL import Image

    try:
        with Image.open(io.BytesIO(png)) as im:
            w, h = im.size
            if w > MAX_TEXTURE_DIM or h > MAX_TEXTURE_DIM:
                raise _fail("texture_too_large", f"{what} is {w}x{h}; the limit is {MAX_TEXTURE_DIM}.")
            if im.format not in ("PNG", "JPEG"):
                raise _fail("texture_format", f"{what} must be PNG or JPEG.")
            im.verify()
            return w, h
    except InvalidInput:
        raise
    except Exception:
        raise _fail("texture_decode", f"{what} could not be decoded.") from None


def _image_bytes(c: GLBContainer, tex_index, what: str) -> bytes:
    g = c.gltf
    textures = _list(g, "textures")
    tex = textures[_idx(tex_index, len(textures), "texture")]
    images = _list(g, "images")
    img = images[_idx(tex.get("source"), len(images), "image")]
    views = _list(g, "bufferViews")
    view = views[_idx(img.get("bufferView"), len(views), "bufferView")]
    start = view.get("byteOffset", 0)
    data = bytes(c.bin[start : start + view["byteLength"]])
    _decode_png(data, what)
    return data


def _read_materials(c: GLBContainer) -> list[Material]:
    out = []
    for i, m in enumerate(_list(c.gltf, "materials")):
        if not isinstance(m, dict):
            raise _fail("json", "Material must be an object.")
        if m.get("alphaMode", "OPAQUE") != "OPAQUE":
            raise _fail("unsupported_material", "Only opaque materials are in scope (plan S00).")
        pbr = m.get("pbrMetallicRoughness", {}) or {}
        bcf = pbr.get("baseColorFactor", [1, 1, 1, 1])
        mat = Material(
            name=str(m.get("name", f"material_{i}"))[:120],
            base_color_factor=tuple(float(x) for x in bcf),
            metallic_factor=float(pbr.get("metallicFactor", 1.0)),
            roughness_factor=float(pbr.get("roughnessFactor", 1.0)),
            origin=str((m.get("extras") or {}).get("origin", "unknown"))[:40],
        )
        if "baseColorTexture" in pbr:
            mat.base_color_png = _image_bytes(c, pbr["baseColorTexture"].get("index"), "Base color texture")
        if "metallicRoughnessTexture" in pbr:
            mat.metallic_roughness_png = _image_bytes(
                c, pbr["metallicRoughnessTexture"].get("index"), "Metallic-roughness texture"
            )
        out.append(mat)
    return out


def read_glb(data: bytes) -> Mesh:
    """Parse a GLB into one canonical mesh with scene transforms applied."""
    c = parse_container(data)
    _check_structure(c)
    g = c.gltf
    materials = _read_materials(c)
    default_mat = None
    meshes = _list(g, "meshes")
    nodes = _list(g, "nodes")
    scenes = _list(g, "scenes")
    if scenes:
        si = _idx(g.get("scene", 0), len(scenes), "scene")
        roots = scenes[si].get("nodes", [])
    else:
        roots = list(range(len(nodes)))

    pos_parts, tri_parts, uv_parts, nrm_parts, mat_parts = [], [], [], [], []
    have_uv_all = True
    vbase = 0
    ftotal = 0
    stack = [(r, np.eye(4), 0) for r in roots]
    visited: set[int] = set()
    while stack:
        ni, parent, depth = stack.pop()
        ni = _idx(ni, len(nodes), "node")
        if ni in visited:
            raise _fail("bad_scene", "Scene graph has a cycle or a node used twice.")
        visited.add(ni)
        if depth > MAX_NODE_DEPTH:
            raise _fail("too_complex", "Scene graph is too deep.")
        node = nodes[ni]
        world = parent @ _node_matrix(node)
        for ch in node.get("children", []) or []:
            stack.append((ch, world, depth + 1))
        if "mesh" not in node:
            continue
        mdef = meshes[_idx(node["mesh"], len(meshes), "mesh")]
        lin = world[:3, :3]
        det = float(np.linalg.det(lin))
        if abs(det) < 1e-20:
            raise _fail("bad_transform", "Node transform is singular.")
        normal_mat = np.linalg.inv(lin).T
        for prim in mdef.get("primitives", []):
            mode = prim.get("mode", 4)
            if mode != 4:
                raise _fail("unsupported_primitive", "Only TRIANGLES primitives are supported.", mode=mode)
            if prim.get("targets"):
                raise _fail("unsupported_feature", "Morph targets are out of scope for static props.")
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                raise _fail("no_geometry", "Primitive has no POSITION attribute.")
            pos = _read_accessor(c, attrs["POSITION"], allow_types={"VEC3"}, allow_ctypes={5126}).astype(np.float64)
            n = len(pos)
            if "indices" in prim:
                idx = _read_accessor(c, prim["indices"], allow_types={"SCALAR"}, allow_ctypes={5121, 5123, 5125})
                idx = idx.reshape(-1).astype(np.int64)
            else:
                idx = np.arange(n, dtype=np.int64)
            if len(idx) % 3:
                raise _fail("bad_indices", "Index count is not a multiple of 3.")
            if len(idx) and idx.max() >= n:
                raise _fail("index_overflow", "An index points past the end of the vertex array.")
            ftotal += len(idx) // 3
            if ftotal > MAX_TRIANGLES:
                raise _fail("too_many_triangles", f"More than {MAX_TRIANGLES:,} triangles.")
            if vbase + n > MAX_VERTICES:
                raise _fail("too_many_vertices", "Too many vertices.")
            if not np.all(np.isfinite(pos)):
                raise _fail("nonfinite", "POSITION contains NaN or infinite values.")
            wp = pos @ lin.T + world[:3, 3]
            nrm = None
            if "NORMAL" in attrs:
                nrm = _read_accessor(c, attrs["NORMAL"], allow_types={"VEC3"}, allow_ctypes={5126}).astype(np.float64)
                if len(nrm) != n or not np.all(np.isfinite(nrm)):
                    raise _fail("nonfinite", "NORMAL is missing values or non-finite.")
                nrm = nrm @ normal_mat.T
                ln = np.linalg.norm(nrm, axis=1, keepdims=True)
                ln[ln == 0] = 1.0
                nrm = nrm / ln
            uv = None
            if "TEXCOORD_0" in attrs:
                uv = _read_accessor(c, attrs["TEXCOORD_0"], allow_types={"VEC2"}, allow_ctypes={5126}).astype(
                    np.float64
                )
                if len(uv) != n or not np.all(np.isfinite(uv)):
                    raise _fail("nonfinite", "TEXCOORD_0 is missing values or non-finite.")
            else:
                have_uv_all = False
            tris = idx.reshape(-1, 3)
            if det < 0:  # mirrored transform: fix winding so faces stay outward
                tris = tris[:, [0, 2, 1]]
            if "material" in prim:
                mi = _idx(prim["material"], len(materials), "material")
            else:
                if default_mat is None:
                    materials.append(Material(name="default", origin="default"))
                    default_mat = len(materials) - 1
                mi = default_mat
            pos_parts.append(wp)
            tri_parts.append(tris + vbase)
            nrm_parts.append(nrm)
            uv_parts.append(uv)
            mat_parts.append(np.full(len(tris), mi, dtype=np.int64))
            vbase += n
    if not tri_parts or sum(len(t) for t in tri_parts) == 0:
        raise _fail("no_geometry", "The scene contains no triangles.")
    positions = np.concatenate(pos_parts)
    normals = None
    if all(nn is not None for nn in nrm_parts):
        normals = np.concatenate(nrm_parts)
    uvs = np.concatenate(uv_parts) if have_uv_all else None
    mesh = Mesh(
        positions=positions,
        triangles=np.concatenate(tri_parts),
        uvs=uvs,
        normals=normals,
        face_material=np.concatenate(mat_parts),
        materials=materials or [Material(name="default", origin="default")],
    )
    for mi, mat in enumerate(mesh.materials):
        if mat.textured and mesh.uvs is None and np.any(mesh.face_material == mi):
            raise _fail("textured_without_uv", "A textured material is used by faces that have no UVs.")
    return mesh


def validate_glb(data: bytes) -> dict:
    """Independent structural check used at export time. Returns a report; never raises on content."""
    issues: list[dict] = []
    info: dict = {}
    try:
        c = parse_container(data)
        _check_structure(c)
        g = c.gltf
        for mi, m in enumerate(_list(g, "meshes")):
            for pi, prim in enumerate(m.get("primitives", [])):
                pa = prim.get("attributes", {}).get("POSITION")
                acc = _list(g, "accessors")[pa] if isinstance(pa, int) else None
                if acc is not None and ("min" not in acc or "max" not in acc):
                    issues.append(
                        {"severity": "error", "code": "position_minmax", "where": f"mesh {mi} primitive {pi}",
                         "message": "POSITION accessor must declare min and max (glTF 2.0 core)."}
                    )
                if acc is not None and "min" in acc:
                    pos = _read_accessor(c, pa, allow_types={"VEC3"}, allow_ctypes={5126})
                    tol = 1e-5 * max(1.0, float(np.abs(pos).max()) if len(pos) else 1.0)
                    if len(pos) and (
                        np.any(np.abs(pos.min(axis=0) - np.array(acc["min"], dtype=np.float32)) > tol)
                        or np.any(np.abs(pos.max(axis=0) - np.array(acc["max"], dtype=np.float32)) > tol)
                    ):
                        issues.append({"severity": "error", "code": "position_minmax_mismatch",
                                       "where": f"mesh {mi} primitive {pi}",
                                       "message": "Declared POSITION min/max does not match the data."})
                na = prim.get("attributes", {}).get("NORMAL")
                if isinstance(na, int):
                    nrm = _read_accessor(c, na, allow_types={"VEC3"}, allow_ctypes={5126}).astype(np.float64)
                    if len(nrm):
                        ln = np.linalg.norm(nrm, axis=1)
                        if np.any(np.abs(ln - 1.0) > 1e-3):
                            issues.append({"severity": "error", "code": "normal_not_unit",
                                           "where": f"mesh {mi} primitive {pi}",
                                           "message": "NORMAL vectors must be unit length."})
        mesh = read_glb(data)
        info = {
            "triangles": mesh.face_count,
            "vertices": mesh.vertex_count,
            "materials": len(mesh.materials),
            "textured": any(m.textured for m in mesh.materials),
            "has_uv": mesh.uvs is not None,
            "generator": str(g.get("asset", {}).get("generator", ""))[:120],
        }
    except InvalidInput as e:
        issues.append({"severity": "error", "code": e.code, "message": e.safe_message})
    except Exception:  # defensive: the validator itself must never crash the export
        issues.append({"severity": "error", "code": "glb.unreadable", "message": "File could not be parsed."})
    return {"valid": not any(i["severity"] == "error" for i in issues), "issues": issues, "info": info}

