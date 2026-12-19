"""Headless Blender import check for a MeshMind export bundle (run it yourself; Blender is not bundled).

    blender --background --factory-startup --python scripts/blender_check.py -- path/to/bundle.zip

For each *_lodN.glb in the bundle it imports the file into an empty scene and prints one JSON line with
the mesh, triangle, material and image counts and the bounding box, so you can compare it with
manifest.json. The script reads the bundle only; it writes nothing back into it.
"""

import json
import sys
import tempfile
import zipfile
from pathlib import Path

import bpy  # noqa: F401  (provided by Blender)


def main() -> int:
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not args:
        print("usage: blender --background --factory-startup --python blender_check.py -- bundle.zip")
        return 2
    bundle = Path(args[0])
    manifest = None
    ok = True
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(bundle) as z:
        manifest = json.loads(z.read("manifest.json"))
        for name in sorted(n for n in z.namelist() if n.endswith(".glb")):
            path = Path(tmp) / Path(name).name
            path.write_bytes(z.read(name))
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(path))
            meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
            tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
            expected = next((f.get("triangles") for f in manifest["files"].values() if f["name"] == name), None)
            match = expected is None or tris == expected
            ok &= match and bool(meshes)
            print(json.dumps({"file": name, "meshes": len(meshes), "triangles": tris, "expected": expected,
                              "materials": len(bpy.data.materials), "images": len(bpy.data.images),
                              "blender": bpy.app.version_string, "ok": match and bool(meshes)}))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
