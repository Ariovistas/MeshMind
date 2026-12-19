# Headless Godot 4 import check for MeshMind LOD files (run it yourself; Godot is not bundled).
#
#   godot --headless --script scripts/godot_check.gd -- crate_lod0.glb crate_lod1.glb crate_lod2.glb
#
# For each GLB it builds a scene with GLTFDocument and prints one JSON line with mesh and triangle counts.
# `meshmind engine-check bundle.zip` runs this for you when `godot` is on PATH.
extends SceneTree

func _count_triangles(node: Node) -> Array:
	var meshes := 0
	var tris := 0
	if node is MeshInstance3D and node.mesh:
		meshes += 1
		for s in node.mesh.get_surface_count():
			var arrays = node.mesh.surface_get_arrays(s)
			var idx = arrays[Mesh.ARRAY_INDEX]
			if idx:
				tris += idx.size() / 3
			else:
				tris += arrays[Mesh.ARRAY_VERTEX].size() / 3
	for child in node.get_children():
		var r = _count_triangles(child)
		meshes += r[0]
		tris += r[1]
	return [meshes, tris]

func _init() -> void:
	var args := OS.get_cmdline_user_args()
	var ok := true
	for path in args:
		var doc := GLTFDocument.new()
		var state := GLTFState.new()
		var err := doc.append_from_file(path, state)
		var line := {"file": path.get_file(), "godot": Engine.get_version_info()["string"], "ok": err == OK}
		if err == OK:
			var scene := doc.generate_scene(state)
			var r = _count_triangles(scene)
			line["meshes"] = r[0]
			line["triangles"] = r[1]
			line["ok"] = r[0] > 0
			scene.free()
		ok = ok and line["ok"]
		print(JSON.stringify(line))
	quit(0 if ok else 3)
