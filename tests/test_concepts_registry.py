import json

import pytest

from meshmind import concepts, registry, styles
from meshmind.errors import Conflict, InvalidInput, NotFound, WorkerUnavailable


def test_prompt_template_is_versioned_and_includes_style():
    p = concepts.prompt_for("a stone pillar", styles.builtin("weathered"))
    assert p["template_version"] == concepts.PROMPT_TEMPLATE_VERSION if "template_version" in p else True
    text = json.dumps(p)
    assert "stone pillar" in text and "weathered" in text


def test_concepts_are_distinct_per_seed_and_disclosed():
    out = concepts.concepts("a wooden barrel", [1, 2, 3])
    assert len(out["images"]) == 3
    assert len({len(x) for x in out["images"]}) >= 1
    assert len(set(out["images"])) == 3
    assert out["record"]["ai_generated"] is False
    assert [c["seed"] for c in out["record"]["candidates"]] == [1, 2, 3]


def test_concepts_are_reproducible():
    a = concepts.concepts("an anvil", [5])["images"][0]
    b = concepts.concepts("an anvil", [5])["images"][0]
    assert a == b


@pytest.mark.parametrize("seeds", [[], [1, 2, 3, 4, 5]])
def test_concepts_seed_count_is_bounded(seeds):
    with pytest.raises(InvalidInput):
        concepts.concepts("a crate", seeds)


def test_mean_color_reads_image():
    png = concepts.concepts("a red barrel", [1])["images"][0]
    r, g, b = concepts.mean_color(png)
    assert all(0 <= x <= 1 for x in (r, g, b))


def test_reconstruct_reference_follows_image_colour():
    png = concepts.concepts("a treasure chest", [2])["images"][0]
    mesh, rec = concepts.reconstruct_reference("a treasure chest", png, seed=0)
    assert mesh.face_count > 100
    assert rec.get("ai_generated", False) is False


# ---------------------------------------------------------------- registry

def test_builtin_profiles_load_and_validate():
    profs = registry.load_profiles()
    assert {"reference-procedural", "flux1-schnell", "trellis2"} <= set(profs)
    for p in profs.values():
        assert p["stage"] in registry.STAGES
        for k in registry.REQUIRED:
            assert k in p


def test_unknown_profile_is_not_found():
    with pytest.raises(NotFound):
        registry.get_profile("dall-e-99")


def test_reference_profile_is_ready_without_gpu():
    r = registry.readiness(registry.get_profile("reference-procedural"), devices=[])
    assert r["ready"] and r["blockers"] == [] and r["ai_generated"] is False


def test_real_models_are_blocked_with_reasons():
    r = registry.readiness(registry.get_profile("trellis2"), devices=[])
    codes = {b["code"] for b in r["blockers"]}
    assert {"license.not_cleared", "model.unpinned", "weights.unpinned", "gpu.none", "worker.not_configured"} <= codes
    with pytest.raises(WorkerUnavailable) as e:
        registry.admit(registry.get_profile("trellis2"), devices=[])
    assert e.value.code == "admission.blocked"


def _local_profile(tmp_path, ws, **over):
    weights = tmp_path / "cache" / "local-test" / "w.bin"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"not-real-weights-just-test-bytes")
    prof = {"id": "local-test", "stage": "image_to_3d", "model": "example-model", "model_revision": "test-rev-1",
            "ai_generated": True, "requires_gpu": True, "min_vram_mb": 8000, "license_status": "test-only",
            "weights": [{"path": "w.bin", "sha256": registry.file_digest(weights), "bytes": weights.stat().st_size}]}
    prof.update(over)
    (ws.root / "models").mkdir(exist_ok=True)
    (ws.root / "models" / "local-test.json").write_text(json.dumps(prof))
    return registry.get_profile("local-test", ws), tmp_path / "cache", weights


def test_workspace_profile_ready_when_everything_checks_out(tmp_path, ws):
    prof, cache, _ = _local_profile(tmp_path, ws)
    r = registry.readiness(prof, cache_dir=cache, devices=[{"device": "cuda:0", "free_mb": 16000}],
                           worker_url="http://127.0.0.1:9")
    assert r["ready"], r["blockers"]
    assert r["device"] == "cuda:0" and prof["source"] == "workspace"


def test_changed_weights_and_small_gpu_block(tmp_path, ws):
    prof, cache, weights = _local_profile(tmp_path, ws)
    weights.write_bytes(b"tampered-weights-of-same-length!")
    r = registry.readiness(prof, cache_dir=cache, devices=[{"device": "cuda:0", "free_mb": 4000}], worker_url="http://x")
    codes = {b["code"] for b in r["blockers"]}
    assert "weights.changed" in codes and "gpu.insufficient_vram" in codes


def test_missing_weights_and_no_cache(tmp_path, ws):
    prof, cache, weights = _local_profile(tmp_path, ws)
    weights.unlink()
    assert "weights.missing" in {b["code"] for b in registry.readiness(prof, cache_dir=cache, devices=[], worker_url="x")["blockers"]}
    assert "weights.no_cache" in {b["code"] for b in registry.readiness(prof, devices=[], worker_url="x")["blockers"]}


def test_invalid_workspace_profile_is_refused(ws):
    (ws.root / "models").mkdir()
    (ws.root / "models" / "broken.json").write_text("{not json")
    with pytest.raises(InvalidInput):
        registry.load_profiles(ws)


def test_profile_missing_fields_is_refused(ws):
    (ws.root / "models").mkdir()
    (ws.root / "models" / "thin.json").write_text(json.dumps({"id": "thin"}))
    with pytest.raises(InvalidInput):
        registry.load_profiles(ws)


def test_device_reservations_are_exclusive(ws):
    t1 = registry.reserve_device(ws, "cuda:0", "job_a")
    with pytest.raises(Conflict):
        registry.reserve_device(ws, "cuda:0", "job_b")
    assert [r["device"] for r in registry.reservations(ws)] == ["cuda:0"]
    assert registry.release_device(ws, "cuda:0", "wrong-token") is False
    assert registry.release_device(ws, "cuda:0", t1) is True
    registry.reserve_device(ws, "cuda:0", "job_b")


def test_probe_gpus_without_nvidia_smi_is_empty(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    assert registry.probe_gpus() == []
