import pytest

from meshmind import generate, reference_worker, service
from meshmind.diagnostics import public, topology
from meshmind.errors import InvalidInput, WorkerUnavailable


@pytest.mark.parametrize("brief,cat", [("a weathered crate", "crate"), ("mossy old barrel", "barrel"), ("jagged rock", "rock")])
def test_procedural_categories(brief, cat):
    mesh, recipe = generate.procedural(brief, seed=1)
    assert recipe["category"] == cat and recipe["ai_generated"] is False
    assert public(topology(mesh))["classification"] == "CLOSED_MANIFOLD"


def test_procedural_is_deterministic():
    a, _ = generate.procedural("rusty barrel", seed=5)
    b, _ = generate.procedural("rusty barrel", seed=5)
    assert (a.positions == b.positions).all()


def test_unsupported_brief_is_refused():
    with pytest.raises(InvalidInput):
        generate.procedural("a dragon with wings", seed=0)


def test_remote_worker_urls_are_refused(monkeypatch):
    monkeypatch.delenv("MESHMIND_ALLOW_REMOTE_WORKER", raising=False)
    with pytest.raises((InvalidInput, WorkerUnavailable)):
        generate.call_worker("http://8.8.8.8:9/", "crate", timeout=1)


def test_unreachable_worker_is_typed():
    with pytest.raises(WorkerUnavailable):
        generate.call_worker("http://127.0.0.1:9", "crate", timeout=1)


def test_reference_worker_round_trip(ws):
    srv, url = reference_worker.start_in_thread()
    try:
        pid = ws.create_project("P", "mobile-prop")
        aid = ws.create_asset(pid, "Rock")
        job = service.submit_and_run(ws, aid, "generate", {"adapter": "worker", "brief": "a rock", "seed": 2, "worker_url": url})
    finally:
        srv.shutdown()
    assert job["state"] == "SUCCEEDED"
    meta = ws.get_revision(job["result_revision"])["meta"]
    assert meta["ai_generated"] is False and meta["rights"] == "model-output"
