import os
import sqlite3
import time

import pytest

from meshmind import jobs, service
from meshmind.errors import Conflict, MeshMindError, NotFound


def _asset(ws):
    pid = ws.create_project("P", "mobile-prop")
    aid = ws.create_asset(pid, "Cube")
    rid = service.add_fixture(ws, aid, "uv_cube")
    return aid, rid


def test_blobs_are_content_addressed_and_verified(ws):
    d = ws.put_blob(b"hello", "text/plain")
    assert ws.put_blob(b"hello", "text/plain") == d
    assert ws.get_blob(d) == b"hello"
    path = ws.object_path(d)
    os.chmod(path, 0o644)
    path.write_bytes(b"tampered")
    with pytest.raises(MeshMindError):
        ws.get_blob(d)


def test_revisions_are_immutable(ws):
    aid, rid = _asset(ws)
    con = sqlite3.connect(ws.root / "meshmind.sqlite3")
    with pytest.raises(sqlite3.DatabaseError):
        con.execute("UPDATE revision SET meta='{}' WHERE id=?", (rid,))
        con.commit()
    con.close()


def test_unknown_ids_are_not_found(ws):
    with pytest.raises(NotFound):
        ws.get_revision("rev_missing")


def test_idempotency_returns_same_job_or_conflicts(ws):
    aid, rid = _asset(ws)
    a = jobs.create_job(ws, aid, "repair", {"parent_revision": rid}, idempotency_key="k1")
    b = jobs.create_job(ws, aid, "repair", {"parent_revision": rid}, idempotency_key="k1")
    assert a["id"] == b["id"]
    with pytest.raises(Conflict):
        jobs.create_job(ws, aid, "repair", {"parent_revision": "other"}, idempotency_key="k1")


def test_stale_attempt_cannot_publish(ws):
    aid, rid = _asset(ws)
    job = jobs.create_job(ws, aid, "repair", {"parent_revision": rid})
    tok, _ = jobs.claim(ws, job["id"], lease_seconds=60)
    jobs.transition(ws, job["id"], tok, "RUNNING")
    actions = jobs.recover(ws, now=time.time() + 3600)
    assert actions and actions[0]["now"] == "QUEUED"
    with pytest.raises(MeshMindError) as e:
        jobs.publish(ws, job["id"], tok, parent_ids=[rid], recipe_hash="x", source_kind="repair", meta={},
                     artifacts={})
    assert e.value.code in ("job.stale_attempt", "job.lease_expired", "job.bad_state")
    done = service.run_job(ws, job["id"])
    assert done["state"] == "SUCCEEDED" and done["attempt_no"] == 2
    assert ws.get_asset(aid)["active_revision"] == done["result_revision"]


def test_cancel_before_claim(ws):
    aid, rid = _asset(ws)
    job = jobs.create_job(ws, aid, "repair", {"parent_revision": rid})
    assert jobs.cancel(ws, job["id"]) == "CANCELLED"
    with pytest.raises(MeshMindError):
        jobs.claim(ws, job["id"])


def test_failed_job_records_typed_error(ws):
    aid, rid = _asset(ws)
    out = service.submit_and_run(ws, aid, "optimize", {"parent_revision": rid, "profile": "nope"})
    assert out["state"] == "FAILED" and out["error"]["code"] == "profile.unknown"
    assert out["exit_code"] == 2


def test_gc_keeps_referenced_blobs(ws):
    aid, rid = _asset(ws)
    # simulate a write that reached disk but crashed before its database row was committed
    orphan = "ab" + "0" * 62
    ws.object_path(orphan).parent.mkdir(parents=True, exist_ok=True)
    ws.object_path(orphan).write_bytes(b"half-written")
    res = ws.gc(grace_seconds=0, apply=True)
    assert orphan in res["orphan_objects"] and res["deleted"] is True
    assert not ws.object_path(orphan).exists()
    rev = ws.get_revision(rid)
    for d in rev["artifacts"].values():
        assert ws.get_blob(d)
