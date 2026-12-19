"""Durable jobs with leases and fencing tokens (plan S04 / EXECUTION).

QUEUED -> LEASED -> RUNNING -> VERIFYING -> SUCCEEDED. Any active state may become FAILED or
CANCEL_REQUESTED -> CANCELLED. An expired lease becomes LOST, then a new attempt if the retry budget
(2 retries) allows. Publication is one transaction that checks the attempt's fencing token, the lease
deadline and the cancel flag *and* inserts the revision, so a stale or cancelled attempt can never publish.
"""

from __future__ import annotations

import json
import secrets
import time

from .canonical import canonical_hash
from .errors import Conflict, MeshMindError, NotFound
from .store import Workspace, insert_revision, new_id

ACTIVE = ("LEASED", "RUNNING", "VERIFYING", "CANCEL_REQUESTED")
TERMINAL = ("SUCCEEDED", "FAILED", "CANCELLED")
MAX_ATTEMPTS = 3  # first try + 2 retries
LEASE_SECONDS = 120.0


EVENT_RETENTION = 2000  # bounded ring for the event stream; older cursors must resync


def _event(con, job_id: str, state: str, attempt: int, note: str = "") -> None:
    seq = con.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM job_event WHERE job_id=?", (job_id,)).fetchone()[0]
    now = time.time()
    con.execute("INSERT INTO job_event VALUES (?,?,?,?,?,?)", (job_id, seq, state, attempt, note[:300], now))
    row = con.execute("SELECT asset_id, stage FROM job WHERE id=?", (job_id,)).fetchone()
    con.execute("INSERT INTO event_log(job_id, asset_id, stage, state, attempt_no, note, at) VALUES (?,?,?,?,?,?,?)",
                (job_id, row["asset_id"] if row else None, row["stage"] if row else None, state, attempt, note[:300], now))
    con.execute("DELETE FROM event_log WHERE id <= (SELECT MAX(id) FROM event_log) - ?", (EVENT_RETENTION,))


def events_since(ws: Workspace, cursor: int = 0, limit: int = 200) -> dict:
    """Monotonic, global job events after `cursor`. If the cursor fell out of the bounded ring, the
    caller must resync from a snapshot (plan: "bounded ring with explicit resync")."""
    con = ws.connect()
    try:
        lo = con.execute("SELECT MIN(id), MAX(id) FROM event_log").fetchone()
        oldest, newest = lo[0] or 0, lo[1] or 0
        if cursor and oldest and cursor < oldest - 1:
            return {"resync": True, "cursor": newest, "events": []}
        rows = [dict(r) for r in con.execute("SELECT * FROM event_log WHERE id > ? ORDER BY id LIMIT ?",
                                             (int(cursor), max(1, min(int(limit), 500))))]
    finally:
        con.close()
    return {"resync": False, "cursor": rows[-1]["id"] if rows else max(int(cursor), 0), "events": rows}


def list_jobs(ws: Workspace, asset_id: str | None = None, limit: int = 50) -> list[dict]:
    con = ws.connect()
    try:
        q = "SELECT id FROM job" + (" WHERE asset_id=?" if asset_id else "") + " ORDER BY created_at DESC LIMIT ?"
        ids = [r[0] for r in con.execute(q, ((asset_id, limit) if asset_id else (limit,)))]
    finally:
        con.close()
    return [get_job(ws, i) for i in ids]


def create_job(ws: Workspace, asset_id: str, stage: str, params: dict, idempotency_key: str | None = None,
               depends_on: str | None = None) -> dict:
    """Queue a stage. With `depends_on`, the job cannot be claimed until that parent job SUCCEEDED, and its
    `parent_revision` is taken from the parent's committed result at claim time (plan: child stages cannot
    start before committed parents)."""
    digest = canonical_hash({"asset": asset_id, "stage": stage, "params": params, "depends_on": depends_on})
    with ws.tx() as con:
        if con.execute("SELECT 1 FROM asset WHERE id=?", (asset_id,)).fetchone() is None:
            raise NotFound("asset.not_found", "No such asset.")
        if idempotency_key:
            row = con.execute("SELECT * FROM job WHERE stage=? AND idempotency_key=?", (stage, idempotency_key)).fetchone()
            if row is not None:
                if row["input_digest"] != digest:
                    raise Conflict("job.idempotency_mismatch", "That idempotency key was used for a different request.")
                return dict(row)
        if depends_on is not None and con.execute("SELECT 1 FROM job WHERE id=?", (depends_on,)).fetchone() is None:
            raise NotFound("job.parent_missing", "The job this one depends on does not exist.")
        jid = new_id("job")
        now = time.time()
        con.execute(
            "INSERT INTO job(id, asset_id, stage, input_digest, idempotency_key, state, params, created_at, updated_at,"
            " depends_on) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (jid, asset_id, stage, digest, idempotency_key, "QUEUED", json.dumps(params, sort_keys=True), now, now,
             depends_on),
        )
        _event(con, jid, "QUEUED", 0)
    return get_job(ws, jid)


def get_job(ws: Workspace, job_id: str) -> dict:
    con = ws.connect()
    try:
        row = con.execute("SELECT * FROM job WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise NotFound("job.not_found", "No such job.")
        events = [dict(r) for r in con.execute("SELECT * FROM job_event WHERE job_id=? ORDER BY seq", (job_id,))]
    finally:
        con.close()
    d = dict(row)
    d["params"] = json.loads(d["params"])
    d.pop("lease_token", None)  # never expose fencing tokens
    d["events"] = events
    return d


def claim(ws: Workspace, job_id: str, lease_seconds: float = LEASE_SECONDS) -> tuple[str, int]:
    token = secrets.token_hex(16)
    parent_failed = False
    with ws.tx() as con:
        row = con.execute("SELECT * FROM job WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise NotFound("job.not_found", "No such job.")
        if row["state"] != "QUEUED":
            raise Conflict("job.not_claimable", f"Job is {row['state']}, not QUEUED.")
        if row["depends_on"]:
            parent = con.execute("SELECT state, result_revision FROM job WHERE id=?", (row["depends_on"],)).fetchone()
            if parent["state"] in ("FAILED", "CANCELLED"):
                con.execute("UPDATE job SET state='CANCELLED', cancel_requested=1, updated_at=? WHERE id=?",
                            (time.time(), job_id))
                _event(con, job_id, "CANCELLED", row["attempt_no"], "parent job did not succeed")
                parent_failed = True
            elif parent["state"] != "SUCCEEDED":
                raise Conflict("job.waiting_parent", "Waiting for the parent job to commit.", retryable=True)
            else:
                params = json.loads(row["params"])
                params["parent_revision"] = parent["result_revision"]
                con.execute("UPDATE job SET params=? WHERE id=?", (json.dumps(params, sort_keys=True), job_id))
        if not parent_failed:
            attempt = row["attempt_no"] + 1
            con.execute(
                "UPDATE job SET state='LEASED', attempt_no=?, lease_token=?, deadline=?, updated_at=? WHERE id=? AND state='QUEUED'",
                (attempt, token, time.time() + lease_seconds, time.time(), job_id),
            )
            _event(con, job_id, "LEASED", attempt)
    if parent_failed:
        raise Conflict("job.parent_failed", "The job this one depends on did not succeed, so it was cancelled.")
    return token, attempt


def _guarded(con, job_id: str, token: str, allowed: tuple[str, ...]):
    row = con.execute("SELECT * FROM job WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise NotFound("job.not_found", "No such job.")
    if row["lease_token"] != token:
        raise Conflict("job.stale_attempt", "This attempt was superseded; its result is quarantined.")
    if row["deadline"] is not None and row["deadline"] < time.time():
        raise Conflict("job.lease_expired", "The lease expired; this attempt can no longer publish.")
    if row["cancel_requested"]:
        raise Conflict("job.cancelled", "Cancellation was requested; nothing will be published.")
    if row["state"] not in allowed:
        raise Conflict("job.bad_state", f"Job is {row['state']}.")
    return row


def transition(ws: Workspace, job_id: str, token: str, to: str, lease_seconds: float = LEASE_SECONDS) -> None:
    allowed = {"RUNNING": ("LEASED", "RUNNING"), "VERIFYING": ("RUNNING",)}[to]
    with ws.tx() as con:
        row = _guarded(con, job_id, token, allowed)
        con.execute("UPDATE job SET state=?, deadline=?, updated_at=? WHERE id=?",
                    (to, time.time() + lease_seconds, time.time(), job_id))
        if row["state"] != to:
            _event(con, job_id, to, row["attempt_no"])


def heartbeat(ws: Workspace, job_id: str, token: str, lease_seconds: float = LEASE_SECONDS) -> None:
    with ws.tx() as con:
        _guarded(con, job_id, token, ("LEASED", "RUNNING", "VERIFYING"))
        con.execute("UPDATE job SET deadline=?, updated_at=? WHERE id=?", (time.time() + lease_seconds, time.time(), job_id))


def publish(ws: Workspace, job_id: str, token: str, *, parent_ids: list[str], recipe_hash: str, source_kind: str,
            meta: dict, artifacts: dict[str, str]) -> str:
    """Compare-and-set on the active attempt, then insert the revision in the same transaction."""
    with ws.tx() as con:
        row = _guarded(con, job_id, token, ("VERIFYING",))
        rid = insert_revision(con, row["asset_id"], parent_ids, recipe_hash, source_kind, meta, artifacts)
        con.execute("UPDATE job SET state='SUCCEEDED', result_revision=?, lease_token=NULL, updated_at=? WHERE id=?",
                    (rid, time.time(), job_id))
        _event(con, job_id, "SUCCEEDED", row["attempt_no"], rid)
    return rid


def fail(ws: Workspace, job_id: str, token: str, error: MeshMindError) -> str:
    with ws.tx() as con:
        row = con.execute("SELECT * FROM job WHERE id=?", (job_id,)).fetchone()
        if row is None or row["lease_token"] != token:
            return "ignored"  # a stale attempt cannot change the job
        if row["cancel_requested"]:
            state = "CANCELLED"
        elif error.retryable and row["attempt_no"] < MAX_ATTEMPTS:
            state = "QUEUED"
        else:
            state = "FAILED"
        con.execute(
            "UPDATE job SET state=?, error_code=?, error_message=?, lease_token=NULL, deadline=NULL, updated_at=? WHERE id=?",
            (state, error.code, error.safe_message, time.time(), job_id),
        )
        _event(con, job_id, state, row["attempt_no"], error.code)
    return state


def cancel(ws: Workspace, job_id: str) -> str:
    with ws.tx() as con:
        row = con.execute("SELECT * FROM job WHERE id=?", (job_id,)).fetchone()
        if row is None:
            raise NotFound("job.not_found", "No such job.")
        if row["state"] in TERMINAL:
            return row["state"]
        if row["state"] == "QUEUED":
            con.execute("UPDATE job SET state='CANCELLED', cancel_requested=1, updated_at=? WHERE id=?", (time.time(), job_id))
            _event(con, job_id, "CANCELLED", row["attempt_no"])
            return "CANCELLED"
        con.execute("UPDATE job SET state='CANCEL_REQUESTED', cancel_requested=1, updated_at=? WHERE id=?", (time.time(), job_id))
        _event(con, job_id, "CANCEL_REQUESTED", row["attempt_no"])
        return "CANCEL_REQUESTED"


def finish_cancel(ws: Workspace, job_id: str) -> None:
    with ws.tx() as con:
        row = con.execute("SELECT * FROM job WHERE id=?", (job_id,)).fetchone()
        if row is not None and row["state"] == "CANCEL_REQUESTED":
            con.execute("UPDATE job SET state='CANCELLED', lease_token=NULL, updated_at=? WHERE id=?", (time.time(), job_id))
            _event(con, job_id, "CANCELLED", row["attempt_no"], "partial output quarantined")


def recover(ws: Workspace, now: float | None = None) -> list[dict]:
    """Expire lost leases. Lost attempts are re-queued while the retry budget lasts."""
    now = time.time() if now is None else now
    actions = []
    with ws.tx() as con:
        rows = con.execute(
            "SELECT * FROM job WHERE state IN ('LEASED','RUNNING','VERIFYING') AND deadline IS NOT NULL AND deadline < ?",
            (now,),
        ).fetchall()
        for row in rows:
            _event(con, row["id"], "LOST", row["attempt_no"], f"lease expired in {row['state']}")
            nxt = "QUEUED" if row["attempt_no"] < MAX_ATTEMPTS else "FAILED"
            con.execute(
                "UPDATE job SET state=?, lease_token=NULL, deadline=NULL, error_code=?, updated_at=? WHERE id=?",
                (nxt, None if nxt == "QUEUED" else "job.lost", now, row["id"]),
            )
            _event(con, row["id"], nxt, row["attempt_no"])
            actions.append({"job_id": row["id"], "lost_in": row["state"], "attempt": row["attempt_no"], "now": nxt})
        cancelled = con.execute("SELECT * FROM job WHERE state='CANCEL_REQUESTED' AND (deadline IS NULL OR deadline < ?)",
                                (now,)).fetchall()
        for row in cancelled:
            con.execute("UPDATE job SET state='CANCELLED', lease_token=NULL, updated_at=? WHERE id=?", (now, row["id"]))
            _event(con, row["id"], "CANCELLED", row["attempt_no"], "recovered")
            actions.append({"job_id": row["id"], "now": "CANCELLED"})
    return actions
