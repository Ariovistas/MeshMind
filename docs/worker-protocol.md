# GPU worker protocol

MeshMind never runs a heavy model in its own process. A model runs in a worker you operate, and MeshMind treats
everything it returns as untrusted input. There are two modes.

## Push mode (MeshMind calls the worker)

Used by `generate --adapter worker` and by `reconstruct` when a profile names a `worker_url`.
See [real-model-worker.md](real-model-worker.md) for the request and response format and
`python -m meshmind.reference_worker` for a working reference. Workers must be on loopback or a private network
unless `MESHMIND_ALLOW_REMOTE_WORKER=1` is set on purpose.

## Pull mode (the worker asks MeshMind for work)

Useful when the GPU box can reach MeshMind but not the other way round. Submit a job with
`"executor": "remote"` (only `generate` and `reconstruct` may run remotely); it stays `QUEUED` until a worker
claims it. Start MeshMind with `MESHMIND_WORKER_TOKEN` set; every call below sends `X-MeshMind-Worker-Token`.

```mermaid
sequenceDiagram
  participant W as GPU worker
  participant M as MeshMind
  W->>M: POST /v1/worker/claim {"stages": ["reconstruct"]}
  M-->>W: 200 {job_id, stage, attempt, lease_token, lease_seconds, inputs}
  loop while running
    W->>M: POST /v1/worker/jobs/{id}/heartbeat {lease_token}
  end
  W->>M: POST /v1/worker/jobs/{id}/complete (GLB body, X-Lease-Token, model headers)
  M->>M: bounded read, validate, commit revision (fenced)
  M-->>W: 200 job SUCCEEDED
```

`inputs` holds `brief`, `seed`, `model` and, for `reconstruct`, `image_png_b64` (the conditioning image).

`complete` headers: `X-Lease-Token`, `X-MeshMind-Model`, `X-MeshMind-Model-Revision`,
`X-MeshMind-AI-Generated` (`true` unless stated). The body is capped like any upload, read by the bounded GLB
reader and validated before the revision commits.

`fail` body: `{"lease_token", "code", "message", "retryable"}`. The code is namespaced as `worker.<code>`.

If the worker stops heartbeating, recovery marks the attempt `LOST` and re-queues the job with a new fencing
token. A late `complete` from the old attempt is refused with `409 job.stale_attempt`; the demo (section 10)
and `tests/test_flows.py` show this.

A pull-mode worker in about 30 lines:

```python
import base64, time, httpx

M = "http://127.0.0.1:8765"
H = {"X-MeshMind-Worker-Token": "worker-test-token"}   # the value you set in MESHMIND_WORKER_TOKEN

while True:
    r = httpx.post(f"{M}/v1/worker/claim", json={"stages": ["reconstruct"]}, headers=H)
    if r.status_code == 204:
        time.sleep(5)
        continue
    job = r.json()
    image = base64.b64decode(job["inputs"]["image_png_b64"])
    glb = run_your_model(image, seed=job["inputs"]["seed"])        # your code
    httpx.post(f"{M}/v1/worker/jobs/{job['job_id']}/complete", content=glb, headers={
        **H, "X-Lease-Token": job["lease_token"], "Content-Type": "model/gltf-binary",
        "X-MeshMind-Model": "trellis.2", "X-MeshMind-Model-Revision": "<exact revision>",
        "X-MeshMind-AI-Generated": "true"})
```
