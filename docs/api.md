# HTTP API

Base URL `http://127.0.0.1:8765`. JSON in and out unless noted.

## Auth and safety

- **Host check:** a request whose `Host` header is not `localhost`, `127.0.0.1` or `[::1]` (any port) gets `400`.
- **Origin check:** a browser request from another origin is refused.
- **Session token:** every non-GET request needs `X-MeshMind-Token`. The token is random per process; the studio
  page embeds it. GET requests need none.
- **Worker token:** `/v1/worker/*` needs `X-MeshMind-Worker-Token` equal to `MESHMIND_WORKER_TOKEN`. If that
  variable is unset, the worker endpoints are closed.
- **CSP:** `default-src 'self'; img-src 'self' blob: data:; style-src 'self'`, no inline scripts.

Errors: `{"code": "export.not_approved", "safe_message": "...", "retryable": false, "correlation_id": "..."}` with
`400` (invalid), `401` (token), `404`, `409` (conflict or stale attempt), `422` (quality gate) or `503` (model or
worker not available).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Studio page |
| GET | `/static/{name}` | Studio files (`api.js`, `viewer.js`, `panels.js`, `app.js`, `style.css`) |
| GET | `/v1/health` | `{"ok": true, "version": ...}` |
| GET, POST | `/v1/projects` | List or create (`name`, `profile`) |
| POST | `/v1/projects/{id}/rename`, `/archive` | Manage |
| GET, POST | `/v1/assets` | List (`?project_id=`) or create (`project_id`, `title`, optional `fixture`) |
| POST | `/v1/assets/{id}/rename`, `/archive` | Manage |
| POST | `/v1/assets/{id}/import` | GLB body (`model/gltf-binary`), query `rights`, `target_size`, `pivot` |
| POST | `/v1/assets/{id}/reference` | PNG/JPEG body, query `brief`, `rights`, `size` |
| GET | `/v1/assets/{id}/revisions`, `/graph` | Revision list and graph with parents |
| POST | `/v1/assets/{id}/restore` | Make an earlier revision active (`revision_id`, `expected_version`, `reason`), audited; `409` if the asset moved on |
| GET | `/v1/revisions/{id}` | Revision with meta and report |
| POST | `/v1/revisions/{id}/select` | Pick concept `index` → conditioning revision |
| GET | `/v1/revisions/{id}/preview/{role}` | Mesh for the viewer (`source`, `lod0`..`lod2`) |
| GET | `/v1/revisions/{id}/texture/{role}`, `/image/{role}`, `/download/{role}` | Textures, images, GLB download |
| GET | `/v1/revisions/{id}/render` | PNG; `role`, `mode`, `size`, `yaw`, `pitch` |
| GET | `/v1/revisions/{id}/turntable`, `/uv-layout` | PNG sheets |
| GET | `/v1/revisions/{id}/checks` | The 19 checks and the verdict |
| GET | `/v1/revisions/{id}/materials` | Channel report |
| GET | `/v1/compare` | Silhouette difference PNG for two `rev:role` pairs |
| GET, POST | `/v1/jobs` | List; submit `{asset_id, stage, params, idempotency_key}` (202) |
| GET | `/v1/jobs/{id}` | Job with events |
| POST | `/v1/jobs/{id}/cancel` | Cancel |
| POST | `/v1/pipelines` | Dependent stages `{asset_id, stages: [...]}` (max 8) |
| POST | `/v1/reviews` | `{revision_id, decision, note, report_hash, override}` |
| GET, POST | `/v1/exports` | List; create `{revision_id}` (verified before it is stored) |
| GET | `/v1/exports/{id}`, `/bundle` | Export record and ZIP |
| GET | `/v1/models` | Profiles with readiness and blockers |
| GET, POST | `/v1/styles` | List; save `{name, body}` as a new version |
| GET | `/v1/events` | Server-sent events (`id:` is the cursor; `Last-Event-ID` resumes) |
| GET | `/v1/events/poll` | Same feed as JSON (`cursor`, `limit`) |
| GET | `/v1/ops/fsck`, `/v1/ops/gc`, `/v1/ops/doctor` | Integrity check, GC dry run, environment report |
| POST | `/v1/worker/claim` | Pull-mode worker claims the oldest remote job (`204` if none) |
| POST | `/v1/worker/jobs/{id}/heartbeat`, `/complete`, `/fail` | Lease-fenced worker calls |

## Example

```bash
TOKEN=...   # printed by `meshmind serve`
curl -s -X POST http://127.0.0.1:8765/v1/projects -H "X-MeshMind-Token: $TOKEN" \
     -H 'content-type: application/json' -d '{"name": "Dungeon props", "profile": "mobile-prop"}'
curl -s "http://127.0.0.1:8765/v1/revisions/<rev>/render?role=lod2&mode=normals&size=256" -o n.png
```
