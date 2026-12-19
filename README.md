# MeshMind

![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white) ![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![Tests: 273](https://img.shields.io/badge/tests-273-brightgreen) ![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)

**A local-first studio that takes a 3D prop from a brief to game-ready, quality-checked LODs, and proves every step.**

MeshMind takes a static prop (a concept you pick, a reference image, a `.glb` you made, or a generator's output),
checks it the way an engine would, repairs only what is safe to repair, builds LOD0/1/2 under a triangle budget,
and refuses any LOD whose shape or UVs drifted too far. A human approves the exact quality report, and the result
leaves as a deterministic bundle that an independent verifier re-checks byte for byte.

![MeshMind studio: an approved treasure chest at LOD2 in wireframe, with the LOD report](docs/screenshots/studio-lod2-wireframe.png)

It implements the *MeshMind design plan* on a laptop: no GPU, no cloud, no API keys. The
parts that need a 24 GB GPU (FLUX.1-schnell, TRELLIS.2) are **not faked**: they sit behind a model registry that
refuses them until their weights, licence and hardware are real, and behind a worker protocol you can plug a GPU
box into. Until then a clearly labelled procedural stand-in drives the same pipeline. See
[What is real and what is a stand-in](#what-is-real-and-what-is-a-stand-in).

## Contents

- [Quick start](#quick-start)
- [What it does](#what-it-does)
- [Architecture](#architecture)
- [The studio](#the-studio)
- [Measured quality](#measured-quality)
- [The demo](#the-demo)
- [CLI](#cli) and [HTTP API](#http-api)
- [Docker](#docker)
- [What is real and what is a stand-in](#what-is-real-and-what-is-a-stand-in)
- [Docs](#docs)

## Quick start

Needs Python 3.11+. Nothing else.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

meshmind demo                       # every stage end to end, about 30 s; writes demo-output/
python examples/seed_showcase.py showcase-ws
meshmind --workspace showcase-ws serve     # studio at http://127.0.0.1:8765/
```

Or `make install demo showcase`. Checks: `ruff check .` and `pytest -q` (273 tests, about 2.5 minutes).

## What it does

Each row is a capability from the plan, with what runs here.

| Plan | Capability | In this repository |
|---|---|---|
| C01 | Workspace and asset versions | Projects, assets, immutable revisions (SQLite triggers refuse edits), a revision graph, and an audited "make active" restore. |
| C02 | Safe ingestion | Bounded GLB 2.0 reader (size, depth, accessor and texture caps; no extensions or external URIs). Images are sniffed, size-capped, re-encoded and stripped of metadata. |
| C03 | Model registry and admission | Model profiles (`models/*.json`) with pinned revision, weight digests, licence review, VRAM and worker. A job for a blocked model is refused **before** it is queued, with every reason listed. |
| C04 | Prompt and concepts | Versioned prompt template, 1 to 8 seeded candidates on a sheet, style suffixes. Stand-in renderer, labelled `ai_generated: false`. |
| C05 | Conditioning and selection | The human picks a concept (or uploads a reference); it becomes a bounded, cropped, padded conditioning image. |
| C06 | Image-to-3D | `reconstruct` from a conditioning revision, through the reference adapter or a GPU worker (push or pull mode). |
| C07 | Durable jobs | Leases, fencing tokens, heartbeats, recovery (`LOST → QUEUED`), dependent pipelines, cancel, idempotency keys, an event log with SSE. A stale attempt can never publish. |
| C08 | Geometry diagnostics | Welds positions so UV seams are not mistaken for holes; closed/open/non-manifold, winding, components, volume, UV coverage and overlap, and bounded **self-intersection** detection (sweep-and-prune plus exact triangle tests; near-contact is reported as unknown, not guessed). |
| C09 | Conservative repair | Duplicate and zero-area faces, winding, outward orientation. Never fills holes or deletes parts; rejects itself if the area moves by more than 0.1 %. |
| C10 | Budgeted LODs | Seam-locked quadric-error decimation, several candidates per level, gated by p95 surface distance, 12-view silhouette IoU, UV limits and "no new self-intersections". A naive clustering baseline is run and reported for comparison. |
| C11 | UV analysis | Coverage, overlap and a UV layout view per LOD. Rebaking is not built (see below). |
| C12 | PBR materials | Per-channel report (base colour, roughness, metallic, normal, occlusion) and audited factor edits that never touch textures. |
| C13 | Viewport | WebGL viewer: orbit, zoom, wireframe, shaded/albedo/normals/UV-checker modes, LOD switch, turntable and LOD silhouette comparisons. |
| C14 | Styles and variants | Built-in and saved style presets (versioned, immutable), style variants as new revisions, side-by-side renders. |
| C15 | Export | Deterministic ZIP (fixed timestamps, sorted entries): GLBs, quality report, manifest with provenance. Verified before it is stored. |
| C16 | Quality checks and review | 19 named checks (hard and advisory) decide "qualified". Approval is bound to the exact report hash; approving an unqualified revision needs a written override that is recorded in the manifest. |
| C17 | Engine import | `engine-check` runs Blender and Godot import scripts when they are installed and records the result per export; otherwise it says `not_run`, never "passed". |
| C18 | Security and recovery | Loopback-only studio, Host/Origin checks, per-process token, CSP; `fsck`, GC with pins, verified backup and restore. |

## Architecture

```mermaid
flowchart LR
  subgraph Inputs
    B[Brief] --> C[Concepts<br/>C04]
    R[Reference image] --> K
    G[GLB import] --> V
  end
  C -->|human picks one| K[Conditioning<br/>C05]
  K --> A{Model registry<br/>admission C03}
  A -->|ready| X[Reconstruct<br/>C06]
  A -->|blocked| N[Refused before<br/>queueing, with reasons]
  X -->|local adapter or<br/>GPU worker| V[Bounded reader<br/>+ diagnostics C08]
  V --> P[Repair C09]
  P --> S[Style variant /<br/>material edit C12 C14]
  S --> L[LOD compiler C10<br/>distance · IoU · UV · intersections]
  L --> Q[19 quality checks C16]
  Q --> H[Human review<br/>bound to report hash]
  H --> E[Deterministic export C15]
  E --> F[Independent verifier]
  E -.-> EN[Engine import<br/>checks C17]
```

```mermaid
flowchart TB
  UI[Studio<br/>vanilla JS + WebGL] -->|token on writes| API[FastAPI<br/>/v1, SSE events]
  CLI[meshmind CLI<br/>exit codes 0/2/3/4/5] --> SVC
  API --> SVC[service.py<br/>stages + gates]
  SVC --> JOBS[jobs.py<br/>lease · fence · recover]
  SVC --> STORE[store.py<br/>CAS blobs + SQLite WAL]
  SVC --> GEO[glb · diagnostics · repair<br/>decimate · metrics · intersect · lod]
  SVC --> VIEW[render · images · materials<br/>styles · concepts · checks]
  W[GPU worker<br/>your machine] -->|claim / heartbeat /<br/>complete with lease token| API
  SVC -->|push mode| W
```

Everything is plain Python (NumPy and Pillow for geometry and images, FastAPI for HTTP). The studio is four small
vanilla JS files with no build step, served under a strict CSP. More in [docs/architecture.md](docs/architecture.md).

## The studio

`meshmind serve` opens a single-user studio on `127.0.0.1:8765`.

| | |
|---|---|
| ![Concept picker for an anvil asset](docs/screenshots/studio-concepts.png) | ![Quality checks: qualified for export, hard and advisory checks](docs/screenshots/studio-checks.png) |
| **Concepts.** Four seeded candidates; pick one and it is conditioned and reconstructed. | **Checks.** 19 named checks, split into hard (block export) and advisory. |
| ![Views tab: turntable, render modes and UV layout](docs/screenshots/studio-views.png) | ![History tab: revision graph, active pointer history, exports](docs/screenshots/studio-history.png) |
| **Views.** Turntable, shaded/normals/UV/roughness renders, UV layout, LOD silhouette diffs. | **History.** Revision graph, audited restores, exports with download links. |
| ![Report tab with LOD table, baseline result and preview sheet](docs/screenshots/studio-report.png) | ![System tab: model profiles with blockers, styles, doctor](docs/screenshots/studio-system.png) |
| **Report.** LOD table, why the naive baseline was rejected, source diagnostics, review. | **System.** Model profiles and why they are blocked, styles, doctor, fsck and GC. |

Jobs update live over server-sent events (with a polling fallback). Approving an unqualified revision opens an
override dialog that needs a written reason. The screenshots come from `examples/seed_showcase.py`.

## Measured quality

`meshmind evaluate` runs the LOD compiler and the naive baseline over a 12-prop corpus (a crate, a barrel, two rocks,
a chest, a pedestal, an orb, an anvil, a table, a stool, a signpost and a fence) at 50 %, 25 % and 10 % of the source triangles, and writes
[a CSV](docs/charts/evaluation-results.csv), JSON and these charts.

![Median p95 surface distance by triangle budget](docs/charts/p95_by_budget.png)

![Worst-view silhouette IoU per prop at 25 % of source triangles](docs/charts/iou_by_prop_25.png)

What the numbers say, honestly:

- At 50 % and 25 %, the seam-locked compiler reaches the budget on 11 of 12 props with a median p95 distance of
  0.00 % of the bounding-box diagonal and a median worst-view IoU above 0.99. The baseline always reaches the
  budget but drifts more (median p95 0.66 % and 1.38 %) and breaks topology on 5 of 12 props.
- At 10 %, the compiler reaches the budget on **only 1 of 12** props. It refuses to collapse locked UV seams and
  borders, and says "not reached" rather than shipping a smeared texture. Getting there needs UV rebaking, which
  is not built yet. The 10 % bar in the chart is that single prop.
- The stool never reaches any budget for the same reason.

Details in [docs/evaluation.md](docs/evaluation.md).

## The demo

`meshmind demo` runs twelve sections on fixtures and stand-ins and writes GLBs, PNGs, a verified bundle, a
backup and `summary.json` to `demo-output/`. Abridged output:

```text
== 4. LOD compiler (profile mobile-prop, 800 samples per direction)
  lod0:  6912 triangles (budget  8000)  p95 distance 0.0000 D  worst silhouette IoU 1.000  [pass]
  lod1:  1350 triangles (budget  1500)  p95 distance 0.0000 D  worst silhouette IoU 0.996  [pass]
  lod2:   750 triangles (budget   750)  p95 distance 0.0039 D  worst silhouette IoU 0.996  [pass]
  naive clustering baseline at LOD1 budget: 1452 triangles, p95 0.0090 D, IoU 0.958 -> REJECTED: UV overlap rose to 96.3%.

== 5. Review, export and independent verification
  export before approval -> refused (export.not_approved)
  demo-output/asymmetric_crate_meshmind_bundle.zip: 27/27 checks passed -> VERIFIED
  one flipped byte in the bundle -> FAILED, as it should

== 7. Concept -> select -> reconstruct (reference adapter: procedural, not AI)
  concept job SUCCEEDED: 4 candidates, sheet -> demo-output/concept_sheet.png
  picked candidate 3 -> conditioning revision rev_3b933fd7b873 (bounded, re-encoded, metadata stripped)
  reconstruct SUCCEEDED: 3456 triangles, ai_generated=False

== 8. Model registry: admission happens before a job is queued
  reconstruct with trellis2 -> refused (admission.blocked); 5 blockers, e.g. 'License review is 'review-pending'.'

== 9. Dependent pipeline, quality checks, and an audited override
  chest LODs: 16 checks pass, 1 fail, 2 unknown (engine imports not run here) -> QUALIFIED
  intersecting shells LODs: hard blockers source.self_intersections, lods.self_intersections
  plain approve -> refused (review.unqualified)
  approve with a written override -> export exp_36d33a84ec2b, manifest says qualification=override, verification OK

== 10. Pull-mode GPU worker protocol (claim, lease, fenced complete)
  job queued for a remote worker -> claimed (attempt 1) -> SUCCEEDED; the GLB was re-validated before commit
  replaying the same completion -> refused (job.stale_attempt)

== 11. Operations: integrity check, backup, verified restore
  fsck: OK (48 blobs re-hashed)
  backup 49 files -> verify OK -> restore fsck OK
```

`D` is the source's bounding-box diagonal: `p95 0.0039 D` means 95 % of sampled surface points are within 0.39 %
of the prop's size from the original. The naive baseline is there on purpose: it hits the budget and keeps the
silhouette, but welds across UV seams so the texture would smear. MeshMind's gate catches that.

![Concept sheet from the demo: four seeded stand-in candidates](docs/screenshots/concept-sheet.png)

## CLI

Every command takes `--json`. Exit codes follow the plan: `0` ok, `2` invalid input, `3` quality gate failed,
`4` worker or model unavailable, `5` internal error.

```bash
# Concept to approved export
meshmind concept "an iron-bound treasure chest" --seeds 11 12 13 14 --out sheet.png
meshmind select <concept-revision> 2                    # -> conditioning revision
meshmind reconstruct <conditioning-revision>            # reference adapter; --model trellis2 is refused until ready
meshmind variant <revision> builtin:weathered
meshmind material-edit <revision> '{"chest": {"roughness_factor": 0.7}}'
meshmind pipeline --revision <revision> --repair --profile mobile-prop
meshmind checks <lod-revision>                          # exit 3 if a hard check fails
meshmind review <lod-revision> --approve --note "lid reads well at 10 m"
meshmind export <lod-revision> --out exports/
meshmind verify exports/<bundle>.zip
meshmind engine-check exports/<bundle>.zip --export-id <id>

# Other inputs
meshmind import my_prop.glb --rights owned --target-size 1.2 --pivot bottom
meshmind reference examples/reference-rock.png --brief "a mossy boulder"
meshmind fixture crate
meshmind generate "a weathered red crate" --seed 4      # procedural stand-in, not AI

# Views
meshmind render <rev> --role lod2 --mode normals --out n.png
meshmind turntable <rev> --frames 8 --out t.png
meshmind uv-layout <rev> --out uv.png
meshmind compare <rev>:lod0 <rev>:lod2 --out diff.png

# Registry, styles, jobs
meshmind models                                         # readiness and blockers per profile
meshmind styles --save moss-stone --file examples/styles/moss-stone.json
meshmind jobs --limit 20
meshmind events --cursor 0
meshmind restore-revision <rev> --reason "back to the clean variant"

# Operations
meshmind doctor
meshmind fsck
meshmind gc
meshmind backup ws.zip && meshmind verify-backup ws.zip && meshmind restore ws.zip restored-ws
meshmind evaluate --out docs/charts
```

## HTTP API

Read endpoints need no token. Every write needs the per-process `X-MeshMind-Token` that the studio page embeds.
Worker endpoints need `X-MeshMind-Worker-Token` (set `MESHMIND_WORKER_TOKEN`). Requests whose Host header is not
loopback are refused. Errors are `{"code", "safe_message", "correlation_id"}`. Full list in
[docs/api.md](docs/api.md).

```text
GET  /v1/health | /v1/projects | /v1/assets | /v1/jobs | /v1/models | /v1/styles | /v1/exports
POST /v1/projects | /v1/assets | /v1/assets/{id}/import | /v1/assets/{id}/reference
POST /v1/jobs | /v1/pipelines | /v1/reviews | /v1/exports | /v1/styles
GET  /v1/revisions/{id}[/checks|/materials|/render|/turntable|/uv-layout|/preview/{role}|/download/{role}]
GET  /v1/events (SSE) | /v1/events/poll | /v1/ops/fsck | /v1/ops/gc | /v1/ops/doctor
POST /v1/worker/claim | /v1/worker/jobs/{id}/heartbeat | /complete | /fail
```

## Docker

```bash
docker compose up --build              # studio on http://localhost:8765/
docker compose run --rm seed           # optional: load the showcase project into the volume
```

The image runs as a non-root user with the workspace on a volume. Inside the container the studio binds
`0.0.0.0` (allowed only when `MESHMIND_CONTAINER=1`), and compose publishes it on `127.0.0.1` only. The Host
check still refuses anything not addressed to localhost, so do not put it behind a public proxy.

## What is real and what is a stand-in

| Area | Real here | Stand-in or not built |
|---|---|---|
| Concepts and image-to-3D | Prompt templates, seeds, selection, conditioning, registry admission, both worker protocols | Images and meshes come from the procedural generator, labelled `ai_generated: false`. FLUX.1-schnell and TRELLIS.2 profiles exist but stay **blocked** (no pinned weights, licence review pending, no GPU). |
| Geometry | Reader, diagnostics, self-intersection detection, repair, QEM LODs, metrics, gates | Sampling defaults to 2k points per direction (plan: 50k); `--samples` raises it. |
| UVs and materials | Coverage, overlap, layout view, factor edits | No UV rebake, so very aggressive budgets are refused rather than rebaked. No texture painting. |
| Engine import | Blender and Godot scripts plus recording per export | Neither was installed where this was built, so every bundle here says `not_run`. |
| Studio | Vanilla JS + WebGL, SSE | The plan's React/Three.js studio. Checked in Chromium (Qt WebEngine) only. |
| Export | Deterministic, verified, review-bound | Provenance is not signed. |

## Docs

- [docs/architecture.md](docs/architecture.md): modules, data model, job state machine, invariants
- [docs/api.md](docs/api.md): every endpoint, auth, errors, events
- [docs/worker-protocol.md](docs/worker-protocol.md): push and pull GPU workers
- [docs/real-model-worker.md](docs/real-model-worker.md): wiring FLUX.1-schnell and TRELLIS.2 on your own GPU
- [docs/model-registry.md](docs/model-registry.md): profiles, readiness and admission
- [docs/evaluation.md](docs/evaluation.md): corpus, metrics and how to read the charts
- [docs/operations.md](docs/operations.md): fsck, GC, backup and restore
- [CHANGELOG.md](CHANGELOG.md) and [SECURITY.md](SECURITY.md)

## Data and licence

Every mesh, texture and image in this repository is generated by code in `fixtures.py`, `generate.py` and
`render.py`. No third-party assets, models or datasets are included, and every token in tests and examples is a
made-up test value.

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).

---

Part of [my software portfolio](https://ariovistas.github.io): projects across AI, security, cloud, DevOps, backend and web.
