# Changelog

## 1.0.0 (2026-12-18)

Built out from the beta toward the full design plan.

### Added

- **Concepts and conditioning (C04, C05):** versioned prompt templates, 1 to 8 seeded candidates on a concept
  sheet, human selection, bounded image ingestion (sniffing, size caps, re-encode, metadata stripped), reference
  image upload with crop and padding.
- **Reconstruction (C06):** `reconstruct` from a conditioning revision through the reference adapter or a GPU
  worker; a pull-mode worker protocol (claim, heartbeat, complete, fail) fenced by lease tokens.
- **Model registry (C03):** model profiles for the reference adapter, FLUX.1-schnell and TRELLIS.2; readiness
  checks (licence, pinned revision, weight digests, GPU and VRAM, worker); admission before queueing; device
  reservations.
- **Self-intersection detection (C08):** bounded sweep-and-prune with exact tests, wired into the LOD gate.
- **Materials and styles (C12, C14):** channel reports, audited factor edits, built-in and saved versioned style
  presets, style variants as new revisions.
- **Quality checks (C16):** 19 named hard and advisory checks; review with a written override for unqualified
  revisions, recorded in the export manifest; export qualification in the verifier.
- **Engine checks (C17):** `engine-check` runs Blender/Godot scripts when installed and records per-export
  results.
- **Operations (C18):** `fsck`, GC with pins and a grace period, verified backup and restore.
- **Jobs (C07):** dependent pipelines, job list, event log with SSE and polling, audited "make active" restore.
- **Views:** software renderer modes (shaded, albedo, normals, UV checker, roughness, mask), turntables, UV
  layouts, LOD silhouette comparison.
- **Studio:** rewritten with projects and assets management, create tabs (concept, reference, procedural,
  import), concept picker, render modes, live jobs, and inspector tabs (report, checks, materials, views,
  history, system).
- **Evaluation:** `meshmind evaluate` over a 12-prop corpus against a clustering baseline, with CSV, JSON and
  charts.
- About 25 new CLI commands and 30 new API routes; demo grew from 7 to 12 sections.
- Dockerfile, compose file, Makefile, CI with lint, tests on 3.11 to 3.13, demo, evaluation, studio smoke test
  and a Docker job.
- Examples (showcase seed, style preset, operator model profile, reference image) and docs (architecture, API,
  worker protocol, model registry, evaluation, operations).
- Tests: 55 → 273.

### Changed

- `serve --host 0.0.0.0` is refused unless `--container` / `MESHMIND_CONTAINER=1`.
- The Host allow-list no longer accepts the test client's `testserver` name.
- Invalid JSON arguments to `material-edit` and `styles --file` now exit 2 instead of 5.
- Requires Python 3.11+. Ruff config added; the code base is lint-clean.

## 0.1.0b1 (beta)

- Bounded GLB 2.0 reader and writer, structural validator.
- Topology diagnostics (welded manifold check, winding, seams vs holes, UV coverage and overlap).
- Conservative repair: duplicate and degenerate faces, winding, outward orientation; never fills or deletes.
- Seam-locked QEM LODs gated by surface distance and 12-view silhouette IoU, with a naive baseline for comparison.
- Content-addressed store with immutable revisions; leased, fenced jobs with recovery.
- Reviewed, deterministic export bundles and an independent verifier.
- Procedural generator stand-in and a loopback worker protocol for real models.
- CLI, demo, and a local studio (FastAPI + WebGL).
