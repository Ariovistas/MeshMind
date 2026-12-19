# Model registry and admission

A model profile says exactly what a model needs. MeshMind refuses a job for a model that is not ready **before**
the job is queued, and lists every reason. Nothing falls back silently to the CPU or to another model.

## Profiles

Built-in profiles live in `src/meshmind/models/`:

| Profile | Stage | Status here |
|---|---|---|
| `reference-procedural` | `image_to_3d` | Ready. Test-only stand-in, `ai_generated: false`. |
| `flux1-schnell` | `concept` | Blocked: licence review pending, revision and weights not pinned, no GPU, no worker. |
| `trellis2` | `image_to_3d` | Blocked for the same reasons; needs about 24 GB of VRAM. |

Operators add profiles to `<workspace>/models/*.json`; a workspace profile with the same id overrides a built-in
one. Required fields: `id`, `stage`, `model`, `model_revision`, `ai_generated`, `requires_gpu`, `min_vram_mb`,
`license_status`, `weights` (a list of `{path, sha256, bytes}`). See
[examples/models/local-trellis-test.json](../examples/models/local-trellis-test.json).

## Readiness checks

| Code | Meaning |
|---|---|
| `license.not_cleared` | `license_status` is not `cleared` with a review id |
| `model.unpinned` | `model_revision` is missing or `UNPINNED` |
| `weights.unpinned` | a weight has no SHA-256 |
| `weights.no_cache` / `weights.missing` / `weights.changed` | the cache directory (`MESHMIND_MODEL_CACHE`) is unset, a file is missing, or its digest differs |
| `gpu.none` / `gpu.insufficient_vram` | no CUDA GPU found by `nvidia-smi`, or not enough memory |
| `worker.not_configured` | no `MESHMIND_WORKER_URL` for a GPU profile |

`meshmind models` and the studio's System tab show these per profile. Device reservations
(`device_reservation` table) make sure two jobs do not claim the same GPU.
