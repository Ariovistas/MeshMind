# Plugging in a real generation model

The beta ships two generation adapters:

| Adapter | What it is | AI? |
|---|---|---|
| `procedural` | Seeded templates (crate, barrel, rock) with tint words from the brief. Runs everywhere. | No, and every revision says `ai_generated: false`. |
| `worker` | HTTP client for a self-hosted worker you run yourself. | Whatever the worker reports. |

The full plan runs FLUX.1-schnell (text to image) and TRELLIS.2 (image to 3D) on a 24 GB CUDA GPU. Those are
not bundled. Instead MeshMind speaks a small worker protocol, and `meshmind.reference_worker` implements it with
the procedural generator so the whole path can be tested on a laptop.

## Protocol

`POST {worker_url}/v1/generate` with JSON:

```json
{"brief": "a weathered wooden crate", "seed": 4, "image_png_b64": "<optional reference image>"}
```

Answer `200` with the GLB as the body (`Content-Type: model/gltf-binary`) and these headers:

| Header | Meaning |
|---|---|
| `X-MeshMind-Model` | model name, for example `trellis.2` |
| `X-MeshMind-Model-Revision` | exact weights revision or commit |
| `X-MeshMind-AI-Generated` | `true` or `false`. Missing means `true`. |

MeshMind treats the reply as untrusted: it goes through the same bounded GLB reader as an upload, gets
re-validated before the revision commits, and the model name, revision, seed and brief go into the recipe
and into every export manifest.

Workers must be on loopback or a private network. To call anything else, set
`MESHMIND_ALLOW_REMOTE_WORKER=1` on purpose.

## Wiring TRELLIS.2 (outline)

1. On a CUDA machine, install TRELLIS.2 and FLUX.1-schnell from their own repositories and accept their licences.
2. Copy `src/meshmind/reference_worker.py` and replace `_generate(body)`:
   - if `image_png_b64` is missing, render a reference image from `brief` with FLUX.1-schnell and `seed`;
   - run TRELLIS.2 on the image and export its mesh as GLB 2.0 core (no Draco or meshopt extensions, which
     the beta reader refuses);
   - set `X-MeshMind-Model` / `-Model-Revision` / `-AI-Generated: true`.
3. Run it bound to `127.0.0.1` (or a private address) and point MeshMind at it:

```bash
meshmind generate "a weathered wooden crate" --adapter worker --worker-url http://127.0.0.1:8790
```

The generated revision then goes through the same repair, LOD, review and export gates as any import.
