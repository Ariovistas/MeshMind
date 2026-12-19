"""Seed a workspace with a small, realistic project for the studio screenshots.

    python examples/seed_showcase.py showcase-ws
    meshmind --workspace showcase-ws serve

Everything is local and procedural: the "concepts" and the "reconstruction" come from the built-in
reference-procedural model, not from an AI model.
"""
from __future__ import annotations

import sys

from meshmind import service
from meshmind.store import Workspace


def _run(ws: Workspace, aid: str, stage: str, params: dict) -> str:
    job = service.submit_and_run(ws, aid, stage, params)
    if job["state"] != "SUCCEEDED":
        raise SystemExit(f"{stage} failed: {job.get('error')}")
    return job["result_revision"]


def seed(root: str) -> Workspace:
    ws = Workspace.open(root)
    pid = ws.create_project("Dungeon props", "mobile-prop")

    chest = service.create_asset(ws, pid, "Treasure chest")
    concept = _run(ws, chest, "concept", {"brief": "an iron-bound treasure chest", "seeds": [11, 12, 13, 14]})
    cond = service.select_concept(ws, concept, 2, size=512)
    rec = _run(ws, chest, "reconstruct", {"parent_revision": cond})
    var = _run(ws, chest, "style_variant", {"parent_revision": rec, "style": "builtin:weathered"})
    jobs = service.pipeline(ws, chest, [{"stage": "optimize", "params": {"parent_revision": var, "profile": "mobile-prop",
                                                                         "samples": 800}}])
    lod = jobs[-1]["result_revision"]
    service.review(ws, lod, "approve", note="Reads well at 10 m; LOD2 keeps the lid silhouette.")
    service.export(ws, lod)

    anvil = service.create_asset(ws, pid, "Anvil")
    _run(ws, anvil, "concept", {"brief": "a blacksmith anvil on a stump", "seeds": [3, 4, 5, 6]})

    crate = service.create_asset(ws, pid, "Supply crate (mirrored)")
    service.add_fixture(ws, crate, "mirrored_crate")
    return ws


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "showcase-ws"
    seed(root)
    print(f"Seeded {root}. Run: meshmind --workspace {root} serve")
