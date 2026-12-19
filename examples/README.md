# Examples

| File | What it is | Try it |
|---|---|---|
| `seed_showcase.py` | Seeds a workspace with the "Dungeon props" project used for the screenshots (chest: concept → reconstruct → weathered → LODs → approved export; anvil concepts; a mirrored crate). | `python examples/seed_showcase.py showcase-ws && meshmind --workspace showcase-ws serve` |
| `styles/moss-stone.json` | A style preset. Saving it again creates version 2; old versions stay immutable. | `meshmind styles --save moss-stone --file examples/styles/moss-stone.json` |
| `models/local-trellis-test.json` | An operator model profile. It stays **blocked** (no pinned revision, no digests, licence review pending), which is the point: admission refuses it before a job is queued. | copy to `<workspace>/models/`, then `meshmind models` |
| `reference-rock.png` | A reference image rendered locally from the rock fixture (no third-party art). | `meshmind reference examples/reference-rock.png --brief "a mossy boulder"` |

Everything here is made up for testing. There are no real model digests, tokens or keys.
