# Evaluation

```bash
meshmind evaluate --out docs/charts --samples 1500          # about 70 s on a laptop
meshmind evaluate --props crate,barrel --samples 400 --out /tmp/eval
```

## Corpus

Twelve props built by code in `fixtures.py`, in three groups: rounded (`rock_a`, `rock_b`, `barrel`, `orb`),
angular (`crate`, `pedestal`, `chest`, `anvil`) and thin parts (`table`, `signpost`, `stool`, `fence`). Each is run at 50 %, 25 % and 10 % of its source triangle count by two methods:

- **qem-seamlock**: MeshMind's compiler. UV seams, material borders and non-manifold edges are locked.
- **cluster-baseline**: vertex clustering, the kind of naive decimation the plan compares against.

## Metrics

- **p95 / max surface distance**, both directions, as a fraction of the source bounding-box diagonal.
- **Worst-view silhouette IoU** over 12 orthographic cameras (1.0 means the same outline).
- **Topology preserved**: same closed/open/non-manifold class as the source.
- **Self-intersections found** in the result.
- **Seconds** per run.

A run that cannot reach the budget without breaking a locked seam is reported as *not reached*. It is not
counted in the medians, and the chart labels say how many props reached each budget.

## Results (the committed run)

| Method @ budget | Reached | Median p95 | Worst p95 | Median IoU | Topology kept |
|---|---|---|---|---|---|
| qem-seamlock @ 50 % | 11 / 12 | 0.00 % | 0.41 % | 0.997 | 11 / 11 |
| qem-seamlock @ 25 % | 11 / 12 | 0.00 % | 1.29 % | 0.993 | 11 / 11 |
| qem-seamlock @ 10 % | 1 / 12 | 1.78 % | 1.78 % | 0.933 | 1 / 1 |
| cluster-baseline @ 50 % | 12 / 12 | 0.66 % | 1.68 % | 0.956 | 7 / 12 |
| cluster-baseline @ 25 % | 12 / 12 | 1.38 % | 2.71 % | 0.909 | 7 / 12 |
| cluster-baseline @ 10 % | 12 / 12 | 3.57 % | 29.98 % | 0.782 | 5 / 12 |

Raw rows: [charts/evaluation-results.csv](charts/evaluation-results.csv).

## Reading it

The compiler is much more faithful whenever it reaches a budget, and it keeps topology every time. Its weakness
is aggressive budgets: with seams locked and no UV rebake, most props cannot go to 10 %. That is a deliberate
choice (refuse rather than smear textures), and rebaking is the next piece of work it points to.

Sampling uses a fixed seed, so a rerun on the same machine gives the same numbers.
