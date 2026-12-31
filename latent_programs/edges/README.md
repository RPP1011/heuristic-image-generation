# Which side of an edge belongs to a subject?

The [patch test](../reach/README.md) showed useful evidence just
outside existing boundaries. Adding this evidence to a two-way
graph cut **made the resulting outlines worse on all three sets**.
It pulled too much of the scene into the subject. The default
[editable generator](../pigments/STUDIO.md) keeps the earlier shapes.

[Compare three shapes offline](../run/edges/try.html) ·
[First six examples](../run/edges/native.png) ·
[Pair reversals](../run/edges/reversals.png) ·
[Protocol](PROTOCOL.md) · [Costs](../run/edges/ledger.json)

![First six inputs in frozen order under three rules](../run/edges/native.png)

## What changed

For a pair of neighboring cells, use the difference in signed evidence
to predict which side is inside the subject. Where the original mask
assigns both cells to the same side, this tests missed boundaries.
Only the evaluation step knows if the subject really ends there.
The graph allows both growth and contraction within four cells of the
original edge, retains one interior point, and penalizes a cut between
neighbors of similar color. Empty and full masks stay unchanged.

The same three COCO 2017 train panels contain 10,568 forecasts and
6,881 exact matches to evaluation masks. These are reused development
sets. The following numbers average within photos. Differences are in
percentage points with paired 95% intervals from 4,000 resamples.

| Panel | Forecasts / matches | Distance | Local | Exchanged | Same word | Same word minus local |
|---|---:|---:|---:|---:|---:|---:|
| [13](../run/edges/recurrence-scores.json) | 3,432 / 2,236 | 67.95% | 67.97% | 64.87% | 68.61% | +0.64 [0.10, 1.14] |
| [16](../run/edges/coherence-scores.json) | 3,601 / 2,360 | 68.92% | 68.71% | 65.44% | 69.25% | +0.54 [0.06, 1.00] |
| [14](../run/edges/extent-scores.json) | 3,535 / 2,285 | 68.63% | 68.05% | 65.67% | 68.52% | +0.48 [−0.03, 1.01] |

On panel 14 the improvement over local evidence is uncertain and
distance alone does slightly better. Even a correct direction on a
true crossing cannot say whether to draw a boundary there. Here is
intersection over union on all matches, including small objects.

| Panel | Original | Distance | Local | Exchanged | Same word | Change in rival wins |
|---|---:|---:|---:|---:|---:|---:|
| 13 | 35.34% | 35.22% | 34.92% | 33.42% | 33.86% | +2.37 pp |
| 16 | 36.11% | 35.85% | 35.70% | 34.01% | 34.52% | +2.26 pp |
| 14 | 34.19% | 34.07% | 33.91% | 32.39% | 33.13% | +1.94 pp |

The combined graph changed 3,413, 3,580 and 3,507 forecasts. Across
the sets it added 366,312 cells and removed 31,177. These are counts
on the full set of forecasts. Improvements on a conditional test
of direction did not transfer to the decision to change a region.

## Consequences in generation

The source calculation removes the query photo from its reference
pools. It changed 3,029 of 3,052 estimated regions. The three
contributors to each pose, their orientations and the shared
renderer stay fixed. The new outline changes registration, material
codes and the editable mesh. All 475 poses have three positive
contributors. In [379 evaluated poses](../run/edges/attribution.json)
the estimated share of material from the named object fell from
52.32% to 47.86%. The [earlier exclusion rule](../contrastive/README.md)
scored 53.25%. Rival material rose from 15.47% to 15.90% against
15.18% for exclusion. These traces use training photos retrospectively.

[All full images](../run/edges/images.zip) ·
[All region edits](../run/edges/edited.zip) ·
[Image hashes](../run/edges/manifest.json) ·
[Same photos and weights](../run/edges/base-sources.json) ·
[New words](../run/edges/lessons-sources.json)

| Frozen images | Sheets in order |
|---|---|
| 64 original subjects | [1049](../run/edges/singles-0.png) · [2671](../run/edges/singles-1.png) · [3943](../run/edges/singles-2.png) · [5821](../run/edges/singles-3.png) |
| 16 eight-example subjects | [Every lesson](../run/edges/lessons.png) |
| 100 pairs in both directions | [1](../run/edges/pairs-0.png) · [2](../run/edges/pairs-1.png) · [3](../run/edges/pairs-2.png) · [4](../run/edges/pairs-3.png) |

The [geometry checks](../run/edges/geometry.json) preserved all 100
reversals with only parent positions changing. All subjects remained
in frame, with severe overlap in four pair images. All 520
[region moves](../run/edges/edits.png) changed pixels within the
computed footprints only. The [manual example](../run/contrastive/manual.png)
uses the same decoder with explicitly supplied cells. This measures
edit locality. The regions have no verified physical identity.

The [nearest contributor](../run/edges/resemblance.json) after registration
has mean absolute RGB difference 28.78 averaged across words, with a
minimum of 9.87 in 8-bit units. Large recognizable fragments remain a
copying risk. The first hat still resembles a vehicle and the mouse
looks like a laptop. The bus is more legible but has blurred windows.
The pairs often float against a wash of color without contact shadows.
All [32 attempts](../run/edges/reference-results.json) at the published
reference scenes remain unsupported. The [DreamLite2 standard](../quality/PROTOCOL.md)
is unmet. No annotation was requested.

## Reproduce

Use Python 3.12 in `latent_programs/`. The first two commands below
after setup need no original photos. The browser test requires
Playwright and Chromium at `/usr/bin/chromium`.

```bash
python3 -m pip install -r seams/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest edges.test_edges
python3 -m edges.studio 'horse' 'bridge' 'boat left of cat' 'boat right of cat' --seed 23 --out outlines
```

Download the linked HTML and open it locally or open
`outlines/scenes.html`. For full regeneration use a separate copy
with the [earlier caches](../reach/README.md#reproduce) including
source maps from the boundary study. Run the forecast steps before
the mask evaluation. The final three commands build
the galleries, audit source resemblance and verify both editors.

```bash
python3 -m edges.propose
python3 -m edges.fit
python3 -m edges.score
python3 -m edges.render
python3 -m edges.edits
python3 -m edges.report
python3 -m edges.audit
python3 -m edges.check_browser
```

The [checksums](../run/edges/hashes.json) map each relative path
to the SHA-256 digest of its bytes. The extra Runpod cost was $0.
