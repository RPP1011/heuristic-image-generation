# What drove this split?

[Giraffe comparison](GIRAFFE.md) · [What the embedding actually contains](../SLOTS.md)

This first hierarchical planner improves **local prediction** at both scales. It still fails to draw recognizable subjects reliably. The most informative failure is exact. Reversing a left/right relation or swapping which noun owns a color leaves every split unchanged. The caption model discards word order.

![Controlled examples generated on one grid](probe.png)

The [four diagnostic pairs](../run/plan_probes.json) use the same seed and layout within a row. In the first row, the earlier sampler produced the same image twice. Keeping the words active now changes 105 of 320 split IDs. Neither image clearly shows the requested animals. The change in the last row is also insufficient evidence of counting. All examples are development probes, with no official benchmark score.

## Inspect a decision

From `latent_programs/` use Python, NumPy, SciPy and Pillow. The checked-in weights suffice. This runs without photos, masks, object banks or external services.

```sh
python -m planning.trace "A horse standing in a grassy field" --seed 2 --pixel 64 64 --level 8
```

Open `cache/planning/example/`. The file `trace.json` follows the selected pixel from word-level layout evidence through both splits, the final RGB5 code, brightness pattern and gain to the rendered pixel. `program.json` can be replayed directly with `Planner().replay(program)`. Compare `sample.png`, `fixed.png` and `resampled.png`. The second changes one split while freezing every other choice. The third forces the same split and lets dependent choices update with the same random draws.

In [the recorded trace](../run/plan_example.json), the 8 × 8 decision at row 4, column 4 chose split 45 (68.91%) over 24 (17.08%). The numerical contributions below are weighted differences in log scores. Each positive term favors 45. The sum gives the natural log of the probability ratio, with the other 126 options cancelling from the ratio.

| Evidence | Contribution |
|---|---:|
| Local color decision tree | +1.012 |
| Parent production | −0.359 |
| Neighbor rules | +0.847 |
| Prompt words | −0.105 |
| Total | +1.395 |

The sampled interval was [0.28567, 0.97480), containing draw 0.89224. The finer split chose a less probable option, 58 at 5.16%, because draw 0.61482 fell in its interval. This is an important distinction between the evidence and the random choice. The final pixel used RGB5 (16, 16, 11), pattern 218 and gain 3, yielding (129, 129, 88). Forcing split 24 changed 14 of 1,024 grid cells with other choices fixed and 154 with downstream resampling. Counts include pattern and gain changes.

For an offline interactive version, run the following. These scripts recreate the examples and analysis, overwriting their recorded reports. Open `cache/planning/inspector.html`. Example 25 starts on the decision above. Click a square, switch scales and preview the strongest alternative. The viewer exposes the decision path, training support, contributions by word and the sampled interval for 11,520 decisions. A checked box switches the text-off comparison to local maximal coupling.

```sh
export OPENBLAS_NUM_THREADS=1
python -m planning.report
python -m planning.coupled
python -m planning.paired_view
python -m planning.probe
```

## What is learned

The [previous sampler](../continuum/README.md) uses words to select a global 8 × 8 layout. We keep that sampler's 128 signed four-child color offsets at each scale. Each choice updates one shared grid. There is no per-object paste step. The fixed subdivision pattern is supplied. Learned roles here describe local visual variations. The model has yet to discover an object hierarchy or physical attachments.

- **Local color.** The existing tree predicts a distribution over 128 splits from coarse colors and completed boundaries. Its log probabilities form the first score.
- **Parent.** [Grammar](grammar.py) counts productions indexed by parent ID and child quadrant, backing off to parent frequency and borrowing six contrast bands from the other scale. An additional ancestor contrast band enters the fine decision. A 4 × 4 summary of the layout uses the 8-scale dictionary. At generation the fine level conditions on the actual earlier sampled split IDs.
- **Neighbors.** [Roles](roles.py) group the offsets at each scale into eleven types by amplitude-compressed k-means. Inspectable counts link north, west and the two preceding positions on each axis to the next split. Pair rules adjust for evidence already provided by simpler rules. Only completed diagonals are visible.
- **Prompt.** [Intent](intent.py) estimates word associations with eight contrast bands in sixteen coarse spatial bins and specific split IDs within bands. Histograms back off toward broader statistics. Contributions are quantized in steps of 1/64 nat. Caption terms contribute once per photo. The tables include a 4-scale summary for inspection. Generation applies word votes at 8 and 16, leaving the initial layout unchanged.

The [planner](model.py) combines the last three sources as weighted log probability ratios over their respective priors, then normalizes the four summed scores over split IDs. Its coefficients are fitted independently per scale. Cues can be redundant. A log contribution explains this decision under the fitted rule. To assess what information would be lost by removing a rule, we also recalibrate the remaining weights and score held-out choices.

## Prediction and costs

We kept the established photo-ID split. Of 17,837 fitting images, 16,037 trained the three additional models and 1,800 calibrated their weights and each ablation. The frozen original dictionary and tree were trained earlier on the larger fitting partition, which includes the calibration subset. The 1,942 held-out photos participated only in assessment of this fit. This development set has been used in earlier studies. No perceptual duplicate filtering was done.

The [evaluation](evaluate.py) samples 8 locations per calibration photo per scale, and 24 per held-out photo per scale, without replacement. Each held-out comparison covers 46,608 decisions per scale. We supply actual earlier cells and all available joined captions during prediction. During free generation the model sees its own earlier choices and typically just one sentence. Bits measure negative log probability of the nearest frozen offset. They exclude the layout, pixel residuals and the final brightness stream.

| Mean bits per split ↓ | 8 → 16 | 16 → 32 |
|---|---:|---:|
| Frozen baseline | 5.539 | 5.341 |
| Recalibrated local tree | 5.523 | 5.323 |
| All four sources | **5.246** | **5.002** |
| Remove parent and recalibrate | 5.339 | 5.094 |
| Remove neighbors and recalibrate | 5.394 | 5.185 |
| Remove words and recalibrate | 5.259 | 5.011 |
| Rotate captions across photos, frozen weights | 5.276 | 5.019 |

[Coefficients, sizes and paired intervals](../run/plan_eval.json) · [Per-photo scores and locations](../run/plan_scores.npz) · [All seeded draws](../run/plan_draws.jsonl)

Relative to the recalibrated tree, the improvement was 0.277 [0.267, 0.288] and 0.321 [0.309, 0.333] bits per split using 2,000 paired photo bootstrap resamples. The estimated sum is 99.83 bits per grid. Removing text alone cost only 3.06 bits per grid after recalibration. Effects are conditional and do not add. The three new checkpoints cost 1,614,027 bytes. At the observed rate, an idealized stream would take about 129,349 grids to cover those weights alone. This pilot does not demonstrate net compression on the current corpus.

### Why a changed picture can be misleading

We compared 12 prompts and three seeds. All variants share layout and per-location random draws. The base uses the previous color-split predictor with per-location detail sampling for fair matching. The original report grouped random draws by texture context, so its exact PNGs can differ. Text-off disables word scores after layout selection while keeping the other weights fixed.

| Sampling comparison | Change only the current decision | Allow changes to propagate |
|---|---:|---:|
| Same uniform draw in ID order | 27.97% | 75.32% |
| Locally maximal coupling | 5.47% | 20.67% |

Small probability changes can move many intervals when IDs are ordered arbitrarily. The mean total variation between the two local distributions was 5.76%. [Maximal coupling](coupled.py) keeps a sampled ID with probability min(1, qᵢ / pᵢ), then draws from the positive excess of the revised distribution if needed. Each step preserves its target law and minimizes the immediate mismatch probability given the two contexts. This does not guarantee minimum differences over a complete trajectory. [Coupled results](../run/plan_coupled.json) provide the second comparison. A divergent trajectory alone does not establish better adherence to words.

## Refit on Runpod

Use Python 3.11 in `latent_programs/` with the checked-in dictionary and `run/continuum.npz`. The three fit commands may run concurrently after the data step. Rendering and tests here used Python 3.12, NumPy 2.3.5, SciPy 1.17 and Pillow 13.0 with DejaVu Sans. Changing libraries can change individual draws.

```sh
export OPENBLAS_NUM_THREADS=1
python -m pip install numpy==1.26.4 scipy==1.15.3 Pillow==11.3.0 pyarrow==15.0.2 requests==2.32.5
python -m regions.sources
python -m scenery.extract
python -m planning.data
python -m planning.data grammar
python -m planning.data roles
python -m planning.data intent
python -m planning.evaluate
python -m unittest discover
```

[Grammar weights](../run/plan_grammar.npz) · [Neighbor weights](../run/plan_roles.npz) · [Caption weights](../run/plan_intent.npz). COCO 2017 annotations © COCO Consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We grouped captions by ID and derived term counts. See [source and photo terms](../regions/DATA.md). Training uses license metadata, image codes and caption words. It uses no category labels, masks, boxes or deep networks. Shared earlier layout training is documented in the [original study](../README.md).

Runpod worker `ghcemlipt5oaxz`, eight CPU5c vCPUs at $0.28/hour, 02:40:04 to confirmed EXITED by 02:43:31 UTC on 2026-12-31. The estimate including downloads is $0.0161. The per-pod billing query returned no records at verification. Actual charges are unconfirmed.

## Next test

Carry separate occurrence IDs and ordered relations through the hierarchy. Estimate which coarse groups each occurrence predicts and use that evidence in finer splits. At the same seed and layout, reverse the relation or swap the color assignment and check whether the appropriate spatial evidence moves while unrelated areas remain stable. Compare to a shuffled assignment at the same storage cost. If the model only changes overall texture, reject the proposed binding rule.
