# Learning where surface details belong

**The regional model predicts missing texture more accurately than whole-view matching. It fails to improve recognition.** A contour can tell us where a source has coverage while leaving the location of a face or a wheel ambiguous. The scene comparison shows the cost of that ambiguity.

![Five first-seed comparisons including a cat and a backpack, a bicycle and a fire hydrant, and a clock below a couch](scenes.jpg)

## Try it

From a checkout of `experiment/contour-grammar` run

```sh
cd scenes/grammar
python build.py
```

Open **grammar_studio.html** locally. This needs only Python's standard library and a browser. **grammar_study.html** adds the original views and 768 recorded previews. The two files work offline. [Reproduction instructions](reproduce.md) include the CLI, refit, external evaluation and PNG tests.

Start with the cat and backpack. Switch between *Nearest whole view* and *Learned regions*. The 4 × 4 grid shows the three possible sources before deformation. Hover to see translations and local costs. Change cohesion to control how much adjacent regions favor a shared source. Change the finest scale to see which detail the pattern library contributes. The JSON export records the scene graph, selected outline, parents, local assignments, offsets and credits.

For the first prompt and seed 859789755 the cat uses 86 occupied cells from `obj46838` and 9 from `obj46920`. The backpack uses 108 from `obj1414935`. These are coarse regions of learned surface programs. Blending, rendering and deformation affect final pixels.

## 1024 × 1024 comparison

Each method gets the same [64 prompts](prompts.json) and two seeds per prompt. Sixteen object pairs have two opposite directions with common seeds. The other 32 prompts are random COCO validation captions from distinct images. [The sampler](prompts.py) excludes normalized training captions and prior texts from twelve studies, plus previous recorded image IDs for the random draws. These checks cannot exclude overlap with SANA pretraining or similar prompt templates. This small study covers a restricted vocabulary. It does not establish parity on open-ended text.

| Method | Objects /128 | Ordered /64 | Both directions /32 | Natural retrieval /64 | Alignment | Aesthetic | Natural seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original views | 66 | 16 | 5 | 30 | 0.252 | 5.50 | 0.091 |
| Nearest whole | 64 | 12 | 6 | 31 | 0.251 | 5.47 | 0.080 |
| Independent regions | 68 | 11 | 3 | 30 | 0.250 | 5.40 | 0.078 |
| Hand cost + neighbors | 61 | 9 | 3 | 30 | 0.250 | 5.45 | 0.079 |
| Learned + neighbors | 68 | 13 | 5 | 29 | 0.249 | 5.43 | 0.078 |
| SANA-Sprint | 124 | 50 | 18 | 60 | 0.332 | 6.67 | 0.090 |

Object counts use the highest scoring detection of each expected category at confidence ≥0.5 with Faster R-CNN ResNet50 FPN v2. Order requires both detections and the correct center ordering. Both directions requires success after reversing the prompt as well. OpenCLIP ViT-B/32 ranks each image's caption against all 64 texts. Alignment is mean image-text cosine over both suites. Aesthetic is the LAION linear score on those embeddings. Seed distance is mean 1 − cosine between two image embeddings per natural prompt. These automated proxies can penalize stylized images, miss visual errors and reward unrelated variation. No blinded human ratings were collected. The external judges and one-step bfloat16 SANA-Sprint 1.6B reference run in separate processes. The generator and its training use no neural models.

All five heuristic variants put centers in the requested order in 64/64 cases. The learned renderer missed at least one detection in 51. Four natural images per heuristic method had no foreground object. Versus nearest, the learned model changed order accuracy by +1.6 percentage points (95% interval −9.4 to +12.5) and natural retrieval by −3.1 points (−9.4 to +3.1). Against SANA-Sprint the differences were −57.8 and −48.4 points. [Full results](report.json) use 10,000 paired bootstrap draws by noun pair or caption and include three thresholds.

**Axis diagnostic.** None of the 32 vertical images passed at 0.5, prompting a [separate test](axis.py). We switched axes, preserving nouns, setting words and seeds. The original vertical pairs also scored 0/32 horizontally. The original horizontal pairs scored 13/32 horizontally and 6/32 vertically. All 128 plans had the correct order. The specific objects and contexts matter, and a smaller layout effect remains. This diagnostic is exploratory and has no SANA arm.

## What was learned

1. [Generate examples](examples.js) by concealing one of three existing programs for each of 79 non-person classes. For each occupied region, compare proposed transfers from the other two using luminance and log amplitude at two detail scales. Normalize the training cost within each region.
2. [Fit](fit.py) 12 regression trees with depth at most six on 14 geometric features. In five-fold cross-validation, whole categories stay outside fitting. The two candidate sources still come from the target class. The largest shares of impurity reduction were uncovered target area (61%) and disagreement in distances to contour boundaries (16%). These are descriptive importances.
3. [Propose](rules.js) legal translations by 0 or ±2 cells along each axis on a 16 × 16 grid. Each of 16 regions chooses a source and translation. A 2 × 2 parent grid and four alternating sweeps encourage neighboring agreement. The proposal family, penalties, hierarchy and search schedule are hand-specified. The fitted trees rank the proposals.
4. [Move](assemble.js) the chosen color block and its descendants across three detail levels. Smooth colors along boundaries, then decode using the [previous pattern library](../glyphs/README.md). The original view control preserves the earlier shape and surface pairing. The other four scene methods share the new outline, placement, pose and control values. Independent regions omit parent and neighbor coupling. Hand cost changes the ranking rule.

[Cross-validation](fit_report.json) covers 36,288 proposals across 2,709 blocks. Mean raw discrepancy was 1.536 for uniform choice, 1.377 for whole-view matching, 1.182 for the hand cost, 1.181 for trees alone and 1.170 for trees with penalties. The oracle reaches 0.820. This tests local ranking before spatial coupling. In [the audit](checks.json), 187 of 237 hidden programs share no credited photo with either alternative. On those 2,159 blocks, discrepancies were 1.434 whole, 1.228 hand and 1.222 learned with penalties. The class-weighted difference from hand scoring includes zero (−0.056 to +0.005).

## Unseen outlines and reuse

![First validation outlines for six categories across five controlled variants](objects.jpg)

[Outline selection](shapes.py) uses COCO polygons without target RGB. The scene bank uses 237 train outlines from 237 different images outside the previous 1,038 credited photos, deliberately chosen to resemble earlier views. The separate validation test samples three outlines per category, preferring masks away from the frame boundary. Its 237 masks come from 236 images disjoint from the natural caption draws. Some are fragments of occluded objects, as the bicycle illustrates.

On a gray background at 256 px, [79-way recognition](isolated_report.json) got 52/237 for color only, 76 nearest, 66 hand, 61 independent and 69 learned with neighbors. The learned-minus-nearest difference was −3.0 points (95% class bootstrap −8.4 to +2.5). The cat shows plausible local correspondence. The hydrant shows a seam between incompatible colors.

In the validation test, 167/237 learned objects mixed sources and the largest source covered 79.4% of occupied cells on average. In full scenes, 73/208 surface assignments mixed sources, with a mean dominant share of **93.7%**. For 85 assignments all occupied regions kept the nearest unshifted program. All 128 learned PNG hashes were unique, yet 39 were byte-identical to the corresponding nearest output. Source-program reuse remains substantial. Unique hashes cannot establish training-set novelty. We lack comparable source access for SANA-Sprint.

## Timing and resource use

Sequential replay on one AMD EPYC 7402P host with 12 allocated vCPUs and an RTX A4500. Both timed methods matched all 128 original PNG hashes. Timers start after loading and end with PNG bytes in Python, excluding disk writes and scoring. The browser also transfers the program and base64 data. Encoders differ.

| Method | Median | p95 | Host RSS | Peak CUDA allocation |
|---|---:|---:|---:|---:|
| Learned regions in Chromium | 204 ms | 244 ms | 1.22 GB | No CUDA |
| SANA-Sprint, one step | 585 ms | 595 ms | 6.55 GB | 10.92 GB |

RSS comes from the generation runs. Browser process sums may count shared pages twice. Reference RSS is the process high-water mark. At $0.25/hour, median times correspond to roughly $0.014 and $0.041 per thousand images with continuous utilization and no startup or storage costs. Quality is very different.

COCO foreground adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep program JSON and exported library credits with images. See [source licenses and attribution limitations](../views/README.md). Earlier assets and the external reference retain their respective terms.
