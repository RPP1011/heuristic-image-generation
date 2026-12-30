# What can a silhouette teach a furniture generator?

**The shared grammar selected plausible pieces but frequently assembled the wrong object.** Across 160 furniture renders a detector recognized the requested class in 21 fitted images, 77 from the previous renderer and 149 from one-step SANA-Sprint. Stripping the original outlines of all internal color detail reduced detections to 12. Fitting the outline alone leaves out much of the information needed for recognition.

![All eight fitted programs for each of five furniture classes](atlas.jpg)

The number under each shape identifies a program in the same library of 4,096 hypotheses. Program 1134 won a slot for a dining table, a couch and a bed. A chair can acquire a solid pedestal without a back. The gallery uses square framing to show exactly what the learner sees after aspect normalization. The full generator stretches each program to the original scene box.

## Try the model

Run `python build.py` in this directory, then open **furniture_study.html**. It runs offline. **Generate** starts with the previous contact renderer because the new geometry regressed. Pick a class example or select **Fitted by class**, then cycle through prototypes with the seed held fixed. The program panel records the chosen parts, parameters, camera and source IDs. Export a 1024 × 1024 PNG and program JSON. **Comparisons** contains 1,152 main previews from both seeds. The smaller **furniture_studio.html** omits comparison data.

[Reproduction and CLI](reproduce.md) · [Caption list](prompts.json) · [Fitted programs](furniture.json) · [Full metrics](report.json) · [Material tests](materials.json)

## What was learned?

The [grammar](learn.py) supplies a deck, alternative bases, optional uprights, panels, rails, slats and arms. A seeded sampler constructs 4,096 candidates with variable proportions, depth, shear and taper. These operations and their constraints are hand-written. The learner selects compositions and parameters from that library using annotated silhouettes, without RGB images, part labels or neural features. It never sees the original object's hidden surfaces.

Training uses 7,919 COCO train2017 instances across five categories. The loader discards cropped, tiny, highly fragmented and extreme fill-ratio masks, keeps the largest qualifying instance per category per image, then caps each category at 1,800. It scales each polygon to 32 × 32. Each construction is projected into the same square and scored by intersection over union (IoU).

| Mode | Construction rule |
|---|---|
| contact | Keep the [previous renderer](../support) and scene plan. |
| solid | Use the existing hand-built table when the planner requests a dining table. Leave other furniture alone. |
| pooled | Fit one set of eight programs to 300 training masks per category. |
| fitted | Fit eight per class. Greedily maximize the mean sixth power of each example's best IoU so far. |
| distinct | Select eight per class using relative class density, absolute similarity and a penalty for redundant shapes. |

At inference the seed and object index choose a slot. The selected programs share the same renderer, wood palette and grain process. No test mask, detector or scoring model participates. The program library is learned offline. The full renderer inherits photo-derived foreground parts, procedural scenery and pose logic. An optional [layer replacement](../support/support.js) preserves original positioning, including contacts and joint registration. New geometry can therefore break an existing contact. The [controls](furniture.js) expose that behavior.

### How much class information survived?

The [validation set](validation.json) contains 577 masks from 469 validation images after excluding all 96 generation image IDs. Averaging the five classes equally, mean IoU with the best of eight candidates was .679 pooled, .682 fitted and .670 distinctive. Picking a slot uniformly gave .583, .597 and .556. The best-of-eight result assumes access to the target and serves only as a diagnostic.

A [separate probe](probe.json) asks whether the class can be predicted from a held-out object. Each category supplies 955 training masks to a weighted 15-neighbor classifier. Macro recall was 39.1% using the normalized silhouette, 28.9% using log aspect ratio alone and 44.1% using both. The paired image bootstrap interval for the change from adding aspect ratio was −0.4 to +10.4 percentage points. A nearest-prototype classifier using the fitted programs reached 29.4%, versus 20% expected from uniform guessing. These are results for particular classifiers and datasets. They do not bound what a different representation could learn.

An initial renderer showed gaps along oblique side faces. We corrected their visibility and repeated the affected experiments. The [projection test](raster.py) independently checks the browser's alpha mask against the union of projected cuboids. Across 88 prototype slots the lowest IoU was .9947 and the mean .9983. This confirms the implementation reproduces its chosen geometry. It says nothing about whether the choice was appropriate.

## Fresh caption comparison

![First caption and first seed per category for all six systems](scenes.jpg)

The first row calls for food and a drink. The fitted table resembles a bench, and the drink sits outside it. The bench example floats a person above the furniture. The final row makes a toothbrush comparable in size to the bed. Changing the furniture cannot repair these upstream decisions.

The [sampler](prompts.py) selects 16 natural validation captions per class with both an explicit term and an annotated instance in the source image. Another 16 captions come from the remaining pool without a class filter. The script excludes training-caption matches, listed prior evaluation captions and prior image IDs. Each method uses two fixed seeds per caption at 1024 × 1024. We verify the foreground names, boxes, depths, poses, relations and setting across all five heuristic variants. The reference runs [SANA-Sprint 1.6B](../reference.sh) for one step on the same prompts and seeds. Only the reference and external evaluations use neural networks.

The table reports detection counts at confidence .50 using [Mask R-CNN ResNet-50 FPN v2](../support/detect.py). Each cell has 32 draws. A detection anywhere in the image counts, including a wrong instance of the requested class. This measure is sensitive to visual style and says little about relationships.

| Class | Prior | Hand table | Pooled | Fitted | Distinct | SANA |
|---|---:|---:|---:|---:|---:|---:|
| Dining table | 1 | 18 | 1 | 0 | 4 | 31 |
| Chair | 12 | 12 | 1 | 1 | 1 | 29 |
| Bench | 31 | 31 | 14 | 19 | 15 | 29 |
| Couch | 10 | 10 | 0 | 0 | 0 | 29 |
| Bed | 23 | 23 | 0 | 1 | 4 | 31 |
| **Total** | **77** | **94** | **16** | **21** | **24** | **149** |

All 160 furniture draws included the named category in the plan. None of the other 32 renders activated fitted geometry. They stayed byte-identical to the previous renderer. OpenCLIP ViT-B/32 retrieved the correct caption from the 96 possibilities in 45 of 192 draws for both prior and fitted, 49 for the hand-table variant, 50 pooled, 44 distinctive and 174 for SANA-Sprint. Comparisons resample complete captions with both seeds together. The test concentrates on five categories and cannot establish general image-generation parity.

## Does color matter more than the outline?

![The same five scenes with original and fitted silhouettes, flat fill, transferred color and procedural shading](materials.jpg)

The [additional experiment](material_report.py) holds layouts fixed and compares surface information. It uses the same scenes that exposed the failure, so it is exploratory. The 160 furniture images per condition use the same caption ranking pool as the main comparison.

| Outline | Interior | Detected | Top-1 captions |
|---|---|---:|---:|
| Original | Original appearance | 77 | 32 |
| Original | Flat color | 12 | 27 |
| Fitted | Same flat color | 4 | 32 |
| Fitted | Original colors transferred | 51 | 31 |
| Fitted | Procedural wood, grain and shading | 21 | 32 |

The two flat controls use the same seed-dependent color. Transfer preserves source pixels at matching normalized coordinates and extends the closest available interior color by a four-neighbor flood into uncovered regions. On average 29.6% of visible fitted pixels lacked any original alpha and required extension. Neither transfer nor flat fill is a realistic material model.

With the original outline, flattening the interior reduced detection by 40.6 percentage points (paired 95% interval −50.0 to −31.3). On fitted outlines, replacing flat fill with transferred colors improved detection by 29.4 points (+21.3 to +37.5). This includes parts, shading and internal contours as well as texture. A bed illustrates the distinction particularly well. The detector recognized 23 of 32 original beds and 23 transferred beds, compared with one wood-shaded construction. Recognition still does not ensure correct composition. Transferred color can also preserve cues from the original shape.

## Quality, diversity and source reuse

On the furniture subset the fitted variant lost 35.0 percentage points of detection against the prior (95% interval −44.4 to −26.3), yet the mean LAION aesthetic predictor score increased by .46. A clean, generic wooden block can score well while failing to depict the requested object. The change in retrieval was zero (−4.4 to +4.4 points). A [randomized human ballot](blind.py) is included. There are no human scores.

Across all 192 draws, fitted and reference each had 192 distinct PNGs, with mean OpenCLIP distance between seeds of .081 and .092 and aesthetic predictions of 5.87 and 6.64. The [nearest-source audit](similarity.py) compared all main outputs with 1,288 hash-verified photographs behind the inherited libraries. Median nearest cosine was .733 fitted and .774 reference, with maxima .813 and .912. Nine fitted images had a nearest neighbor in their visible-source list. These tests can miss copied fragments, and the gallery does not cover SANA-Sprint's training corpus. Neither novelty nor quality parity is established.

COCO photo adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep source credits with exported images. Original photos carry [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The reference and annotations retain their own terms.

## Runtime

The timed replays used the same RunPod host with an AMD EPYC 7453 and RTX A4000. Each matched all 192 hashes. Warm, single-image timings include PNG encoding and transfer to Python, excluding disk writes, loading and evaluation. The browser also returns a scene program. The two systems use different devices and encoders.

| Method | Median | p95 | Host RSS | CUDA allocation |
|---|---:|---:|---:|---:|
| Fitted in headless Chromium | 130 ms | 169 ms | 1.50 GB | None |
| SANA-Sprint, one step | 686 ms | 700 ms | 6.65 GB | 10.92 GB |

The fitted pass still computes original geometry for registration. Host RSS sums browser processes and may double-count shared pages. Reference RSS is a process high-water mark. At a listed $0.17 per host-hour, mean replay time implies about $0.006 and $0.032 per thousand serial renders respectively, excluding setup, storage, fitting and scoring. These are utilization estimates, not billed totals.

## Next test

Retain aspect ratio and fit interior boundaries alongside the outer mask. Use recurring edges and surface transitions to propose parts that explain more than one view. Compare against the existing photo-derived renderer and the flat controls on untouched categories and full captions. The repeated errors in counts, lighting and object interactions also warrant testing outside furniture.
