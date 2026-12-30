# Predicting and editing object parts

**Part boundaries make a measurable difference.** The generator can give the same bicycle red wheels and a blue saddle, then swap their colors without resampling the scene. On the main direction test, replacing predicted regions with human annotations raised success from 12 to 29 of 64 images. Using one whole registered view reached 27. The current part estimator often damages recognizable details.

![A bicycle, chair, car, dog and bench before and after two colors are exchanged, next to the reference](colors.jpg)

## Run it offline

```sh
cd scenes/structure
python build.py
```

Open **part_studio.html**. Click **Swap colors** twice. Select a part and change its color or which of four source photographs supplies it. Change *Predicted parts* to *Annotated parts* to see how much the region boundaries matter. The sidebar shows the regions and assembled surface before the final deformation. Export the PNG and program JSON together.

Open **part_study.html** to compare every draw in both suites. Expand *Color swaps* to open either prompt in the editor. [Reproduction instructions](reproduce.md) include the CLI, fitting code, reference, judges, audit and browser tests.

## Where the structure comes from

- **Supervision.** The names and example masks come from [PACO-LVIS](https://github.com/facebookresearch/paco/blob/main/docs/PACO_DATASET.md). The [loader](paco_data.py) maps its vocabulary onto COCO and uses only images in train2017. Filtering the PACO training split for usable size and at least two substantial part types leaves 35,319 objects in 23 classes. Other classes use the [earlier pattern model](../glyphs/README.md). No neural model participates in fitting, parsing, planning or rendering.
- **Prediction.** For a target silhouette, [find twelve examples](predict.py) of the class using aspect ratio and mask distance, allowing reflection and excluding its image. Warp their labels by optical flow on signed distance fields. Distance-weighted votes predict a part map at 64 × 64. Label names are shared across splits. Validation votes use only training neighbors.
- **Generation.** [Select three training layouts per class](select_views.py) and learn smooth deformation directions from neighboring shapes. [Compile four appearance fields](atlas.py) from other photographs for each layout. Dense silhouette alignment gives a whole-view control. Named parts can additionally translate and scale inside the layout. Overlap and silhouette distance rank sources. A seed perturbs the ranking. Small regions can disappear and disconnected parts of one type move together.
- **Editing.** [The renderer](structure.js) assigns sources to regions and optionally changes their color while retaining shading. It understands a trailing clause such as “with red wheels and a blue saddle” for the first supported object. The vocabulary is drawn from the atlas annotations. Missing parts can leave one or both edits unfulfilled. Source ranking, syntax and blending rules are hand-written. The predicted variant estimates the locations of provided concepts. It does not discover their meanings independently.

The annotated control uses the stored human part masks on the same training layouts. The unregistered control keeps the predicted regions and donor choices but omits local part alignment. Both use the same whole-object alignment. All four new variants share the same object geometry, placement and view. The earlier-pattern baseline changes both geometry and appearance.

## 1024 × 1024 head-to-head

![First-seed scenes, with older patterns, a whole registered donor, predicted part assembly and SANA-Sprint](scenes.jpg)

Each system saw [64 prompts](prompts.json) with two draws each. Eight object pairs each appear in all four directions with matched seeds. The other 32 are random COCO validation captions from distinct images. [Sampling](prompts.py) excludes normalized COCO training captions and prior texts from 13 experiments, plus previously logged image IDs for natural captions. The controlled pairs deliberately exercise covered categories. An initial batch had malformed vertical phrasing. All six methods were rerun with corrected prompts and unchanged seeds. Only corrected results are shown. The sample is small and overlap with SANA pretraining is unknown.

| Method | Objects /128 | Ordered /64 | Both directions /32 | Natural retrieval /64 | Alignment | Aesthetic | Natural seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier patterns | 42 | 3 | 1 | 38 | 0.260 | 5.45 | 0.067 |
| Whole view | 86 | 27 | 12 | 38 | 0.254 | 5.69 | 0.071 |
| Parts without local alignment | 72 | 14 | 6 | 38 | 0.252 | 5.57 | 0.074 |
| Annotated parts | 90 | 29 | 12 | 38 | 0.256 | 5.64 | 0.074 |
| Predicted parts | 66 | 12 | 3 | 38 | 0.252 | 5.56 | 0.073 |
| SANA-Sprint | 108 | 35 | 10 | 64 | 0.325 | 6.56 | 0.115 |

Faster R-CNN ResNet50 FPN v2 must detect both requested categories at confidence ≥0.5 and place their centers in the requested order. Both directions requires passing the reversal too. Natural retrieval counts first-place matches among the 64 prompt texts using OpenCLIP ViT-B/32. Alignment is mean image-text cosine over the full set. Aesthetic is a LAION linear score. Seed distance averages 1 − image cosine for the two natural-caption draws. Neural evaluation and one-step bfloat16 SANA-Sprint 1.6B run separately. These proxies can miss visual errors and reward irrelevant changes. [An optional blinded ballot](reproduce.md#optional-blinded-comparison) supports full-resolution review. Only a synthetic test ballot was used to check the software. No human ratings were collected.

All heuristic variants planned the correct order in 64/64 controlled cases. Predicted parts missed at least one detection in 52. With eight noun-pair clusters and 10,000 paired bootstrap draws, the estimated order difference from annotated parts was −26.6 percentage points (95% interval −40.6 to −12.5). Annotated minus whole was +3.1 points (−15.6 to +20.3). See [full results and threshold sensitivity](report.json). The annotated condition changes both the boundaries and the transfers those boundaries select.

[An exploratory breakdown](boundaries.json) holds the layout fixed. Replacing predictions with annotations recovered 27 previously missed subjects and lost three detections. Even at part IoU ≥0.5, annotations recovered 13 and lost none. Average overlap alone fails to identify which details are essential to recognition.

**Coverage matters.** The new model ran on only 8/64 natural images. The other 56 match the earlier baseline byte for byte. Six natural images had no foreground object. In the bowl example above, the generator places an apple alongside the bowl despite the caption asking for a bowl full of apples. The reference retains a large quality and prompt-adherence advantage.

## What the part model learns

On the PACO-LVIS validation split, 2,012 eligible instances across 1,059 images have nonempty part masks at scoring resolution. For each silhouette, compute intersection over union (IoU) in the joint space of pixels and named parts, ignoring unlabeled background. A wrong named label counts as both a miss and a false positive. Average across objects.

| Silhouette-only predictor | Mean part IoU |
|---|---:|
| Nearest layout with optional reflection | 37.4% |
| Nearest with dense registration | 38.2% |
| Twelve aligned neighbors | 46.6% |

Consensus outperformed one aligned source in all 23 categories. Averaging categories equally, the improvement was 8.7 percentage points (bootstrap interval +7.5 to +9.9). Two additional eligible instances had empty masks after rasterization. These figures test localization with the class and silhouette supplied. The test isolates one stage of the full generator.

## Color binding and edit locality

[The separate suite](colors/prompts.json) swaps red and blue between two named parts for 12 categories and two seeds. For example, “A bicycle with red wheels and a blue saddle” becomes “A bicycle with blue wheels and a red saddle.” All three methods saw the same texts and seeds. Some templated captions use the awkward singular “a scissors.”

On 22/24 paired draws, both names had corresponding predicted regions. Only **8/24** had at least 50% IoU with the annotated regions on both parts. These are canonical atlas coordinates before pose and interpolation. The annotated control could apply both edits in 23/24 cases. One selected vase lacked a labeled neck. Compare [per-pair measurements](checks.json) with the complete gallery in the viewer.

On the final PNGs, a pixel counts as changed if any channel moves by more than 24 levels. The median changed area was 11.4% for predicted parts, 11.0% with annotations and 25.3% for SANA-Sprint. Smaller areas can reflect missed edits. With geometry fixed between the two heuristic variants, 25.5% of the predicted changes were outside the annotated changes, and 14.4% of the annotated changes were missed. These are pooled pixel fractions. The average per-pair overlap was 61.6%. SANA-Sprint generates its own geometry, so the heuristic regions cannot serve as reference masks for its images.

OpenCLIP favored the intended pairing over the swapped pairing in 14/24 predicted cases, 14/24 annotated cases and 17/24 reference cases, comparing the sum of the two matching similarities to the crossed sum. The individual captions both won in only 4, 4 and 6 pairs respectively. These small-sample scores do not establish comparative binding performance.

## Source reuse

[The audit](reuse.json) renders each of 69 undeformed atlas layouts at four seeds. It tests each opaque foreground pixel against corresponding positions in the four globally registered donor fields. All three channels must be within eight levels on a 0–255 scale.

| Method | Best single source | Any of four | Distinct assignments per four draws |
|---|---:|---:|---:|
| Whole view | 100% | 100% | 1.00 |
| Parts without local alignment | 76.4% | 100% | 3.52 |
| Predicted parts | 59.2% | 73.0% | 3.52 |
| Annotated parts | 58.3% | 73.4% | 3.62 |

The metric checks registered fields before the final pose. Repositioning existing material can reduce correspondence without creating new detail. In the main scenes, predicted parts used multiple sources in 138/146 assignments. Mean largest-source area was 73.6%. All 128 outputs per method had distinct hashes. These measures cannot establish originality, and equivalent SANA training-source records were unavailable.

The 69 layout image IDs are disjoint from all 271 new donor photos and the earlier source bank. Of the new donor images, 33 also appeared in the earlier bank. Credit metadata includes author names for 217 of 274 object records. The others retain Flickr identifiers and links. The generator uses registered photographic material. Keep program JSON and library credits with exported images. Foreground adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [previous bank](../views/README.md) and [PACO project](https://github.com/facebookresearch/paco) for provenance. Original datasets and reference outputs retain their respective terms.

## Speed and resources

Sequential replay on one Intel Xeon Gold 6138 host with 10 allocated vCPUs and a 24 GB GeForce RTX 3090. All 128 PNG digests for each timed system matched the corresponding final run. The timer starts after loading and stops at PNG bytes in Python. It excludes disk writes and evaluation. The browser transfers the scene program and base64 image. PNG encoders and execution devices differ.

| Method | Median | p95 | Host RSS | Peak CUDA allocation |
|---|---:|---:|---:|---:|
| Predicted parts in headless Chromium | 245 ms | 307 ms | 1.56 GB | No CUDA |
| One-step SANA-Sprint | 529 ms | 555 ms | 6.64 GB | 10.92 GB |

Host memory comes from the main runs. The browser process sum can count shared pages twice. The reference uses the process high-water mark. At $0.22 per host-hour the median times imply about $0.015 and $0.032 per thousand images with continuous utilization before loading, storage and evaluation. The quality gap remains substantial.
