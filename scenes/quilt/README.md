# Can three photos fill an unfamiliar outline?

We removed the original colors from 237 outlines. Each outline gets three registered textures from other training photos of the same class. The generator can join pieces along low-cost seams or mix detail at different spatial scales. Both operations are inspectable and deterministic given a prompt and seed.

**Mixing scales reduced local copying but kept the coarse appearance of one donor.** On identical interior patches, the fraction strongly correlated with a source fell from 77.2% with seams to 3.7% with the scale blend. At whole-object scale, median correlation with the closest texture rose from .516 to .865. A detector recognized 55 of 80 requested subjects with the blend, 60 with seams and 80 with SANA-Sprint. The blend still depends on individual training examples.

![Same prompts and first seeds with original texture, three disjoint sources joined along seams, the same donors mixed at three scales, and SANA-Sprint](quilt_examples.jpg)

The cow has a cropped body even in the original texture control. The bicycle wheels carry background pixels from training photos. The blended sheep loses facial detail. Changing the operation inside the outline cannot recover missing geometry or correct the scene layout.

## Try the generator

Run from the repository root with Python 3.10 or newer.

```sh
cd scenes/quilt
python build.py
```

Open `quilt_studio.html` offline. The studio includes shape coefficients, masks and registered donor pixels. It excludes the original RGB textures of the outlines, neural weights and reference images. Choose **Join three other photos**, enable **Source map**, then change the join direction or source order. Turn off the map and switch to **Blend detail at three scales**. The three coefficients beside each source show how much of each frequency band it contributes. Export a 1024 × 1024 PNG and its JSON program with credits.

Open `quilt_study.html` for all 1,152 thumbnails, scores, scene programs and additional controls using the original textures. For command-line generation after the build, run

```sh
python -m pip install playwright==1.66.1
python -m playwright install chromium
python sample.py 'A cat napping on a rug near the sofa.' --seed 764945484 --out cat.png
```

[Reproduce the study](reproduce.md) · [Prompts and seeds](prompts.json) · [Full scores](report.json) · [Dependence audit](reuse.json) · [Timing and layout checks](diagnostics.json)

## How it works

- The existing [planner](../relations), [figure rig](../articulation), [setting model](../settings) and [shape model](../forms) infer subjects, relations, poses, backgrounds and deformations. Each of 79 non-person classes has three stored views. [Mask extraction](separate.py) removes RGB from these views.
- [Registration](register.py) excludes all 236 outline photos. It ranks same-class training objects by silhouette disagreement under reflection, aspect ratio, truncation, disconnected polygons and size. Each outline uses three distinct donor photos. Across all 711 matches there are 666 donor annotations from 657 photos. A dense inverse displacement field between signed mask distance maps aligns the donor to the target. Missing material is extended from the nearest interior pixel. Median mask IoU rises from .872 to .951. This alignment has no semantic landmarks.
- [Texture assembly](quilt.js) shifts each channel 85% of the way toward the three-source mean color. The seam operator chooses an axis and ordering from the object key. It uses dynamic programming near the one-third and two-thirds foreground area quantiles to minimize color discontinuities and path motion. The joins feather across six pixels. Straight joins skip the path search. All three sources supply at least 23% each in the disjoint seam audit.
- The **scale blend** separates each image into a masked 17 × 17 box average, the difference between 5 × 5 and 17 × 17 averages, and the residual from the 5 × 5 average. It gives the closest donor the strongest coarse weight. These coefficients are fixed heuristics. The model learns shape variation and fits correspondences from data. It does not discover semantic parts or learn these mixing weights.

| Component | Nearest donor | Second | Third |
|---|---:|---:|---:|
| Coarse | .72 | .14 | .14 |
| Middle | .58 | .55 | .25 |
| Fine | .42 | .38 | .70 |

The last two rows weight signed residuals, so their sums can exceed one. The renderer applies the same deformation, tint, reflection and placement after assembly. The source map shows which regions each photo supplies. Scale weights have no equivalent area interpretation.

## What transferred?

The [prompt set](prompts.py) contains 20 subject-substitution pairs with shared seeds, eight two-target prompts and 16 randomly sampled COCO validation captions from distinct images. All texts were checked against normalized COCO training captions and the seven preceding prompt sets from surface parts through tone layers. There were no exact matches. The class vocabulary and some templates recur. SANA training overlap is unknown.

Each method ran at 1024 × 1024 on the same 64 texts with two seeds, with no candidate selection. We added disjoint averaging and the scale blend after seeing the seam results, so the comparison is exploratory. All 896 images from the first seven methods reproduced exactly in the expanded set. Neural models run only in separate evaluation and reference processes.

| Texture source and operation | Target /80 | Both /16 | Caption /128 | Natural /32 | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Original texture | 70 | 9 | 73 | 11 | 6.02 | .139 |
| Nearest other | 63 | 8 | 77 | 12 | 5.80 | .121 |
| Original + two, average | 54 | 7 | 60 | 9 | 5.74 | .097 |
| Original + two, straight joins | 60 | 8 | 68 | 9 | 5.76 | .119 |
| Original + two, adaptive seams | 60 | 8 | 69 | 10 | 5.75 | .122 |
| Three others, adaptive seams | 60 | 7 | 61 | 9 | 5.67 | .116 |
| Three others, average | 56 | 8 | 70 | 10 | 5.66 | .094 |
| Three others, scale blend | 55 | 7 | 71 | 12 | 5.63 | .100 |
| One-step SANA-Sprint | 80 | 15 | 128 | 32 | 6.72 | .084 |

[Detection](../forms/detect.py) uses Faster R-CNN ResNet-50 FPN v2 at 0.5 confidence. Both labels must appear for a two-target success. [Retrieval](../relations/score.py) ranks all 64 captions with CLIP ViT-B/32. Natural captions form a subset of that column. The aesthetic proxy uses a LAION linear predictor. Seed distance is one minus CLIP cosine between the two renders of each prompt. Larger distance can also signal errors. All methods produced 128 distinct file hashes. These proxies cannot establish human preference or originality.

The blend's subject detection difference versus disjoint seams was −6.25 percentage points (95% paired bootstrap interval −16.25 to +2.5). Against the nearest donor the gap was −10 points (−20 to −2.5). We resample 20 noun pairs 10,000 times with both seeds together. No comparison here establishes parity.

[The layout check](diagnose.py) tests the three explicit left/right descriptions, both seeds. Planned boxes obeyed all six. For the scale blend, both labels were detected in three cases and their horizontal order was correct each time. SANA passed all six. This small check does not test depth, contact or actions. Among free captions the planner rendered three laptops for a computer, laptop and printer. It also interpreted people standing in line beside a food truck as standing inside it. Those decisions are shared across all eight heuristic variants.

## Local versus global reuse

[The audit](audit.py) tests all 237 canonical objects before scene placement or deformation, with one fixed key per outline. It compares luminance to each of four candidate textures in the registered coordinate system. A patch is a 16 × 16 grid cell with at least 192 opaque pixels. Correlations require standard deviation of at least four intensity levels on both sides. The table uses the same 16,457 eligible patches across all methods. A match means Pearson correlation ≥ .98 to any candidate at the same location. See [reuse.json](reuse.json) for threshold sweeps and per-method denominators.

| Method using other photos | Strong patch matches | Median maximum full-object correlation | Median original correlation |
|---|---:|---:|---:|
| Nearest | 100% | 1.000 | .059 |
| Adaptive seams | 77.2% | .516 | .058 |
| Average | 4.9% | .759 | .077 |
| Scale blend | 3.7% | .865 | .073 |

This measures dependence on the known registered inputs. It misses relocated features and does not search the full training set. Low local correlation can come from blur. The scale blend used 280 distinct donor annotations over 162 object placements. Median outline overlap with the undeformed mask remained .942.

## Time and resources

A second sequential replay on the same Linux host with an RTX 2000 Ada 16 GB timed a prompt and seed through PNG bytes in Python. We excluded model and browser startup, disk writes and scoring. All 128 hashes matched for each system. The browser also transfers the program and decodes base64. PIL uses PNG compression level one for SANA. Encoders differ.

| Method | Median | p95 | Host memory | CUDA allocation |
|---|---:|---:|---:|---:|
| Scale blend | 140.3 ms | 188.2 ms | 1,291 MB | No CUDA requests |
| SANA-Sprint 1.6B, bfloat16 | 939.2 ms | 951.9 ms | 6,466 MB | 10,920 MB |

Memory comes from the initial batch. Browser memory sums sampled process-tree RSS and may count shared pages twice. SANA uses process high-water RSS and peak allocated CUDA bytes. At $0.24/hour the roughly 25-minute rental cost about $0.10 before fees, including preparation and scoring.

## Attribution

[COCO](https://cocodataset.org/#download) provides masks, captions and photographs. [Visual Genome](https://visualgenome.org/) provides inherited relation data. Source images have CC BY 2.0 or CC BY-SA 2.0 licenses. Attribution lookup returned names for 536 of 666 donor records. Each record has the image ID, source URL, license and a photo-page link. Keep exported credits with the PNG. Foreground adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
