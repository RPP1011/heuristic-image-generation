# Which views make a subject recognizable?

The same scene planner got **40 of 64 spatial relationships** through a detector with the earlier rendering system and **53** with the new one. All 64 plans had the correct order in both versions. The main difference was whether both subjects could be recognized. The new renderer still relies heavily on photographic material and trails one-step SANA-Sprint on natural captions and visual quality.

![Five controlled prompts, first seed, before and after view selection and texture transfer, with SANA-Sprint examples](views.jpg)

The examples use prompts 0, 3, 8, 14 and 17. Inspect the chair, the dog and the settings. Objects can lose obvious parts, retain a rectangular crop boundary or appear pasted on top of a generic background. The clock and book prompt requests a study. Our renderer drew a lawn.

## Try it offline

From this branch, using Python 3.10 or later, run

```sh
cd scenes/views
python build.py
```

Open `view_studio.html` locally. Type a prompt, vary the seed, change views and shape parameters, inspect the competing class and registered sources, and export a 1024 × 1024 PNG and program. Open `view_study.html` for all **768** study thumbnails, including SANA-Sprint. The build uses the standard library. The browser runs the generator locally without a model server, network calls or neural weights.

For CLI use and independent verification see [reproduce.md](reproduce.md). The [prompts and seeds](prompts.json), [results](report.json), [timings and intervals](checks.json), [archive](archive) and [model](checkpoint) are included.

## What the program learns

1. Keep the [previous word and relation model](../grounding/README.md), person rig and background renderer. Fit object views from COCO train2017 masks and labels for the other 79 classes. Each class gets three views per selection rule. No text or image embeddings enter training, retrieval, generation or candidate selection.
2. [Compare outlines](learn.py) on a 24 × 24 grid, taking the smaller mismatch with or without reflection and adding 0.105 times the absolute difference in log aspect ratio. Compare up to 240 candidates per class with 120 reference masks per class drawn from a separate photo pool, with replacement where necessary. Only CC BY and CC BY-SA photos enter the new rendering bank.
3. For a candidate, let **w** be the mean distance to its four closest same-class references. Let **r** be the smallest such mean for another class. The typical rule minimizes **w** plus penalties for cropping, small area and disconnected regions. The contrast rule adds **0.16 log((w + 0.025) / (r + 0.025))**. This rewards a shape that looks like its own class more than a rival. Penalize near-duplicates after each pick and skip repeated photo IDs. Inspect the [scores and references](ranking.json.gz).
4. Group each selected mask with two compatible examples from different photos. Average their signed distance fields clipped at ±9 pixels with weights 0.45, 0.32 and 0.23. The zero contour gives the new outline. Fit five local deformation controls and [align the three textures](../quilt/register.py) to the contour using optical flow between mask fields. The 192-pixel texture tiles are a resolution bottleneck.
5. [Transfer color and contrast](views.js) in masked 21 × 21 windows. For each RGB channel, keep the first donor's local residual. Change its mean with weights 0.62, 0.19, 0.19 and standard deviation with weights 0.46, 0.27, 0.27. Clamp the gain to 0.68–1.45. These weights and the selection formula are heuristics. The views, shapes, deformations and donor associations are data-dependent.

The typical and contrast banks share 89 of 237 views. Together they use 385 distinct prototypes, 1,069 annotations and 1,038 training photos. The earlier renderer used a different shape bank and separated shape and texture photographs. Comparing typical with contrast isolates the selection rule more closely. Changing the selected view can change the aspect ratio and layout. For contrast, transfer and single, [analysis](analyze.py) verifies identical boxes, poses and shape sources for each draw.

## What changed on new prompts?

[Selection](prompts.py) excludes normalized prompt matches in training captions and nine prior studies. Eight horizontal and eight vertical subject pairs each appear in both orders with matched seeds. Another 32 captions come from distinct COCO validation images, excluding previously used image IDs in those studies. Training overlap for SANA-Sprint is unknown. Each method gets the exact prompt and two seeds, with one output per seed and no reranking. All 128 outputs in each arm have distinct PNG hashes.

| Method | Correct direction /64 | Both directions /32 | Natural top 1 /64 | Overall top 1 /128 | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Earlier views, scale blend | 40 | 17 | 18 | 40 | 5.65 | .109 |
| Typical, scale blend | 39 | 17 | 28 | 51 | 5.66 | .097 |
| Contrast, scale blend | 46 | 22 | 27 | 56 | 5.81 | .081 |
| Contrast, local transfer | 53 | 25 | 27 | 57 | 5.93 | .088 |
| Contrast, first texture only | 55 | 27 | 29 | 60 | 5.86 | .099 |
| SANA-Sprint 1.6B, one step | 49 | 18 | 59 | 89 | 6.61 | .077 |

[Detection](../forms/detect.py) uses the highest-scoring Faster R-CNN ResNet-50 FPN v2 box per required label at 0.5 confidence. Both labels must be present with centers in order. Both directions counts pair–seed combinations that pass the original and reversed prompts. Local transfer missed a label in 11 draws and reversed none. SANA-Sprint missed a label in 12 and reversed three. The detector was trained on COCO, which also supplied our crops. This can favor our system. See [other thresholds](report.json).

[External scoring](../relations/score.py) ranks all 64 prompts for each image with OpenAI CLIP ViT-B/32. Natural top 1 uses only the 64 draws from real captions. Aesthetic scores use the LAION linear predictor. Seed distance measures cosine distance between the two image embeddings. Higher distance can reflect errors. These are proxies. There is no human preference test or matched reference training-set search.

Paired 95% bootstrap intervals use 10,000 resamples of 16 subject pairs or 32 captions, keeping seeds and reversals together. Transfer minus SANA-Sprint was **+6.3 percentage points** on direction (−12.5 to +21.9) and **−50.0 points** on natural retrieval (−65.6 to −34.4). Relative to the earlier renderer the direction change was +20.3 points (−4.7 to +43.8). Eight natural draws had no planned subject. The spatial sample is small, the prompts are narrow and the intervals are exploratory.

On the [previous prompt set](retest_report.json), transfer passed 56/64 direction checks versus 25 for the earlier renderer and 44 for SANA-Sprint. Natural retrieval was 29, 25 and 60 respectively. This reuses the earlier study's frozen scores for both comparators. It is a regression check on known prompts.

## Recognition versus reuse

| Method | Validation masks correct /12,630 | Isolated objects correct /237 | Classes with all three correct /79 | Patches matching a donor |
|---|---:|---:|---:|---:|
| Earlier views | 1,126 | 146 | 31 | — |
| Typical | 1,402 | 146 | 26 | — |
| Contrast | 1,631 | 169 | 43 | 5.55% |
| Transfer | same outlines | 179 | 47 | 66.48% |
| First texture | same outlines | 178 | 42 | 100% |

- [Mask classification](mask_report.json) uses the nearest view with no RGB. Contrast improves over typical by 1.81 points (95% interval 1.26 to 2.36, 5,000 resamples of 4,362 images). Absolute accuracy is only 12.9%.
- [Isolated objects](isolated_report.json) are all 237 canonical views per method rendered on gray at 256 pixels. CLIP ranks 79 class prompts. Transfer gains 4.2 points over contrast (0.8 to 8.0, resampling classes) and 0.4 over the first texture (−3.0 to +3.8). This measures the stored views themselves.
- [Reuse audit](reuse.json) compares 18,288 common 16 × 16 interior patches before scene warping. A match requires luminance correlation of at least 0.98 with a registered donor at the same location. Median maximum whole-object correlation rises from 0.875 for scale blending to 0.958 for transfer. The median overlap of the consensus silhouette with its first source is 0.941 IoU. Low correlation alone cannot establish novelty.

The simpler single-texture control matched or exceeded transfer on several measures. The clearest gain is selecting distinctive silhouettes. Keeping more source detail makes recognition easier but leaves the central problem of synthesizing new objects unresolved.

## Cost and provenance

Warm, sequential, single-image runs on the same Intel Xeon Gold 6133 / RTX A4000 host timed prompt through PNG bytes returned to Python. Both [studio](sample.py) and [reference](time_reference.py) replays matched all 128 original hashes each. Times exclude loading, disk writes and judges. Studio includes browser transfer and program export. SANA-Sprint uses bfloat16 and PIL PNG compression level 1. The paths use different processors and encoders.

| System | Median | p95 | Host memory | Peak CUDA allocated |
|---|---:|---:|---:|---:|
| Transfer, headless Chromium | 342 ms | 436 ms | 1.37 GB | No CUDA |
| SANA-Sprint, one step | 853 ms | 1,010 ms | 6.39 GB | 10.92 GB |

Memory comes from the original batches. Browser RSS sums sampled processes and may double-count shared memory. The reference uses process high-water RSS. The host rate was $0.25/hour, equivalent to roughly $0.024 and $0.059 per thousand images at median latency with continuous utilization, excluding setup, storage and evaluation. These figures describe this host and configuration only.

Adapted COCO photographic foregrounds are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retain source credit and license records. Run `python build.py --unpack` for `credits.json`, including source links and license IDs. Author names were resolved for 875 of 1,038 photographs. Consult the linked records for missing attribution before reuse. Earlier assets and the external reference retain their respective terms.
