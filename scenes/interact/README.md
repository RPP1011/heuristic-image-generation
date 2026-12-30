# Learning how a person interacts with an object

A single operation now chooses **a pose, a relative position and size for an object, and a likely contact joint**. It learns from captions, skeletons and visible object masks. The previous program chose a pose separately and then applied hand-written rules for a seat, a mount or a grip.

The new model reduces average relative layout error by **37%** on the 744 applicable scenes out of 963 validation examples. That gain does not reliably carry through to rendered images. In particular, the new model can make an object too small to recognize.

![First-seed comparisons for a frisbee, bench, bicycle, surfboard and skateboard](interaction.jpg)

The five examples are prompts 32, 35, 47, 50 and 62. The surfboard now meets the surfer's feet. The bench obscures the seated figure. The bicycle is more plausibly scaled when the model uses words from the caption, but the rider misses the handlebars and the castle is absent.

## Run and inspect

From the repository root on this branch, run

```sh
cd scenes/interact
python build.py
```

Open `interaction_studio.html` locally. The default is text plus contact. Change the seed, pose pattern, source view or deformation. Turn on the overlay for the skeleton, selected joint and bounding boxes. The program JSON records the pose candidates, matched terms, training counts, center annotation IDs, placement, source credits and the displacement applied at contact. The studio can export a 1024 × 1024 PNG. The separate `interaction_study.html` includes all 768 thumbnails and per-draw results.

The build uses the Python standard library. The browser generates locally. No neural model is involved in fitting, prompt interpretation, rendering or choosing an output. SANA-Sprint and the neural judges run in separate processes. See [reproduction instructions](reproduce.md), [prompts](prompts.json), the [main report](report.json) and the [exploratory visibility report](visibility.json).

## How it works

- [Pairing](pairs.py) finds 15,007 COCO train2017 person–object examples. A caption has to mention both classes. A nearby annotated wrist, ankle, hip or nose provides weak evidence of interaction with a visible mask. Training requires 13 annotated joints and a usable torso length. Select one pair per image and prop class. This can associate the wrong people and objects in crowds.
- [Fitting](learn.py) centers at the pelvis, divides by shoulder-to-pelvis distance and pools reflected examples. K-means clusters the joint coordinates, relative object center, log width and height, and distances from wrists, ankles and hips to the object. It retains 378 modes covering 14,859 examples in 58 classes. Each pose uses 63% of the observation nearest the cluster center and 37% of the mean over the central group. The contact region comes from median distances. The specific side comes from the central observation.
- Each mode stores smoothed log-frequency deviations for words relative to its category. The [runtime](interact.js) samples by support, compatibility with the selected silhouette's aspect ratio and optionally the sum of these word weights. It places the figure and foreground together, preserving the foreground aspect. It can translate the prop toward an opaque pixel at the selected joint by at most 0.42 torso lengths. The joint and prop can be inspected independently.
- This operation applies to one generated person and one object. Explicit left/right, above/below, front/behind and named beside relations retain the previous layout. Unsupported cases use the previous renderer. All variants share the [planner](../grounding/README.md), [view and texture bank](../views/README.md), person drawing and settings. All active layouts orient the prop toward the same side in normalized coordinates. The artwork remains a mix of vector people, deformed photo crops and procedural scenery.

## Did geometry improve?

[Validation](validate.py) passes only text and seeds to the browser. [Analysis](analyze.py) compares the resulting plans to the held-out [boxes](validation.json) and [keypoints](keypoints.json). Of 963 validation images with a nearby pair and exactly two noun matches, 744 produced the correct pair with the new operation enabled. The table is conditional on those 744, with two seeds averaged within each image. It evaluates plans before the optional pixel adjustment. The 32 interaction prompts used for rendering are a subset of this pool.

| Lower is better | Previous rules | Category only | Category + words |
|---|---:|---:|---:|
| Horizontal separation error | .371 | .269 | .262 |
| Vertical offset error | .569 | .372 | .355 |
| Relative size error | .824 | .513 | .489 |
| Mean of the three errors | .588 | .385 | .368 |
| Mean joint error in torso lengths | .506 | .489 | .478 |

The box statistic averages absolute errors in unsigned horizontal and signed vertical center separation normalized by mean width and height respectively, and half the log area ratio. Joint error centers both skeletons on the pelvis, normalizes torso length, allows reflection with left/right joint exchange and averages Euclidean error over annotated joints. A caption can support many layouts. The annotated image is only one possible realization.

Most of the improvement comes from joint modeling conditioned on the category. Adding words changes the selected mode on 924 of 1,488 draws and further reduces mean box error by .016 (paired 95% bootstrap interval .006 to .027) and joint error by .012 (.003 to .020). Relative to the previous rules, mean box error falls by .220 (.197 to .243). The intervals use 10,000 resamples of whole images.

## What survives rendering?

There are 32 random validation captions and 32 selected interaction captions with a cap of three per prop category. The random sample was drawn first. All 64 use distinct images and exclude normalized caption matches against COCO training captions and ten earlier studies. Prior study image IDs are excluded when recorded. SANA-Sprint training overlap is unknown. Both seeds and the exact text are shared across methods. Every draw is retained, including misses. The new operation runs on 22 of 64 random and 48 of 64 interaction draws.

| Method | Random top 1 /64 | Interaction top 1 /64 | Total /128 | Both detected /64 | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Previous rules | 23 | 28 | 51 | 45 | 6.132 | .100 |
| Category only | 24 | 26 | 50 | 35 | 6.138 | .101 |
| Text + pose | 27 | 29 | 56 | 37 | 6.152 | .095 |
| Text + contact | 25 | 29 | 54 | 37 | 6.151 | .094 |
| SANA-Sprint 1.6B, one step | 61 | 59 | 120 | 58 | 6.768 | .107 |
| Visibility test, exploratory | 25 | 28 | 53 | 42 | 6.166 | .097 |

[Caption scoring](../relations/score.py) asks OpenAI CLIP ViT-B/32 to rank the original caption first out of all 64 candidates. The category control suppresses word scores only during mode selection. Text + pose improves top-1 retrieval by 3.9 percentage points over the rules, with a paired 95% interval from −2.3 to +10.2. Text + contact trails SANA-Sprint by 51.6 points (40.6 to 62.5). The intervals resample prompts with both seeds. The study is exploratory and small.

[Detection](../forms/detect.py) requires both a person and the prop at 0.5 confidence on the interaction subset. It cannot establish that the interaction is correct. The detector was trained on COCO. Seed distance is the cosine distance between CLIP image embeddings. The LAION aesthetic predictor and retrieval metrics are proxies. No human preference test was run.

The contact step closes the average gap from 27.2 to 1.3 pixels on the 63 eligible draws. This measures the distance to the chosen pixel, which can be on the wrong part of the object. Weak proximity labels can associate a tie with a hip or a remote with an ankle.

### Exploratory visibility test

After observing that small and occluded props were missed, we added [one pass](interact.js) that scales up small props around the contact target or object center and tests both layer orders using quarter-resolution alpha masks. It swaps depth if the worse of the two visible fractions improves by over 11 points. This pass uses no detector feedback during generation. The same test images motivated the change, so it needs fresh evaluation.

Over 70 active draws, the pass enlarged 26 props and changed depth on 23. Mean visible prop fraction increased from 82% to 95% while person visibility fell from 96% to 94%. Detection of both subjects rose from 37 to 42 of 64. On the 48 active interaction draws box error increased from .358 to .409. Caption retrieval fell by one. This mode is optional.

## Novelty and cost

All 128 PNG digests are distinct in each arm. [Nearest-skeleton analysis](proximity.json) gives a more informative check. The 70 active draws use 56 different modes. On 63 draws the mean distance to the closest canonical training skeleton of that class is under 0.1 torso lengths. The median is .060. The photo textures also inherit the [previous reuse limitations](../views/README.md). These are small variations around training examples. There is no equivalent search of SANA-Sprint's training set.

Warm sequential timings on one AMD EPYC 7702 host with an RTX A4000 measure prompt through PNG bytes returned to Python, excluding startup, disk writes and evaluators. Replays matched all 128 original hashes for each timed system. The studio includes browser transfer and JSON export. SANA-Sprint uses bfloat16 and PIL PNG compression level 1.

| System | Median | p95 | Host memory | Peak CUDA allocated |
|---|---:|---:|---:|---:|
| Text + contact, headless Chromium | 209 ms | 276 ms | 1.30 GB | No CUDA |
| SANA-Sprint, one step | 682 ms | 694 ms | 6.62 GB | 10.92 GB |

Host memory is sampled summed process RSS for the browser and process high-water RSS for SANA-Sprint. Shared pages can be counted more than once. The hardware and encoders differ within the same machine. At the listed $0.25/hour rental rate the medians imply roughly $0.015 and $0.047 per 1,000 images at continuous utilization, excluding initialization, storage and scoring. These timings do not imply equivalent quality.

Adapted photographic foregrounds are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep source credits with exports. See the [view bank](../views/README.md) for original licenses and incomplete author metadata. Earlier assets and the external reference retain their respective terms.
