# Enact · What changes when one word changes?

The previous renderer produced exactly the same pixels for 23 of 32 matched sitting and standing trials. Enact changes the pose in all 32. An external keypoint test reads both postures correctly in **28/32 trials**, up from **2/32**. This gain is specific to posture. On 96 diverse held-out prompts with two seeds, the intended caption ranked first 61 times for Enact and 180 times for SANA-Sprint.

![Matched caption pairs with fixed seeds across Atelier, Enact and SANA-Sprint](switch.jpg)

The left image of each pair uses the caption above the row. The right uses the alternate word. The sheet samples the first seed of eight scenarios. [All matched prompts](focus.zip?raw=true) · [Broad gallery](fresh.zip?raw=true) · [Two-category gallery](natural.zip?raw=true) · [Reproduction guide](REPRODUCE.md)

Unzip any gallery and open `viewer.html` offline. The paired prompt button switches the action or direction without changing seeds. Use Layout to see the planned joints and object bounds. Expand the trace for the selected word, measurement, decile, mask sources and layout decisions. Both seeds of every main output are included at preview size.

## Run and edit

Extract [kit.zip](kit.zip?raw=true) and run in its directory with Python 3.10. Eight portable examples include their source assets. These commands need no downloaded model or GPU.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-00.json --out sitting.png
python draw.py --replay focus-01.json --out standing.png
python draw.py --replay focus-32.json --out left.png
python draw.py --replay focus-32.json --reverse --out right.png
python draw.py --replay right.json --reverse --out restored.png
```

The reverse edit reflects the two layout coordinates and keeps the artwork fixed. A fresh prompt also runs the language and source selectors. For new text, use the same packages in a checkout of this branch, starting in `scenes/enact81`.

```bash
source env.sh
bash archives.sh
python draw.py "A person in a blue coat is sitting beside a bicycle." --seed 42 --out cycle.png
python draw.py --group focus --case 48 --method enact --out above.png
```

The first command selects a pose in the lowest tenth of knee drop. It also illustrates an attachment error. The program draws a loose coat and places it beside the bike. The optional correction below addresses this separately.

## What the generator learned

[Learn](learn.py) fits distributions of 11 measurements for 1,288 caption terms across 19,004 training skeletons. The resulting [word table](lexicon.json) is readable without running a model. The strongest associations include the following.

| Word | Training scenes | Most informative measurement |
|---|---:|---|
| sitting | 2,705 | Vertical distance from hips to knees |
| standing | 6,223 | Knee extension |
| riding | 3,982 | Horizontal reach |
| jumping | 1,058 | Height of the higher wrist |
| throwing | 582 | Horizontal ankle separation |

[Motion](motion.py) combines those distributions with caption matches, prop proximity and seeded sampling. It mixes compatible skeletons and fits five observed silhouettes to the new joints. Inflection normalization and [spatial rules](enact.py) are hand-written. A spatial rule finds the two named layers around a phrase such as “left of”, adjusts their scales and allocates space along one axis. It skips ambiguous or duplicated subjects. The generation pipeline uses no neural networks. Separate processes run the reference and external judges.

## Controlled comparisons

[32 scenarios](focus.json) each supply two prompts and two shared seeds, for 64 trials of two images each. In a posture trial, both images must pass a sitting versus standing test based on the relative height of the detected knees. The next column additionally requires the person and prop to be detected in both images. Spatial success requires both detected categories in the correct order for both prompts. Missing detections fail.

| Method | Posture /32 | With prop /32 | Spatial /32 | CLIP assignment on posture |
|---|---:|---:|---:|---:|
| Atelier, previous renderer | 2 | 1 | 11 | 45.3% |
| Scramble, permuted action evidence | 6 | 4 | 11 | 40.6% |
| Pose, learned actions alone | 29 | 22 | 11 | 96.9% |
| Layout, explicit spatial rules alone | 2 | 2 | 12 | 51.6% |
| Enact, combined | 28 | 22 | 12 | 96.9% |
| SANA-Sprint, one step | 15 | 15 | 13 | 100% |

Enact improved posture success by 81.3 percentage points over Atelier, with a paired 95% interval of 68.8 to 93.8 points. **Some reference images crop the legs.** The geometry test can penalize a visually convincing close-up. The rule classified 205/232 [annotated people](calibration.json) correctly before adding detector error. CLIP preferred the correct assignment of both captions to images in all 32 reference posture pairs. These narrow tests cannot establish a quality advantage over the reference.

Spatial success changed by 3.1 points [−12.5, 18.8]. Enact reversed the nominal centers in the requested direction in 30/32 trials, yet only 12 had both requested objects detected in both images. All 12 had the correct order. The reference had 23 trials with all objects detected. Better placement alone leaves a large recognition gap.

A [shuffled review](review.zip?raw=true) asked one assistant to select the matching image from each pair. It identified 14 of 16 for Enact, 3 for Atelier and 9 for the reference, marking the others unclear. This is a small diagnostic. Visual styles can reveal the method and the review only tests the changed word. [Ratings](review.json) · [Paired results](counter.json) · [Trial records](counter_rows.json)

## Does it transfer to natural captions?

[342 separate validation examples](transfer.json) compare the chosen skeleton with a real person's annotated pose. The program receives only the caption and a seed. The metric is average joint error in torso lengths, after centering, scaling and allowing reflection and side relabeling. Lower is better.

| Caption subset | Images | Atelier | Scramble | Pose | Pose minus Atelier, 95% interval |
|---|---:|---:|---:|---:|---:|
| Sitting or standing | 91 | .433 | .429 | .374 | −.059 [−.108, −.015] |
| Other supported actions | 251 | .559 | .585 | .592 | +.032 [−.004, +.070] |
| All | 342 | .526 | .543 | .534 | +.008 [−.022, +.038] |

The evidence supports applying the learned operator selectively. A single photo provides just one valid interpretation of a caption. There is no measured general improvement in pose reconstruction.

## Main 1024 × 1024 comparison

[96 fresh prompts](holdout.json) cover Flickr8k, T2I-CompBench and COCO. [48 additional COCO prompts](natural.json) explicitly name two annotated categories. Both use two fixed seeds. The reference is SANA-Sprint 1.6B BF16 at one step. Each method sees the same text without reference pictures or validation boxes.

| Method | Broad top 1 /192 | Alignment | Aesthetic | Seed distance | Targets /74 | Pair top 1 /96 | Both /96 | Close /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Atelier | 59 | .2422 | 5.785 | .1261 | 55 | 43 | 68 | 15 |
| Scramble | 59 | .2417 | 5.751 | .1285 | 55 | 42 | 65 | 16 |
| Pose | 62 | .2428 | 5.777 | .1272 | 55 | 44 | 68 | 16 |
| Layout | 58 | .2423 | 5.775 | .1246 | 55 | 44 | 69 | 15 |
| Enact | 61 | .2426 | 5.765 | .1256 | 55 | 45 | 69 | 16 |
| SANA-Sprint | 180 | .3139 | 6.535 | .0919 | 72 | 92 | 83 | 29 |

Top 1 measures retrieval of the generating caption among all captions in that set. Alignment, LAION aesthetic proxy and between-seed cosine distance use the broad set. Targets covers all requested categories in the 37 detector-eligible broad prompts. Both requires both pair categories at confidence 0.5. Close further checks relative placement and size against one annotated composition.

[Only 70/192 broad images changed](effect.json). The broad retrieval gain is 1.0 percentage point [−1.0, +3.6]. The two-category detection gain is also 1.0 point [−2.1, +5.2]. These intervals include no change. The images still show floating figures, fragmented objects and implausible settings.

![Every twelfth broad prompt with the first seed](fresh.jpg)

## Exploratory correction for worn clothes

The preview review exposed a common failure. Clothing terms could create extra foreground objects even when they already set a person's color. [Bound](bind.py) assigns familiar garments to one wearer and removes those extra layers. It transfers a garment's spatial slot to the wearer when applicable. It does not construct the actual garment shape.

![Every affected controlled scenario with and without clothing attachment](clothes.jpg)

On 56 affected controlled renders, top-ranked captions rose from 22 to 29 and the aesthetic proxy rose from 6.183 to 6.337. Only four broad renders changed, with retrieval falling from 2/4 to 0/4. This post hoc rule stays outside the main comparison. [Results](bindings.json)

```python
from pathlib import Path
from bind import Bound
from draw import embed, export

engine = Bound()
plan = engine.plan("A person in a blue coat is sitting beside a bicycle.", 42)
export(Path("bound.png"), embed(engine, plan))
```

## Diversity, reuse and runtime

Every method produced 288 distinct PNG files across the two natural sets. [Enact had one near-duplicate pair](repeat.json), the two seeds of the mirror and sink prompt. The median nearest-image distance at 32 pixels was .155 for Enact and .207 for SANA-Sprint. [63.5% of 77,530 non-person texture windows](local.json) correlate at least .95 with one registered source before compositing. Seed variation alone cannot establish originality. The reference training corpus was unavailable for a similar reuse check.

One L4 pod with AMD EPYC 9254 host CPUs, 5.1 CPU quota and $0.69 per hour. Warm single-worker timings use the same 24 broad prompt and seed pairs and include PNG writes. Costs project the mean elapsed time onto the whole pod rate and exclude loading, training, evaluation and idle time.

| Method | Median / p95 ms | Peak RSS MiB | GPU GiB allocated | USD per 1,000 |
|---|---:|---:|---:|---:|
| Atelier | 380 / 541 | 412 | 0 | 0.0752 |
| Scramble | 389 / 542 | 413 | 0 | 0.0761 |
| Pose | 389 / 540 | 413 | 0 | 0.0765 |
| Layout | 382 / 542 | 412 | 0 | 0.0767 |
| Enact | 391 / 542 | 415 | 0 | 0.0773 |
| SANA-Sprint | 671 / 678 | 6389 | 10.17 | 0.1306 |

A clean rebuild reproduced all **2,080 main CPU image hashes**. Separate checks verified 120 renders, eight portable examples, position and limb edits, double reversal and replay of the archived metrics. Both seeds and both captions in a scenario stay together during resampling.

[Scores and intervals](results.json) · [Plans, hashes and raw scores](logs.zip?raw=true) · [Timing](compare.json) · [Reproduce](REPRODUCE.md)

Keep source credits from portable programs and galleries with adaptations. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The separate reference images come from SANA-Sprint.
