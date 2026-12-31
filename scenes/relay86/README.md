# Relay · Learning how people and objects move together

What should change between “a man riding a bicycle” and “a man standing beside a bicycle”? [Folio](../folio85/README.md) can arrange the person and bicycle separately. Relay retrieves a joint configuration, transfers the pose and the relative placement, and brings the object closer to the body parts closest to it in the training example. This helps with proximity. It also makes some objects harder to recognize. **SANA-Sprint remains well ahead on general image generation.**

[Download the interaction viewer](lab.zip?raw=true), extract it and open `lab.html` offline. Pick any of 32 situations and either seed. You can see the training geometry, show the generated skeleton, step through the five versions of the scene and compare an edit with a new generation. The sheet below shows every fifth situation, first seed.

![Training geometry, four heuristic renders and SANA-Sprint](interact.jpg)

## Try it

The [portable kit](kit.zip?raw=true) includes eight editable programs and the CPU renderer. Extract the archive, then run from its directory with Python 3.10.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-00.json --out rider.png
python draw.py --replay focus-00.json --interaction pose --out independent.png
python draw.py --replay focus-00.json --layer 1 --place .3 .55 .4 --out moved.png
```

The input to the first program is **A man riding a bicycle on a city street.** Seed 1009777196. Each command writes a 1024 × 1024 PNG and its editable JSON. The second command keeps the initial layout and changes the rider's pose. The third moves and resizes the bicycle. Inspect `links86` for the source annotation IDs, initial arrangement, relative offset and selected joints. The five settings for `--interaction` are `folio`, `pose`, `paired`, `aligned` and `relay`.

For a **new prompt**, use the full branch checkout with the same packages. The sibling experiments provide the photo banks and earlier rendering code.

```bash
cd scenes/relay86
source env.sh
bash archives.sh
python draw.py "A man riding a bicycle through a forest." --seed 42 --out example.png --bundle
```

## What came from data

[Training](fit86.py) extracted 42,895 person–object pairs across 19,139 COCO training images. Each record has a normalized skeleton, the object's relative location and size, a 32 × 32 silhouette and distances from 15 landmarks. The record supplies geometry only. A procedural figure and independently sourced photo materials supply appearance.

[Selection](relay.py) ranks examples by word overlap with training captions, category compatibility, scale and proximity. It gives words ending in “ing” extra weight. The score, mirror rule, scale limits, greedy assignment and contact search are hand designed. No table says which limb to put next to a given object. Existing directional constraints such as “standing beside” bypass the operation. Unsupported subjects still depend on the earlier parser and asset vocabulary.

| Version | What changes from the previous row |
|---|---|
| Folio | Baseline with separate placements and masked photo scenery |
| Pose | Transfer the actor skeleton and select matching outline patterns |
| Paired | Also transfer the scale ratio and relative displacement |
| Aligned | Choose among 22 rotations and reflections to fit the observed silhouette |
| Relay | Slide the object to reduce gaps at observed nearby landmarks |

[Ground](../ground83/README.md) is an older independent baseline. [Checks](manifest.py) hold the setting, initial object inventory, material donors, background and seed fixed across the five versions. There is no neural component in generation. The SANA reference and neural scorers run separately.

## General image generation

All seven methods rendered the same 96 [new prompts](holdout.json) at two seeds and 1024 × 1024. SANA-Sprint used the 1.6B checkpoint with one BF16 step. We kept all outputs. [Results](results.json) include 10,000 paired prompt bootstrap resamples.

| Method | Top 1 / 192 | Cosine | Aesthetic | Seed distance | Detected / 80 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ground | 77 | 0.2471 | 5.8385 | 0.1146 | 73 |
| Folio | 76 | 0.2499 | 5.0930 | 0.1521 | 74 |
| Pose | 76 | 0.2502 | 5.1078 | 0.1530 | 74 |
| Paired | 75 | 0.2485 | 5.1179 | 0.1574 | 74 |
| Aligned | 74 | 0.2482 | 5.1078 | 0.1568 | 73 |
| Relay | 74 | 0.2483 | 5.1039 | 0.1570 | 74 |
| SANA-Sprint | 180 | 0.3094 | 6.5263 | 0.0881 | 79 |

Top 1 means OpenCLIP ranked the correct caption first among 96. Relay scored 12/48 on Flickr8k, 15/48 on complex T2I-CompBench and 47/96 on COCO. SANA-Sprint scored 48, 47 and 85. The paired top-1 gap was −55.2 percentage points (95% interval −64.1 to −45.8) versus SANA-Sprint and −1.0 (−3.1 to +1.0) versus Folio. Only [34 of 192 Relay images](interactions.json) changed from Folio. Among these, correct retrieval fell from 15 to 13.

Faster R-CNN found all targeted classes in 74/80 eligible Relay images. This does not measure whether the objects are doing what the sentence asks. Aesthetic is a learned linear proxy. Larger cosine distance between seeds can reflect mistakes and changes in subject identity. It is weak evidence for useful diversity.

![Every twelfth prompt in the broad evaluation, first seed](fresh.jpg)

[All broad comparisons](fresh.zip?raw=true) · [Shuffled quality panels](quality.zip?raw=true) · [Grades by prompt](quality.json)

In an assistant review of shuffled second-seed thumbnails, coherent main subjects appeared in 5/24 Folio, 4/24 Relay and 24/24 reference images. The sample includes 16 broad prompts and eight new two-category prompts. The remaining subjects were recognizable but fragmented or disconnected. The surfboard in the interaction sheet turns into a plausible support under the surfer, while the handbag lands on the person's chest and the bicycle is too small for the rider. Reproducing the 2D outline can leave scale, depth and occlusion wrong.

## Generalization to people and objects

[These 32 validation captions](natural.json) have two named categories. The first 16 repeat the development cases from Folio. The next 16 use new image IDs. Every count is out of 32 images. Retrieval ranks against all 32 captions. Detection requires both named categories. Geometry also requires the detected centers and scale ratio to agree with the annotated example within tolerances.

| Method | Development geometry | New retrieval | New detection | New geometry | New mean box IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ground | 14 | 17 | 25 | 4 | 0.095 |
| Folio | 6 | 16 | 22 | 4 | 0.088 |
| Pose | 5 | 15 | 20 | 4 | 0.079 |
| Paired | 8 | 13 | 24 | 4 | 0.104 |
| Aligned | 8 | 11 | 21 | 3 | 0.093 |
| Relay | 7 | 11 | 21 | 2 | 0.106 |
| SANA-Sprint | 19 | 31 | 30 | 5 | 0.141 |

On new cases, [box overlap](position.json) improved by .018 versus Folio (95% interval −.029 to +.060), counting missing boxes as zero. There is no clear improvement. Multiple layouts can satisfy a caption. The new cases include crowds, and the largest annotated instance need not be the one depicted.

[Two-category gallery](natural.zip?raw=true) · [Comparison sheet](natural.jpg) · [Per-image geometry](pairs.json)

## Novelty and source reuse

All 256 outputs per method across the broad and two-category sets had [unique hashes](repeat.json). No Relay pair and no Relay output versus the [2,986 registered photographs](novelty.json) or their flips fell below .05 RGB RMSE at 32 × 32. The nearest output pair was .0617 apart. The nearest bank image was .0888 away. These are coarse whole-image checks.

Local reuse is substantial. Of 36,217 textured scenery patches, 51.6% correlated at least .95 with one of the registered inputs and 1.8% reached .995. Of 44,541 [object patches](local.json) before placement, the corresponding rates were 65.2% and 28.2%. Across all three tests 208 transferred configurations used 167 distinct training images. We cannot check SANA-Sprint against its own training bank.

## Did the action change?

We tested [32 authored situations](focus.json) at two seeds each. Each situation pairs an action with standing beside the object or looking at it. The object and setting words stay fixed. Every column below is out of 64.

| Method | Both subjects in action | Wrist or ankle near object | Correct assignment | Both prefer own text | Strict |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ground | 43 | 19 | 60 | 40 | 23 |
| Folio | 43 | 15 | 56 | 36 | 21 |
| Pose | 49 | 19 | 45 | 23 | 15 |
| Paired | 46 | 34 | 43.5 | 24 | 16 |
| Aligned | 42 | 28 | 41.5 | 26 | 16 |
| Relay | 38 | 30 | 41.5 | 27 | 16 |
| SANA-Sprint | 63 | 39 | 62 | 39 | 38 |

[Visibility](survival.json) uses Keypoint R-CNN for the person and Mask R-CNN for the named object. Near means within 9.5% of the detected person's longest box side. [Assignment](contacts.json) uses the higher total OpenCLIP score across the two possible matchings and gives ties half credit. Strict requires both images to prefer their own captions and both subjects to be detected in both images. None of these tests establishes physical contact.

The best wrist or ankle proximity among heuristics came from **Paired**. Further [alignment](interactions.json) increased internal silhouette overlap from .411 to .559 across the 64 action images. Moving the object reduced the planned landmark gap from .036 to .018 person extents across 60 applicable cases. Yet eight fewer action images retained both detections after those two steps. The independent measurements give little reason to keep the last two operations by default.

The bigger problem starts with **pose selection**. For actions versus “looking at”, Folio got 26/32 assignments correct. Replacing the pose alone reduced that to 18. Relay got 16.5 and SANA-Sprint got 32. Across both contrasts Relay lost 22.7 percentage points of assignment accuracy versus Folio (paired 95% bootstrap interval −36.7 to −8.6). The explicit “beside” rule accounts for an easier contrast on which Relay scored 25/32.

![Eight changes of caption compared at seed A](switch.jpg)

[All action pairs](focus.zip?raw=true) · [Shuffled panels](review.zip?raw=true) · [Panel decisions](review.json)

In a separate shuffled thumbnail review I picked the intended action in 10/16 Folio, 12/16 Relay and 11/16 SANA-Sprint pairs. The rest were ambiguous. This small, assistant-scored second-seed sample disagrees with the full automated ranking. Style can reveal the method. No independent human study has been run.

## What does the selector learn from words alone?

We started from one Folio plan per action and seed. We changed only the caption seen by the interaction selector. Scenery, object donors, upstream slots and the directional decision were fixed. [This test](probe.json) reproduces every original Relay action image by hash before testing its alternate wording.

The inherited [caption filter](fit.py) drops “sitting”, “standing” and “beside”. For example, “a woman sitting on a bench in a park” and “a woman standing beside a bench in a park” give the selector identical words. After finding this, we [restored only those three terms](restore.py) using their frequencies in training captions. The second row is a follow-up on the same cases and is excluded from all main results.

| Fixed-scene test | Changed PNG | Correct assignment | Both prefer own text | Strict |
|---|---:|---:|---:|---:|
| [Original](probe.json) | 38/64 | 53.1% | 9/64 | 4/64 |
| [Restored terms](restored_probe.json) | 49/64 | 60.2% | 18/64 | 9/64 |

All gains came from “standing beside” pairs. Their assignment score rose from 59.4% to 73.4%. The other 32 comparisons had no affected words and remained at 46.9%. Even after the repair the overall assignment interval spans 49.2% to 71.1%, including chance. The ranker is still weak at deciding when mere co-occurrence implies an action.

## Runtime and reproducibility

[Paired timing](compare.json) uses 24 single-image requests including PNG writes on the same AMD EPYC 9254 host with a 5.1-core quota and NVIDIA L4 24 GB. Only the reference used the GPU for generation. The cost estimate charges mean elapsed time at $0.69 per hour for the entire pod. It excludes loading, training, judging, storage and idle time. Tail latency is noisy with only 24 samples.

| Method | Median / p95 ms | Peak RSS MiB | GPU allocated GiB | USD per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Ground | 435 / 624 | 443 | 0.00 | 0.0841 |
| Folio | 378 / 548 | 445 | 0.00 | 0.0737 |
| Pose | 382 / 545 | 455 | 0.00 | 0.0738 |
| Paired | 377 / 551 | 459 | 0.00 | 0.0737 |
| Aligned | 378 / 589 | 496 | 0.00 | 0.0759 |
| Relay | 375 / 668 | 496 | 0.00 | 0.0784 |
| SANA-Sprint | 681 / 691 | 6278 | 10.17 | 0.1330 |

A clean refit with the frozen Ground tables and earlier photo assets reproduced all 2,304 main CPU images byte for byte. [Release checks](checks.sh) recompute the summary tables, compare 144 sampled PNG hashes and replay all 40 variants from the eight portable programs. The three comparison galleries and the interaction viewer passed offline browser checks.

[Plans, scores and hashes](logs.zip?raw=true) · [Reproduction guide](REPRODUCE.md)

Keep source credits from portable programs and galleries with adaptations. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Reference images come from SANA-Sprint.
