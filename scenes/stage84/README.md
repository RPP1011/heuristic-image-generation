# Stage · Learning scenery from incomplete photographs

Can a generator infer a setting from a caption and change it while keeping the same foreground? **Yes, with limits.** Stage picks plausible background materials, but subjects often float or appear pasted onto the scene. On 96 held-out prompts, the previous renderer still has a better aesthetic score. SANA-Sprint remains far ahead on both coherence and caption retrieval.

[Inspect the sources offline](lab.zip?raw=true) · [See the broad comparison](fresh.jpg) · [Try eight editable scenes](kit.zip?raw=true) · [Reproduce the run](REPRODUCE.md)

![Four masked source regions, their blend and the final scene](sources.jpg)

## Try it

Extract the lab and open lab.html. Choose a pair and a seed. The colored map shows which photographs contributed to each part of the background. The lower panel changes just the setting of the first foreground plan. A bicycle may keep the rider that the planner inferred from the original mountain prompt, even when moved to the beach.

To edit an example, extract the kit and run these commands inside it with Python 3.10.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-00.json --out original.png
python draw.py --replay focus-00.json --scenery-from focus-01.json --out beach.png
python draw.py --replay focus-00.json --horizon .15 --out horizon.png
python draw.py --replay focus-00.json --layer 0 --place .3 .55 .4 --out moved.png
```

To draw a new prompt, start in `scenes/stage84` in a checkout of this branch with the same packages installed. The kit alone supports replay and edits. The full checkout supplies the training indices and source banks for planning.

```bash
source env.sh
bash archives.sh
python draw.py "A dog in a snowy forest." --seed 42 --out example.png
python draw.py --replay example.json --toggle-background --out procedural.png
```

Each PNG has a companion JSON program. Inspect `backdrop.sources` for matched words, material areas, observed object positions and horizon estimates. The foreground layers contain the selected donors and transformations. Replaying a program bypasses prompt interpretation.

## What changed

[Ground](../ground83/README.md) supplies the foreground objects and articulated people. [Stage](stage84.py) adds three operations. The planner and renderer run entirely on CPU without neural models.

1. [Backdrop](select84.py) selects four masked regions from a bank of 1,350 COCO training photos. Training captions, the categories removed from each photograph and a hand-written dictionary of material cues guide selection. [The mixer](atmosphere.py) aligns approximate horizons and blends detail separately from color. Shuffled breaks the correspondence between ranked sources and actual pixels and metadata.
2. Layout uses the positions and sizes of removed objects in those scenes to translate and scale the foreground as a group. It moves 150 of 192 broad scenes. It preserves explicit relations and support placements.
3. Stage adds shadows, directional shading and a shared color cast. Shadows approximate contact. There is no depth reconstruction. The scenery is synthesized at 240 × 240 and upsampled into a 1024 × 1024 canvas.

## Held-out comparison

[All 96 prompts and both seeds](fresh.zip?raw=true) · [Prompt list](holdout.json) · [Paired intervals](results.json)

The same 24 Flickr8k, 24 T2I-CompBench and 48 COCO validation prompts and two seed integers went to every method. Every output is 1024 × 1024. SANA-Sprint 1.6B uses one BF16 step. All neural models run separately for reference generation or evaluation.

| Method | Correct caption / 192 | CLIP cosine | Aesthetic proxy | All targets / 74 | Seed distance |
|---|---:|---:|---:|---:|---:|
| Ground | 78 | .2508 | 5.738 | 60 | .113 |
| Shuffled | 40 | .2368 | 4.753 | 61 | .157 |
| Backdrop | 68 | .2526 | 4.850 | 65 | .150 |
| Layout | 69 | .2533 | 4.811 | 66 | .155 |
| Stage | 70 | .2522 | 4.895 | 64 | .154 |
| SANA-Sprint | 183 | .3159 | 6.387 | 72 | .099 |

Correct means the intended caption ranked first among 96 for that image. Target detection covers the 37 broad prompts with eligible labels. Seed distance is CLIP cosine distance. Larger variation can reflect unstable content. Stage retrieved 13/48 Flickr, 19/48 complex and 38/96 COCO captions. SANA-Sprint retrieved 48, 45 and 90.

Matching scenery improves retrieval over shuffled sources by 14.6 percentage points (paired 95% bootstrap interval +8.3 to +21.9). Against Ground, Stage changes retrieval by −4.2 points (−11.5 to +3.1) and drops the aesthetic proxy by 0.843 (−0.943 to −0.747). This gives little reason to replace Ground's scenery by default.

## What the setting test actually shows

[Switch examples](switch.jpg) · [All 32 pairs](focus.zip?raw=true) · [Score details](settings.json)

For each authored pair and seed, assign two images to two captions by their combined CLIP score. The next column requires both images to prefer the correct caption individually. The final column also requires the named subject to be detected in both. Each column has 64 trials.

| Method | Assignment | Both prefer own caption | Both prefer own and show subject |
|---|---:|---:|---:|
| Ground | 62 | 43 | 36 |
| Shuffled | 32 | 12 | 7 |
| Backdrop | 61 | 49 | 35 |
| Layout | 62 | 51 | 37 |
| Stage | 62 | 48 | 36 |
| Backdrop with fixed foreground | 62 | 51 | 38 |
| SANA-Sprint | 64 | 64 | 62 |

Independent prompts can change the planner's foreground choices. [The fixed test](locked.py) holds them constant and changes only the caption and scenery record. The first rendering matches Backdrop byte for byte. Even in this easier setting, 26 trials fail the strict test. The fixed version is a diagnostic that gets access to the first plan.

On the 80 COCO images with no prior registered image ID across the broad and two-category tests, [material histogram overlap](context_test.json) rises from .109 for shuffled sources to .329 for caption-selected sources. The paired gain is .220 (.166 to .276). This measures estimated material proportions from source labels, without evaluating the spatial arrangement of the finished scene.

## Composition and visible quality

[Two-category gallery](natural.zip?raw=true) · [Example sheet](natural.jpg) · [Shuffled quality panels](quality.zip?raw=true) · [Setting panels](review.zip?raw=true)

A separate 48-caption COCO diagnostic checks two categories and their relative positions. All captions are new. Sixteen validation images appeared in earlier tests with different captions. No validation photograph or annotation is supplied to the generator.

| Method | Both detected / 96 | Both and close geometry / 96 | Close geometry on single-instance subset / 26 |
|---|---:|---:|---:|
| Ground | 65 | 17 | 2 |
| Stage | 69 | 17 | 2 |
| SANA-Sprint | 79 | 32 | 11 |

On 24 shuffled second-seed thumbnails, I judged 3 Ground, 3 Stage and 23 SANA-Sprint images coherent. The [grades](quality.json) cover main subjects and visible fragmentation. In a separate [setting review](review.json) I picked the correct side in 14/16 Ground pairs with two unclear, and 16/16 for both Stage and SANA-Sprint. These are exploratory assistant judgments. Visual style can reveal the method. Independent human quality ratings remain outstanding.

## Does blending explain the loss?

[Intervention examples](mix.jpg) · [Scores and intervals](split.json)

After seeing the main result, I reran the 192 broad cases with three changes to Backdrop. Using only the first filled source raised the aesthetic proxy from 4.850 to 4.970. Prioritizing that photo wherever it had observations and using the blend near gaps reached 4.990, a gain of .140 (.098 to .183). Blurring the blend instead reduced alignment by .0096 (−.0139 to −.0052). None recovered Ground's 5.738. These exploratory runs reuse the prompts and cannot establish a general gain.

## Reuse and efficiency

All 288 broad and two-category images per method had [distinct hashes and no near-duplicate pairs](repeat.json) at a 32 px RGB RMSE threshold of .05. Stage used 620 distinct scenery photos across 1,152 selections. The most frequent source appeared 11 times. Of 56,653 informative background patches, 34.5% correlated at least .95 with a warped input and 4.1% reached .995. The identical foreground material process had [63.0% and 27.6%](local.json) on a different patch grid. These tests show substantial local reuse. They do not establish originality or rule out training overlap for the reference.

[Matched latency](compare.json) covers 24 requests with PNG writes on the same L4 and EPYC 9254 host at $0.69/hour. Timing excludes loading, refitting, evaluation and idle time. Rates use mean request time. They depend on this hardware and configuration.

| Method | Median / p95 ms | RSS MiB | Allocated GPU GiB | USD per 1,000 |
|---|---:|---:|---:|---:|
| Ground | 394 / 550 | 435 | 0 | .0763 |
| Backdrop | 376 / 559 | 424 | 0 | .0753 |
| Stage | 410 / 592 | 422 | 0 | .0815 |
| SANA-Sprint | 697 / 723 | 6196 | 10.17 | .1360 |

A fresh fit using the frozen foreground assets and Ground tables reproduced all 2,080 main heuristic PNGs byte for byte. [Checks](checks.sh) replay the tables, 120 sampled renders, eight portable programs and edits. All four offline viewers passed browser checks.

[Plans, scores and hashes](logs.zip?raw=true) · [Methods and commands](REPRODUCE.md)

Keep source credits from portable programs and galleries with adaptations. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Reference images come from SANA-Sprint.
