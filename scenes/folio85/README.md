# Folio · Learning how objects fit a scene

Folio borrows the location and lighting of an object that was removed from a training photograph. The object itself is generated from other sources. A foreground layer can be exchanged without replanning the rest of the image.

**The limitation is interaction.** Folio usually drew recognizable objects but often placed them poorly relative to one another. In the broad comparison, SANA-Sprint had the highest caption retrieval and aesthetic score.

[Open the scene inspector offline](lab.zip?raw=true) · [Browse the broad comparison](fresh.jpg) · [Try eight editable scenes](kit.zip?raw=true) · [Reproduce this run](REPRODUCE.md)

![First seed of every fifth pair, from masked scene to object replacement and independent replanning](sources.jpg)

## Try a controlled edit

Extract lab.zip and open lab.html. Choose one of 32 pairs and a seed. Toggle the measured position and lighting, then replace the subject. The rightmost preview shows the independently planned second prompt. The inspector reports the underlying photographic sources, object measurements and credits.

To edit the full-size examples, extract kit.zip, enter its directory and use Python 3.10.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-00.json --out bicycle.png
python draw.py --replay focus-00.json --toggle-light --out unlit.png
python draw.py --replay unlit.json --fit 0 --out independent.png
python draw.py --replay focus-00.json --fit .35 --out partial.png
python draw.py --replay focus-00.json --layer 0 --place .3 .55 .4 --out moved.png
```

To generate a fresh prompt with the same packages, use a full checkout of this branch. The kit supports replay and editing. New prompts require the indices and asset banks from the checkout. Start in `scenes/folio85`.

```bash
source env.sh
bash archives.sh
python draw.py "A bicycle in a snowy forest." --seed 42 --out example.png
python draw.py --replay example.json --toggle-background --out procedural.png
```

Each PNG has a JSON program. Inspect `backdrop.slots` for the category, original box and observed light. Compare `backdrop.fit.before` and `after` for the normalized centers and sizes. A scene with no usable match omits the fit record.

## What the experiment changes

[Joint fitting](joint_fit.py) records 3,739 observations from 1,350 masked COCO training scenes. [The planner](folio.py) assigns foreground objects to compatible locations in one scene and borrows broad colors from another. [The renderer](pigment.py) transfers part of the measured illumination to independent donor materials and articulated figures. All heuristic training, planning, rendering and replay run on CPU with no neural models. SANA-Sprint and neural scoring run separately.

| Method | Intervention |
|---|---|
| Ground | Earlier renderer with procedural scenery |
| Stage | Earlier four-source photographic blend and group placement |
| Cast | Suppress extra inferred subjects when a named object is present |
| Region | Use Cast's foreground with a two-source painted background |
| Fitted | Move and resize Region's foreground to match observed instances |
| Folio | Add instance lighting, soft shadows and a shared color curve to Fitted |

On 192 broad images the planner found at least one match in 171 images and matched every layer in 126. It matched 222 of 324 layers in total. Scenery begins with 160 px masked observations. The intermediate paint filter works at 144 px, so the final canvas size overstates the available background detail.
## Broad benchmark

[All prompts and both seeds](fresh.zip?raw=true) · [Prompt list](holdout.json) · [Paired intervals](results.json)

Every method received the same 96 new prompts with two common seed integers. The sample contains 24 Flickr8k test captions, 24 T2I-CompBench complex prompts and 48 COCO validation captions. All outputs are 1024 × 1024. SANA-Sprint 1.6B runs one BF16 step. Correct caption means first among 96 under CLIP. Detection requires every eligible named category, with 38 eligible prompts. Seed distance is cosine distance in CLIP image space. It can rise when content becomes less stable.

| Method | Correct caption / 192 | CLIP cosine | Aesthetic proxy | All targets / 76 | Seed distance |
|---|---:|---:|---:|---:|---:|
| Ground | 71 | .2502 | 5.820 | 67 | .107 |
| Stage | 89 | .2513 | 4.945 | 66 | .142 |
| Cast | 72 | .2482 | 5.724 | 66 | .105 |
| Region | 84 | .2474 | 4.848 | 65 | .143 |
| Fitted | 81 | .2498 | 4.954 | 67 | .148 |
| Folio | 86 | .2498 | 5.074 | 68 | .149 |
| SANA-Sprint | 190 | .3171 | 6.380 | 76 | .094 |

Versus Stage, Folio gained .129 on the aesthetic proxy (95% paired bootstrap interval +.019 to +.238). Retrieval shifted by −1.6 percentage points (−8.3 to +5.2). Against Ground, Folio improved retrieval by 7.8 points (+.5 to +15.6) and lost .746 on aesthetics (−.884 to −.613). Folio retrieved 16/48 Flickr, 17/48 complex and 53/96 COCO captions. SANA-Sprint retrieved 47, 48 and 95.

The [coverage audit](coverage85.json) found every evaluated broad target in Folio's plans. Eight of 80 target instances were missing under the detector. Among the 56 broad images where Folio planned a person, caption retrieval succeeded 12 times for Folio and 56 for SANA-Sprint. On the remaining 136 it succeeded 74 and 134 times. These subsets depend on the planner and are exploratory.

## What improved and what broke

[Placement results](position.json) · [Two-category gallery](natural.zip?raw=true) · [Example sheet](natural.jpg)

Absolute location and relative arrangement tell different stories. Across 72 category and image combinations in 54 validation prompts, mean detected box IoU rose from .146 for Stage to .182 for Folio (difference +.037, interval +.011 to +.065). SANA-Sprint reached .240. The Fitted versus Region difference was only +.008 (−.019 to +.035), so that gain cannot be attributed confidently to the placement operation alone. Alternative viewpoints can also score poorly against a single reference box.

The separate two-category test uses 16 new validation images with two seeds. All 16 include a person. The small sample reflects the limited supply of unused validation IDs and should be interpreted narrowly.

| Method | Both detected / 32 | Both and close relative geometry / 32 |
|---|---:|---:|
| Ground | 28 | 14 |
| Stage | 30 | 13 |
| Cast | 30 | 9 |
| Region | 30 | 12 |
| Fitted | 28 | 3 |
| Folio | 29 | 6 |
| SANA-Sprint | 31 | 19 |

Fitted changes only positions and scale from Region. The number of close arrangements fell by nine, or 28.1 percentage points (−53.1 to −6.3). Folio retained both requested classes in every plan. The main error on these examples is how the subjects relate to one another.

In an [exploratory follow-up](group85.json) I compared [the same images](together.jpg) with two changes to Folio. Moving the layers together recovered two close arrangements (8/32). Skipping the transfer recovered four (10/32). Both intervals for the gain include zero. The interventions affected 38 broad images. Across all 192 outputs, the corresponding retrieval counts were 86 and 87 versus 86 for Folio. Both reduced the aesthetic proxy. These tests reuse the prompts and do not establish a new winner.

## Editing and visual review

[Swap examples](switch.jpg) · [All paired prompts](focus.zip?raw=true) · [Strict test](exchange.json)

Each of 32 authored pairs changes the subject while keeping the setting. Two seeds give 64 trials per method. Assignment uses the combined CLIP scores of both images. Preference requires each image to favor its own caption. Exclusive detection requires the correct subject and absence of the alternative in each image. Strict combines preference and exclusive detection.

| Method | Assignment | Preference | Exclusive detection | Strict |
|---|---:|---:|---:|---:|
| Ground | 61 | 55 | 37 | 33 |
| Stage | 59 | 51 | 42 | 37 |
| Cast | 64 | 57 | 40 | 38 |
| Region | 64 | 57 | 34 | 33 |
| Fitted | 64 | 60 | 40 | 40 |
| Folio | 64 | 62 | 45 | 44 |
| SANA-Sprint | 64 | 63 | 53 | 53 |
| One-layer swap | 64 | 59 | 42 | 40 |

The extra swap diagnostic starts with Folio's first scene and inserts just the second subject. One donor selection needed a seed retry because it shared a scene source. The original image hashes all matched. Fixed placement permits implausible results, for example a large object occupying the slot of a small one. Independent generation and the controlled edit answer different questions.

In my [shuffled thumbnail review](quality.zip?raw=true), I rated 5/24 images coherent for both Ground and Folio and 24/24 for SANA-Sprint. In a separate [subject matching review](review.zip?raw=true), I picked the correct side in 15/16 Ground cases with one unclear, and 16/16 for Folio and SANA-Sprint. These are assistant judgments. Style can reveal the renderer and there was no independent human review. See the [coherence grades](quality.json) and [subject ratings](review.json).

## Novelty and source dependence

Across 224 broad and composition outputs per method, all hashes were unique and there were no [near-duplicate output pairs](repeat.json) below 0.05 RMSE on 32 × 32 RGB thumbnails. The same test against [all 2,986 registered training photos](novelty.json), including reflections, found no full-image near matches. Folio's smallest distance to a training photo was .101. This cannot rule out source reuse under transformations or assess overlap with SANA's own training data.

Local detail tells a different story. Folio selected 289 unique scenery photographs across 448 uses. In 32,846 informative background patches, 50.3% correlated at least .95 with a warped source and 1.6% reached .995. Stage recorded 33.7% and 4.1%. The nearest registered photo was one of the selected scenery sources in 66/224 Folio images versus 9/224 for Stage. For [foreground materials](local.json) before placement, Folio recorded 64.7% and 28.0% on a separate patch grid. These are substantial dependencies on existing imagery.

## Runtime and reproducibility

[Matched timing](compare.json) covers the same 24 requests per method including PNG writes. The host had an NVIDIA L4 24 GB and AMD EPYC 9254 with 5.1 CPU cores of quota. Heuristics used CPU only. Cost estimates use mean request time at $0.69/hour for the whole machine. They exclude loading, training, scoring and idle time.

| Method | Median / p95 ms | Peak RSS MiB | Allocated GPU GiB | USD per 1,000 |
|---|---:|---:|---:|---:|
| Ground | 420 / 611 | 440 | 0 | .0858 |
| Stage | 401 / 542 | 447 | 0 | .0806 |
| Cast | 371 / 454 | 439 | 0 | .0727 |
| Region | 355 / 445 | 446 | 0 | .0696 |
| Fitted | 340 / 424 | 443 | 0 | .0657 |
| Folio | 357 / 428 | 445 | 0 | .0684 |
| SANA-Sprint | 680 / 692 | 6454 | 10.17 | .1318 |

Starting with the frozen Ground tables and earlier assets, a clean refit reproduced all 2,112 main heuristic PNGs byte for byte. [The release checks](checks.sh) recompute the tables, verify 144 sampled renders and replay eight portable examples. They also verify that switching off Folio's light recovers Fitted and undoing the position transfer recovers Region on the bicycle example. All four viewers passed offline browser checks.

[Plans, scores and hashes](logs.zip?raw=true) · [Reproduction guide](REPRODUCE.md)

Keep source credits from portable programs and galleries with adaptations. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Reference images come from SANA-Sprint.
