# Consensus · Which parts of an object survive composition?

A new non-neural ranker finds examples that look typical of a category. A separate rendering change preserves more of one example's outline. Together they improve the count of correctly reversed spatial pairs from **31 to 40 of 64** in a controlled test. The effect on general captions is small and uncertain. SANA-Sprint still leads **187 to 85 out of 192** on broad caption retrieval.

![Two source images, deformation, fusion, placement and final scene with detector scores](stages.jpg)

Every eighteenth requested prop in the two-category set, starting at zero. Numbers are detector confidences. [Explore all source crops](classes.zip?raw=true) · [Broad gallery](fresh.zip?raw=true) · [Two-category gallery](natural.zip?raw=true) · [Reversal gallery](focus.zip?raw=true)

Unzip the source explorer and open `classes.html` offline. Choose a category, inspect the strongest competitor and compare class ranks with detector confidence and use counts. The other archives each contain `viewer.html`. Toggle the seed or paired caption, overlay the layout and open the trace for source IDs and mixing weights. All four viewers were tested offline in Chromium.

## Draw and edit

Unpack [kit.zip](kit.zip?raw=true) and run these commands from its directory with Python 3.10. It contains eight self-contained examples.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-00.json --out left.png
python draw.py --replay focus-00.json --reverse --out right.png
python draw.py --replay right.json --reverse --out restored.png
python draw.py --replay focus-00.json --layer 0 --surface alloy --shape-mix .55 --palette-mix .6 --out blend.png
```

For **new prompts** use a checkout of this branch with the same packages, starting in `scenes/consensus82`.

```bash
source env.sh
bash archives.sh
python draw.py "A cat is to the left of a backpack." --seed 42 --out test.png
```

This example selects cat annotations 46887 and 47340, then backpack annotations 1167065 and 1169123. The location rule puts the cat at x = 0.254 and the backpack at x = 0.742. The PNG has a portable JSON companion. Reversing a saved plan keeps its sources fixed. A new caption reruns the whole selector. [CLI](draw.py) · [Reproduction and scoring](REPRODUCE.md)

## What changed

- **Enact** is the [previous generator](../enact81/README.md). Its language, body, pose, layout and scenery decisions stay fixed across variants.
- **Ranked** uses [301 measurements](consensus_fit.py) of silhouette, edge orientation, brightness and color from 1,617 objects in 1,473 training photos across 79 categories. A ridge classifier and a similarity-weighted vote score each crop with its entire photo held out of fitting. Both orientations stay together. The correct category ranked first 34.0% of the time and in the top five 63.8%. The [selector](consensus.py) uses the within-class percentile of the true score minus the strongest competing score. It combines that evidence with caption overlap, compatibility between the two examples, aspect ratio, crop quality and seeded variation.
- **Shuffled** applies the same selector with percentiles permuted within each category. Both selectors apply only to those 79 object classes.
- **Anchor** keeps Enact's sources. The [surface renderer](alloy.py) reduces the first outline's weight from 38–62% to 16–23.2%. It transfers color and broad shading, mixes mid-scale edges according to local agreement and combines fine detail from both images. This operation applies to all prop layers.
- **Consensus** combines Ranked and Anchor. The generator and its training pipeline use no neural models. The reference and external judges run separately. Their predictions never enter the plans.

## Isolated evidence and finished scenes

The [source audit](source.json) detected 334/383 crops in the top quarter of each class and 298/383 in the bottom quarter. Averaging class differences equally gives **+10.6 percentage points** (95% bootstrap interval +5.3 to +16.1). Among 408 eligible layer occurrences, the second source was detected 374 times for Ranked and 352 for Shuffled. The paired difference is +5.4 points (+1.2 to +9.7). This establishes a signal in isolated examples.

| Detected out of 144 requested props | Enact | Consensus |
|---|---:|---:|
| First crop | 126 | 130 |
| Second crop | 124 | 132 |
| Second crop after deformation | 112 | 132 |
| Merged object | 114 | 119 |
| Styled and placed, alone on gray | 90 | 103 |
| Full scene, any matching detection | 123 | 118 |

The [paired gain](stages.json) after deformation is +13.9 points (+6.3 to +21.5). It drops to +3.5 after merging (−4.2 to +11.1) and −3.5 in the full scene (−11.1 to +4.2). Of 132 detectable deformed Consensus objects, 13 were lost on merging. Placement lost another 18 and recovered two. This leaves substantial work at the transition from a recognizable input to a recognizable rendering.

### Is the detector looking at the intended layer?

A [follow-up removal test](omission.json) rerendered each scene without the largest matching layer and then without any layer carrying that exact category. Of 118 positive Consensus detections, 80 substantially overlap the largest planned object's bounds. Only 60 both overlap and disappear when that instance is removed. Enact scored 66/144 on this stricter check. It penalizes scenes with legitimate duplicates.

In **19 of 118** cases the class was still detected after removing every layer with its label. In example 14-1 the extra laptop belongs to a separately named region layer (`region631`). In 16-0 the table itself already has food on it. Some cases may also be detector errors. A category label alone is an unreliable account of what each operation draws.

![All nineteen Consensus cases where the category still registered after its named layers were removed](absence.jpg)

This points to two specific follow-ups. Resolve duplicate names across the two source libraries before laying out a scene. Then learn which parts of a crop belong to the object, especially for support surfaces such as tables, so the program can place a single editable meal on a clear table.

## Head-to-head at 1024 × 1024

All systems received identical prompt strings and seed integers. There were two seeds per prompt. The single-step BF16 SANA-Sprint reference ran on the same host. Raw counts below include both seeds. Scores compare methods within this experiment. Each round draws different prompts.

| Broad test, 96 prompts | Caption first /192 | Mean cosine | Aesthetic proxy | Seed distance | All named targets /78 |
|---|---:|---:|---:|---:|---:|
| Enact | 80 | .2493 | 5.661 | .1147 | 68 |
| Shuffled | 76 | .2500 | 5.735 | .1092 | 69 |
| Ranked | 79 | .2503 | 5.753 | .1054 | 67 |
| Anchor | 86 | .2538 | 5.746 | .1082 | 69 |
| Consensus | 85 | .2523 | 5.770 | .1044 | 70 |
| SANA-Sprint | 187 | .3185 | 6.515 | .0889 | 76 |

Consensus's difference from Enact on top-one caption retrieval is +2.6 points (−3.1 to +8.3). Its aesthetic proxy improved by 0.109 (+0.043 to +0.176). The caption gap is particularly clear on the complex prompts, **14/48 versus 48/48**. Only 39 broad prompts support the automatic object presence check. A detected category says little about the action, attributes or arrangement.

| Two-category test, 48 prompts | Caption first /96 | Both present /96 | Geometry close /96 |
|---|---:|---:|---:|
| Enact | 47 | 76 | 24 |
| Shuffled | 45 | 74 | 24 |
| Ranked | 48 | 76 | 23 |
| Anchor | 49 | 67 | 21 |
| Consensus | 55 | 71 | 23 |
| SANA-Sprint | 93 | 89 | 43 |

Geometry uses relative displacement and scale against a single annotated interpretation. Missing classes fail. [Broad examples](fresh.jpg) · [Pair examples](natural.jpg) · [Scores with paired intervals](results.json)

In an exploratory [shuffled thumbnail review](quality.zip?raw=true), the assistant marked the main subjects coherent on **3/24** Enact, **3/24** Consensus and **23/24** reference previews. Of the remaining Consensus images, 17 looked fragmented or disconnected and four missed the subject. For example, the two black poodles prompt produced a person eating. The classifier can only rank examples for a proposed layer. It cannot repair an incorrect interpretation. [Individual grades](quality.json)

## Can one word reverse the composition?

![Eight fixed first-seed examples, each shown with opposite spatial instructions](switch.jpg)

The left image of each pair uses the printed caption and the right uses the alternate word. These constructed scenarios test explicit spatial operations. Both captions must have both requested categories detected and correctly ordered to pass the final column.

| Method | Both classes in both images /64 | Horizontal /32 | Vertical /32 | Both orders /64 |
|---|---:|---:|---:|---:|
| Enact | 32 | 14 | 17 | 31 |
| Shuffled | 33 | 16 | 15 | 31 |
| Ranked | 33 | 16 | 16 | 32 |
| Anchor | 39 | 19 | 19 | 38 |
| Consensus | 41 | 24 | 16 | 40 |
| SANA-Sprint | 51 | 24 | 11 | 35 |

All five planners moved the intended centers in the right direction on 62/64 trials. Consensus's paired advantage in correct rendered trials is +14.1 points over Enact (0 to +28.1), and +7.8 over SANA-Sprint (−9.4 to +25.0). Most of the improvement is already present with Anchor alone. A different readout, assigning the two CLIP captions to their images, favored SANA-Sprint 71.9% to 45.3%. The assistant chose the right image in 15/16 shuffled Consensus pairs and 14/16 for each other reviewed system, marking the remainder unclear. This small sample and the distinct styles limit that comparison. [Counts](counter.json) · [Shuffled panels](review.zip?raw=true) · [Responses](review.json)

## Diversity and reuse

All 288 natural-language outputs per method had distinct hashes and [no pairs below the near-duplicate cutoff](repeat.json). Different images can still share recognizable parts. Across 408 eligible prop layers, Consensus used [360 distinct source crops](usage.json) compared with Enact's 492. Among 138 objects with an unambiguous match between seeds, Consensus reused the exact same pair 20 times versus five for Enact.

Of 62,027 textured Consensus patches before placement, [28.9%](local.json) correlated at least 0.995 with one registered input. Enact's corresponding fraction was 20.0%. The classifier and outline changes concentrate reuse. Higher embedding distance between seeds than SANA-Sprint can also reflect errors. These tests do not establish comparable novelty or rule out matches to unseen training data.

## Resources and reproducibility

[24 matched single-image requests](compare.json) on an AMD EPYC 7F52 host with 10.2 CPU quota and an NVIDIA L4 24 GB. Costs use the mean measured runtime at $0.69/hour for the entire machine, excluding training, model loading, evaluation and idle time.

| Method | Median / p95 ms | Peak RSS MiB | GPU GiB allocated | USD per 1,000 |
|---|---:|---:|---:|---:|
| Enact | 547 / 732 | 418 | 0 | 0.1041 |
| Shuffled | 564 / 736 | 416 | 0 | 0.1050 |
| Ranked | 566 / 747 | 417 | 0 | 0.1058 |
| Anchor | 556 / 743 | 416 | 0 | 0.1051 |
| Consensus | 568 / 737 | 419 | 0 | 0.1061 |
| SANA-Sprint | 712 / 718 | 6426 | 10.17 | 0.1391 |

A clean refit and rerender reproduced all **2,080 CPU image hashes**. Separate checks reproduced the archived tables, eight portable examples and 120 selected CPU renders. The portable test edits placement and surface weights and verifies that reversing the layout twice recovers the original PNG.

[Plans, hashes and raw scores](logs.zip?raw=true) · [Reproduction guide](REPRODUCE.md) · [Check script](checks.sh)

Keep source credits from portable programs and galleries with adaptations. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The separate reference images come from SANA-Sprint.
