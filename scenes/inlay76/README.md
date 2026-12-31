# Inlay · editable drawings built from reusable masks

**Explicit placement helped more than recombining parts.** On 32 additional spatial prompts with two seeds each, placement alone raised the number of images where each half favored the intended noun from 33 to 55 of 64. The remaining gap on general image generation is much larger. SANA-Sprint matched 176 of 192 broad captions. Our strongest heuristic variant matched 79, and the learned part decoder matched 67.

[Download the offline editor](kit.zip?raw=true) · [Broad gallery](fresh.zip?raw=true) · [Spatial gallery](natural.zip?raw=true) · [Replication](REPRODUCE.md)

![Offline editor with the currently selected whale part outlined](studio.jpg)

## Edit a drawing

Extract the kit and open `studio.html` in a browser. Choose one of 852 subjects and three source designs. Click a part to move it, replace its mask, rotate or reflect it, change its color, or hide it. Toggle rectangles to see how much of the drawing the boxes alone explain. Save the program as JSON. Browser rasterization is approximate. Run these commands inside the kit for the Python decoder.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py whale --seed 41 --method cross --out whale.png
python draw.py --replay whale.json --part 0 --color e51010 --move 3 -2 --out edit.png
python draw.py --replay studio.json --out from-browser.png
```

The last command assumes the browser export has been copied into the kit. The kit renders transparent 144 × 144 objects. It needs no source drawings, GPU, neural library or network. For full scenes, use a checkout of this branch and run the following in `scenes/inlay76` on Linux with Python 3.10.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
bash archives.sh
python scene.py "a bee on the left of a key" --method inlay --seed 46 --out bee.png
python scene.py --case 12 --method catalog --out catalog.png
python scene.py --case 12 --method inlay --out parts.png
python scene.py --group confirm --case 8 --method pair --out pair.png
```

Each command saves a 1024 × 1024 PNG and a JSON scene record. The renderer also uses previously learned scene layouts, procedural backgrounds, pose skeletons and recombined photographic assets. Only matched illustration layers use the new decoder. Unsupported prompts can produce unrelated collages or empty backgrounds.

## What was learned

The learner decomposed 2,556 drawings into 66,049 colored regions. For each of five subject families it learned 128 soft masks from the **other four** families. Rotating and reflecting these gives 1,024 choices per region. An object program is an ordered list of boxes, BGR colors and oriented mask IDs. The median sampled program uses 22 parts. For example, mask 116 with orientation 6 is stored as 884.

The box positions, palette, drawing order and mask choices come from an observed drawing of that subject. Family exclusion tests whether other categories supply useful local shapes. It does not test invention of an unseen subject, and the parts have no semantic names. The whale's belly and the guitar's neck show seams where the masks fit poorly.

![Eight selected subjects at the same scale across original designs, color boxes, learned masks and blended parts](parts.jpg)

| Isolated object test | Correct first of 852 | Top five | Median source silhouette IoU | Median nearest drawing RMSE |
|---|---:|---:|---:|---:|
| Fluent only | 373 | 621 | — | — |
| Catalog, sampled original | 428 | 659 | — | — |
| Blocks, rectangles only | 93 | 207 | .826 | .136 |
| Inlay, shared masks | 291 | 488 | .910 | .055 |
| Cross, two designs | 268 | 466 | .869 | .080 |

OpenCLIP identified 198 more subjects with learned masks than with rectangles. The gain was 23.2 percentage points with a paired 95% bootstrap interval of 20.1 to 26.4 points. Blending corresponding parts changed 844 of 852 objects and lowered recognition by 2.7 points. The nearest source still had the original subject label for 837 of 852 objects in both learned variants. This is substantial source dependence. [All object scores](isolated_rows.json) · [Mask learning](learning.json)

## Broad test

The 48 DrawBench and 48 COCO validation prompts each use two seeds. All eight methods rendered the same requests. Neural models only supplied the independent reference and external scores. No best-of sampling or reranking was used. The two galleries above contain all 2,304 primary outputs as compressed previews. Unzip each separately and open `viewer.html` to inspect a prompt, seed, layout, program trace and credits.

| Method | Caption first / 192 | DrawBench / 96 | COCO / 96 | All targets / 84 | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 71 | 25 | 46 | 68 | 5.422 | .118 |
| Glaze | 72 | 30 | 42 | 39 | 5.619 | .090 |
| Align | 71 | 29 | 42 | 39 | 5.612 | .090 |
| Catalog | 79 | 35 | 44 | 50 | 5.676 | .103 |
| Blocks | 53 | 19 | 34 | 27 | 5.334 | .102 |
| Inlay | 67 | 28 | 39 | 32 | 5.630 | .109 |
| Cross | 75 | 31 | 44 | 33 | 5.615 | .107 |
| SANA-Sprint | 176 | 86 | 90 | 80 | 6.437 | .103 |

Joint uses the older photographic and procedural system. Glaze adds one illustration style. Align overrides the grid for explicit two-object directions on active scenes. Catalog samples among three source styles. Blocks, Inlay and Cross use that same selection with the corresponding operations above. The latter five methods share the same layer geometry. Illustration substitutions were active on 132 of 192 broad images.

Caption retrieval ranks all 96 candidate texts using OpenCLIP. The detector checks all targeted categories at 0.5 confidence for 42 eligible prompts. Photo-trained detectors may penalize illustration. Seed distance is one minus embedding cosine similarity. Each arm produced 288 distinct primary PNGs. Inlay had seven pairs below the near-duplicate threshold, Sprint had none. Neither metric establishes originality. Compared with Catalog, Inlay lost 6.25 points of retrieval (95% interval −10.4 to −2.6). It beat Blocks by 7.3 points (+2.1 to +13.0).

![Every twelfth broad prompt, first seed](fresh.jpg)

## Where composition improved

For each spatial caption, score the two requested image halves independently against both nouns. **Both** requires each half to favor the intended noun over its partner. **Named** requires both to rank first among all 43 test nouns. The latter helps catch false positives from a missing subject. Review is my label-hidden visual check of the first seed at thumbnail size, with object identity and direction required. It is a single assistant judgment, and styles can reveal method identity.

| Spatial method | Both / 96 | Named / 96 | Review / 48 | Caption first / 96 |
|---|---:|---:|---:|---:|
| Joint | 57 | 18 | — | 53 |
| Glaze | 54 | 22 | 22 | 59 |
| Align | 76 | 32 | 35 | 62 |
| Catalog | 76 | 36 | 35 | 63 |
| Blocks | 67 | 12 | — | 41 |
| Inlay | 73 | 29 | 34 | 59 |
| Cross | 72 | 27 | — | 57 |
| SANA-Sprint | 47 | 38 | 22 | 93 |

The grid change alone improved Both by 22.9 points (95% interval +13.5 to +33.3). Sprint often integrated subjects into a single object or placed one inside the other. These can be plausible pictures while failing a literal half-image test. Our hard separation favors that metric. [Review sheets](review.zip?raw=true) · [Ratings](review.json)

### Follow-up on 32 different prompts

After the review, I tested two extensions to the placement rule. Reflow also repositions existing skeletons and photographic objects. Pair independently plans each noun phrase, then composes the results. Reference images were regenerated for these prompts. These 320 outputs are separate from the primary test.

| Method | Both / 64 | Named / 64 | Caption first / 64 |
|---|---:|---:|---:|
| Glaze | 33 | 12 | 45 |
| Align | 55 | 24 | 47 |
| Reflow | 55 | 21 | 42 |
| Pair | 56 | 23 | 44 |
| SANA-Sprint | 38 | 29 | 61 |

Align gained 34.4 points over Glaze on Both (+18.8 to +50.0). Pair's additional 1.6 points over Align were inconclusive (−4.7 to +7.8). On the 20 images involving a human noun, Pair passed Both 17 times and Named zero times. Inspect case 8 for a distorted figure, or case 12 for a table represented by a plate of food. Better placement alone cannot fix recognition. [Follow-up sheets](confirm.zip?raw=true) · [Paired scores](follow.json)

## Runtime and evidence

The single-worker check used the first seed on every fourth broad prompt, including PNG writes. The same host provided a Xeon Gold 6133 with 6.8 CPU quota, 31 GB RAM quota and an RTX A4000 16 GiB. Our CPU path used no GPU. The reference used one BF16 step. Timing varied with host load. The dollar projection applies $0.25 per hour to **mean** latency, excluding setup, storage and evaluation.

| Method | Median / p95 ms | Peak process RSS | GPU allocation | USD per 1,000 |
|---|---:|---:|---:|---:|
| Align | 695 / 931 | 385 MiB | 0 | .0483 |
| Catalog | 639 / 1,002 | 385 MiB | 0 | .0450 |
| Inlay | 700 / 2,084 | 391 MiB | 0 | .0768 |
| Cross | 992 / 1,608 | 389 MiB | 0 | .0693 |
| SANA-Sprint | 853 / 892 | 6.37 GiB | 10.17 GiB | .0606 |

[Primary scores and intervals](results.json) · [Logs and hashes](logs.zip?raw=true) · [All runtimes](compare.json) · [Duplicate audit](repeat.json) · [Reproduce](REPRODUCE.md)

Keep [the notices](NOTICES.txt) with the programs and example adaptations. Microsoft Fluent Emoji uses MIT terms, Twemoji graphics by Twitter and contributors use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and Noto Emoji SVG uses Apache 2.0. The galleries credit source photos. COCO and LVIS annotations are CC BY 4.0. Adapted photographic work retains [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). SANA-Sprint supplies the comparison images.
