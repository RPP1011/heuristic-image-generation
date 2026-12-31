# Contrast · Experiment 59

**One photo per object is a hard baseline to beat.** Blending two registered photos across the entire object removes some obvious breaks. It improved the automatic aesthetic score over a straight splice, but it kept almost all the fine detail of the first input. On the broad test, the single-source control had the highest heuristic caption retrieval and aesthetic scores. All seven variants are far behind one-step SANA-Sprint.

[Source inspector](studio.zip) · [Full-size examples and programs](examples.zip) · [All broad prompts](gallery.zip) · [Two-object test](focus.zip) · [Vocabulary test](natural.zip) · [Reproduce](reproduce.md) · [Measurements](results.json)

Download and unzip each viewer, then open the HTML file offline. The inspector shows the two registered sources, the old split and the new blend for each of 48 nouns and two seeds. Slide between source A and the result. The galleries contain 208 px previews for every method and seed. The example archive includes six lossless 1024 × 1024 PNGs, their editable programs and source attribution.

## Run and edit

In a checkout of [experiment/contrast59](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/contrast59), keep the sibling experiments.

```bash
cd scenes/contrast59
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
python draw.py "A red lifesaver to the left of a gray chair." --seed 759089071 --out ring.png
python draw.py --replay ring.json --layer 0 --tone blue --out blue.png
python draw.py --engine single --case 0 --set fresh --out cat.png
bash checks.sh
```

Default engine `whole` uses supplied names. For the learned vocabulary use `--engine contrast`. Each JSON program records recognized phrases, geometry, donor IDs, transformations and credits. Replaying a program fixes its layout and sources. Replanning after editing a caption can change other objects.

## What was tested

The system matches phrases, plans a setting and object slots, selects masked training regions, aligns them, then transforms and composites the layers. The earlier pose route still handles supported interactions. The generator uses no neural networks, pretrained embeddings, evaluator feedback or selection among generated samples. It uses annotated groups, engineered rules and **photographic material**. It does not infer all visual features from pixels alone.

* **Blind** uses the [previous caption learner](../graft58/name.py). **Contrast** learns a phrase score on the original 80 COCO classes and transfers it to 740 additional groups with the new class names withheld. **Matched** relaxes acceptance to equal Blind's phrase count. This is an exploratory follow-up after seeing vocabulary counts. All three use the straight splice.
* **Named** supplies 1,122 unambiguous phrases and uses the straight splice. **Single** keeps the first source and its aspect ratio. **Whole** uses the same plan and pair as Named, retaining the first source's detail while mixing broad shading, some intermediate structure and shape. **Transfer** combines Contrast's vocabulary with Whole's renderer. These changes affect ordinary layers. The pose route is fixed.
* **SANA-Sprint** uses the same text and integer seeds at 1024 × 1024, one step, BF16. There are 240 prompts × two seeds × eight methods = 3,840 PNGs. The three prompt sets answer different questions.

## Broad held-out test

48 [PartiPrompts](https://github.com/google-research/parti) and 48 COCO validation captions, without a supported-noun requirement. Retrieval counts how often OpenCLIP ranks the requested caption first among all 96 captions. The aesthetic score is a LAION predictor. Seed distance is one minus image cosine similarity. The final column measures median maximum cosine similarity to 3,027 training photos in the appearance cache. Larger seed distances can reflect mistakes. Lower whole-photo similarity alone cannot establish novelty.

| Method | Parti /96 | COCO /96 | Total /192 | Aesthetic | Alignment | Seed distance | Nearest photo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Blind | 27 | 37 | 64 | 5.048 | 0.238 | 0.133 | 0.726 |
| Contrast | 21 | 37 | 58 | 5.231 | 0.237 | 0.146 | 0.728 |
| Matched | 21 | 34 | 55 | 5.002 | 0.235 | 0.130 | 0.712 |
| Named | 26 | 45 | 71 | 5.233 | 0.241 | 0.134 | 0.725 |
| SANA-Sprint | 96 | 93 | 189 | 6.514 | 0.317 | 0.084 | 0.750 |
| Single | 29 | 45 | 74 | 5.385 | 0.243 | 0.156 | 0.722 |
| Transfer | 21 | 36 | 57 | 5.319 | 0.234 | 0.151 | 0.734 |
| Whole | 27 | 44 | 71 | 5.327 | 0.240 | 0.137 | 0.727 |

Whole and Named both got 71/192. The paired 95% interval for the difference is −3.6 to +3.6 percentage points. Whole gained 0.094 aesthetic points over Named [0.029, 0.159] but lost 0.058 against Single [−0.107, −0.009]. The retrieval difference between Whole and Single remains uncertain [−6.3, +3.1 percentage points]. Whole trailed Sprint by 61.5 points [52.6, 69.8]. Each method had 192 distinct PNG digests. We did not collect human judgments.

On the 80 eligible COCO outputs, Faster R-CNN detected all requested classes at 0.5 confidence on 65 Whole, 68 Single and 76 Sprint results. For the 26 multi-class outputs those counts were 18, 21 and 24. Detection does not check relationships.

![Every twelfth broad prompt, first seed](gallery.jpg)

## Naming and composition

| Method | Exact synonyms / accepted | Distinct groups named correctly | Target linked /48 natural | Natural retrieval /96 | Controlled retrieval /192 | Both objects in place /192 |
|---|---:|---:|---:|---:|---:|---:|
| Blind | 353/645 | 343 | 30 | 42 | 34 | 13 |
| Contrast | 94/127 | 94 | 4 | 33 | 11 | 4 |
| Matched | 285/645 | 282 | 23 | 42 | 31 | 17 |
| Named | 1122/1122 supplied | 734 | 48 | 31 | 66 | 32 |
| Single | supplied | 734 | 48 | 45 | 86 | 29 |
| Whole | supplied | 734 | 48 | 38 | 76 | 27 |
| Transfer | 94/127 | 94 | 4 | 34 | 16 | 2 |
| SANA-Sprint | — | — | — | 88 | 161 | 101 |

The 48 natural captions intentionally include new names or synonyms. A correct link only shows that the intended group entered the plan. Correctly linking every target still left Whole behind Blind on caption retrieval. The stricter phrase rule improved exact precision from 54.7% to 74.0%, but the equal-budget follow-up fell to 44.2%. Exact matching misses useful terms outside the synonym list. [Validation evidence](vocabulary.json) separately counts positive, negative and unannotated group predictions across 4,809 images. Most predictions lack either label.

The controlled prompts cross two unfamiliar nouns and two colors with a fixed familiar gray object in 24 blocks. Both objects must rank first against 54 labels in the appropriate left and right crops. This is a noisy composition proxy. Even Named's best heuristic count of 32 leaves 160 failures. See [controlled examples](focus.jpg) and [natural examples](natural.jpg).

## What survives blending?

[Surface measurements](surface.json) cover 21,586 shared interior tiles across 96 first-object layers, before tint and placement. For each layer we count 8 × 8 tiles within five RGB levels RMS of either registered photo. The average share drops from 89.1% for the straight splice to 11.8% for Whole. Yet the cosine similarity between the high-pass residual of the output and that of source A rises from 0.541 to **0.998**. Changing low frequencies makes the raw pixels different while carrying over source texture. Whole is a photo-based composite. Single directly reuses a source.

## Resource measurements

One Ryzen 7 7700 host with an RTX A4500. Times cover planning or inference through PNG output, excluding loading, fitting and judging.

| Broad method | Median / p95 ms | Peak process RSS | Peak GPU allocation |
|---|---:|---:|---:|
| Single | 129 / 175 | 231 MB | 0 |
| Whole | 157 / 223 | 237 MB | 0 |
| SANA-Sprint | 516 / 620 | 6.61 GB | 10.92 GB |

CPU methods ran concurrently and part of the reference overlapped GPU evaluation of completed CPU images. Treat latency as observed, with no isolated speed claim. At the host rate of $0.19/hour, serial time alone corresponds to about $0.007, $0.008 and $0.027 per 1,000 outputs at those medians. These estimates omit idle time and setup. The heuristic methods can run without renting a GPU.

## Source credit

COCO and LVIS annotations under CC BY 4.0. Adapted photographs under CC BY and CC BY-SA 2.0 as marked. Source lists include [base](../motif/sources.json), [pose](../stencil/wardrobe.json) and [additional regions](../graft58/extra_sources.json). Keep photo credits with the images. Generated composites use CC BY-SA 2.0. SANA-Sprint reference outputs are identified separately.
