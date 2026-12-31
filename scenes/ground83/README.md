# Ground · Can you remove the pizza and keep the table?

Ground learns when two names point to the same object and which pixels in a source crop belong to neighboring objects. In 714 validation cases where the planner proposed an extra instance under a different name, blocking it improved agreement with annotated counts from **73 to 497**. Texture repair is less reliable. It erases some of the intended object along with its neighbors.

On 96 fresh prompts with two seeds, the full system scored **67/192** on caption retrieval. The previous generator scored 69 and SANA-Sprint scored 186. The strongest result here is the more accurate object count in the plan. The complete system still produces visibly fragmented scenes.

[Open the offline layer lab](edits.zip?raw=true) · [Broad gallery](fresh.zip?raw=true) · [Two-category gallery](natural.zip?raw=true) · [Count and support gallery](focus.zip?raw=true) · [Reproduce](REPRODUCE.md)

![Each original surface, the repair, and both versions with the requested object](edits.jpg)

Unzip the lab and open `edits.html`. Toggle the foreground object and repair independently. The 16 scenes have two seeds each. Twenty of the 32 programs have a host repair mask. The preview above shows the first six such programs. In 33-0, hiding the generated pizza exposes a second pizza baked into the source photograph. Repair removes much of it. In 35-0, a different piece of cake remains visible. Photo annotations are incomplete.

## Run and edit

Extract [kit.zip](kit.zip?raw=true) and run from its directory in Python 3.10. The eight programs carry their assets and source credits. No GPU, neural model or external service is needed.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay focus-33.json --out scene.png
python draw.py --replay scene.json --layer 0 --toggle --out table.png
python draw.py --replay table.json --layer 1 --toggle-repair --out original.png
python draw.py --replay scene.json --layer 0 --place .63 .51 .32 --out moved.png
```

The first edit hides the foreground pizza. The second restores the underlying table texture. Both switches are reversible. For **new captions** use the same packages in a checkout of this branch, starting in `scenes/ground83`.

```bash
source env.sh
bash archives.sh
python draw.py "Two laptop computers side by side." --seed 42 --out computers.png
python draw.py "A red apple in a bowl." --seed 190 --out apple.png
```

The first example maps `region631` to laptop, suppresses a redundant laptop and an inferred keyboard, and positions two instances. Both use the same pair of source crops at this seed. The second selects a bowl and an apple. Its placement uses 513 observations of that pair. The printed trace and exported JSON expose the decisions, donors, mask operations and positions. Use `--method resolve` to apply the proposal changes alone.

## What was learned

- **Consensus** runs the [previous generator](../consensus82/README.md) unchanged as the control.
- **Resolve** uses [62 learned category links](links.json). It keeps the explicit subtype and suppresses a redundant general category suggested by the caption model. A separate hand-written rule restricts extra guesses in bounded requests such as “one”, “two” and “empty”.
- **Clean** uses [neighbor masks](ownership.py) to repair the two photographic sources before the usual deformation and fusion. [Texture repair](mend.py) interpolates nearby colors at three scales and samples fine detail from visible material.
- **Place** adds geometry to Resolve. It learns [relative centers and sizes](hosts.json) from overlapping boxes in training images. The composition rules select a supporting object, draw it first and fit one or more guests on top. They also separate explicitly repeated pairs.
- **Ground** applies all three changes. It is the default in this experiment so every operation is available for inspection.

### How well do the concepts transfer?

[Align](align.py) associates LVIS and COCO objects by polygon overlap on the same training photographs. In the held-out fifth of those photo IDs, 4,155 of 5,972 eligible instances from linked classes matched the predicted COCO category at mask IoU ≥ 0.65. The laptop link matched 525/583. Links can represent subtypes and annotation conventions. A jumpsuit sometimes covers most of a person, for example.

A separate [proposal audit](transfer.json) covers 25,014 COCO validation captions. The figures below are restricted to proposals the rules suppressed. Each comparison asks which planned count matches the number of annotated instances in the photograph.

| Reason for suppression | Decisions | Before | After | Paired change, 95% interval |
|---|---:|---:|---:|---:|
| Same object category | 714 | 73 | 497 | +59.4 points [+52.3, +66.1] |
| Other inferred extras | 1,149 | 343 | 472 | +11.2 points [+5.2, +17.2] |
| Combined | 1,863 | 416 | 969 | +29.7 points [+24.6, +34.6] |

Across the 96 broad prompts only one prompt triggered the duplicate rule. The proposal changes combined altered four of 192 images. The full system [changed 43](effects.json). Even a large benefit in affected cases has limited reach.

### How much does texture repair destroy?

[Isolated crop audit](isolated.json) on 184 qualifying training crops from 174 photos, using an external detector after generation.

| Detected | Original | Repaired | Paired change, 95% interval |
|---|---:|---:|---:|
| Intended class | 133 | 110 | −12.5 points [−17.6, −7.7] |
| Any labeled neighboring class | 93 | 40 | −28.8 points [−35.7, −22.3] |
| Intended class without a neighbor | 62 | 85 | +12.5 points [+7.2, +18.0] |

The loss in intended class detections matters in complete scenes too. Place got both objects detected 78 times in the two-category test. Adding repair reduced that count to 75. I would keep the duplicate check and leave automatic repair experimental.

## Can a prompt control the number and placement of objects?

![Fixed first-seed comparisons for count and support pairs](switch.jpg)

Each pair uses the same seed for both captions. Count requires exactly one and then two detections. Support requires the host in both images and the guest only in the second. The final column additionally requires the guest's center inside the host box. These tests cover explicit operations on known categories. An unrelated object can still be present in the “empty” image.

| Method | Planned counts /32 | Rendered counts /32 | Support /32 | Support with geometry /32 |
|---|---:|---:|---:|---:|
| Consensus | 20 | 13 | 15 | 9 |
| Resolve | 32 | 18 | 16 | 14 |
| Clean | 20 | 12 | 12 | 7 |
| Place | 32 | 16 | 15 | 15 |
| Ground | 32 | 16 | 13 | 13 |
| SANA-Sprint | — | 21 | 28 | 23 |

Resolve improved the rendered count score by 15.6 points versus Consensus (95% paired interval 0 to +34.4). Ground's improvement was 9.4 points (−9.4 to +31.3). The support geometry difference for Ground was +12.5 points (−9.4 to +34.4). These are small samples. The eight overlapping-category scenarios were selected to exercise the new rule.

In a separate [shuffled review](review.zip?raw=true) of those eight scenarios and eight support scenarios, the assistant judged both pictures satisfactory in 5/16 Consensus, 11/16 Ground and 16/16 reference pairs. Style can identify the method. [Selections](review.json) · [Detector counts and intervals](probe.json)

## Held-out natural language at 1024 × 1024

The broad comparison uses 24 Flickr8k test captions, 24 T2I-CompBench complex prompts and 48 COCO validation captions, each with two seeds. Only 35 COCO prompts support the named-target detector check. Cosine and caption rank use OpenCLIP. The aesthetic score is a proxy. Seed distance measures embedding change, which can include errors.

| Method | Caption first /192 | Cosine | Aesthetic | Seed distance | All targets /70 |
|---|---:|---:|---:|---:|---:|
| Consensus | 69 | .2489 | 5.696 | .1068 | 65 |
| Resolve | 68 | .2485 | 5.689 | .1066 | 65 |
| Clean | 68 | .2485 | 5.680 | .1066 | 65 |
| Place | 68 | .2483 | 5.692 | .1065 | 65 |
| Ground | 67 | .2481 | 5.672 | .1059 | 65 |
| SANA-Sprint | 186 | .3135 | 6.407 | .0881 | 70 |

Ground's retrieval difference from Consensus was −1.0 point (−2.6 to 0). It retrieved 11/48 Flickr captions, 12/48 complex prompts and 44/96 COCO captions. The reference retrieved 46, 48 and 92 respectively. In the [shuffled thumbnail check](quality.zip?raw=true) covering both natural sets, the assistant scored coherent main subjects in 4/24 Consensus, 5/24 Ground and 24/24 reference images. [Grades](quality.json)

| Separate two-category test | Caption first /96 | Both detected /96 | Relative geometry close /96 |
|---|---:|---:|---:|
| Consensus | 59 | 79 | 10 |
| Resolve | 59 | 78 | 10 |
| Clean | 58 | 75 | 10 |
| Place | 60 | 78 | 11 |
| Ground | 59 | 75 | 11 |
| SANA-Sprint | 93 | 84 | 25 |

All 288 natural-language images per method had distinct hashes and [no near duplicates](repeat.json) under the stated cutoff. Still, 27.3% of textured Ground patches had correlation ≥ .995 with one registered input before placement, compared with 29.8% for Consensus. Repairs change registration and can reduce measured correlation. These [local comparisons](local.json) cannot establish originality against the reference's unseen training set.

## Speed, cost and checks

[24 matched requests](compare.json) on the same AMD Ryzen 9 7950X host with an RTX 4090 24 GB. CPU methods use one worker. The SANA-Sprint 1.6B reference uses one BF16 GPU step. Measurements include PNG output. Cost estimates use mean elapsed time at $0.89/hour for the whole machine. Setup, training, evaluation and idle time are excluded.

| Method | Median / p95 ms | Peak RSS MiB | Allocated GPU GiB | USD per 1,000 |
|---|---:|---:|---:|---:|
| Consensus | 289 / 414 | 447 | 0 | .0746 |
| Resolve | 286 / 401 | 446 | 0 | .0719 |
| Clean | 308 / 463 | 447 | 0 | .0774 |
| Place | 285 / 405 | 446 | 0 | .0724 |
| Ground | 294 / 399 | 447 | 0 | .0762 |
| SANA-Sprint | 250 / 258 | 6237 | 10.17 | .0647 |

A clean refit reproduced all **2,080 CPU renders** byte for byte. The [check script](checks.sh) independently replayed the main tables, 120 selected renders, eight portable programs and reversible edits. All four viewers passed offline browser checks. Generation and training have no neural dependency. All neural evaluation and reference code runs separately.

[Scores and intervals](results.json) · [Plans, hashes and judgments](logs.zip?raw=true) · [Reproduction guide](REPRODUCE.md)

Keep source credits from portable programs and galleries with adaptations. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The separate reference images come from SANA-Sprint.
