# Tableau · Learning where objects belong together

A CPU text-to-image experiment using whole arrangements from 99,384 captioned training scenes. The best broad score was **78/192** correct caption matches, compared with **73/192** for the old pairwise layout and **182/192** for SANA-Sprint. The gain over the CPU baseline is uncertain. Moving existing objects leaves much of the image quality gap untouched.

[Open the broad comparison](fresh.jpg) · [Open the object pairs](natural.jpg) · [Download the broad gallery](fresh.zip?raw=true) · [Download the pair gallery](natural.zip?raw=true) · [Reproduce](REPRODUCE.md)

Extract either gallery and open `viewer.html` offline. Select a prompt, switch seeds and toggle **Layout**. The trace identifies training images, matching words, visible area estimates, source crops and layer masks. The contact sheets sample every twelfth broad prompt or every sixth pair, always seed A. Previews are compressed. All evaluation uses the original 1024 × 1024 PNGs.

![Seed A for eight equally spaced pair prompts, with six CPU generators and the reference](natural.jpg)

## Try it

Download [kit.zip](kit.zip?raw=true), extract it and run these commands inside the extracted directory. Six editable programs include the photo data and credits needed for replay. No GPU or model downloads are required.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-00.json --out scene.png
python draw.py --replay natural-00.json --layer 0 --place 0.3 0.55 0.4 --out edit.png
python draw.py --replay natural-00.json --restore-layout --out baseline.png
```

For new prompts, use the full branch from `scenes/tableau78` with Python 3.10 and the same packages.

```bash
source env.sh
bash archives.sh
python draw.py "A bus coming up the street next to a car" --method consensus --seed 42 --out bus.png
python draw.py --case 0 --group natural --method tableau --out pair.png
```

The CLI writes a PNG and a JSON program. In the second example, the layout comes from COCO training image 18661. The bus matches slot 1, the car slot 0. Coordinates and extents are normalized to the canvas. The source boxes, alternatives and scoring terms are in `layout`. An edit records the original choice and the new placement. The source layout supplies no pixels.

## What changed

The [index](fit.py) links 523,759 boxes from 80 COCO classes with 4,147 caption terms. [Retrieval](tableau.py) maximizes matching object count, then scores caption word overlap using inverse document frequency and caption frequency, rewards large subjects and penalizes extra slots. Instances of the same kind match in descending source area. A reflection aligns the proposal to the existing left-right order. A common scale and translation frame the group. The old [renderer](alloy.py) supplies the same actors, photo sources and background for all variants. This experiment changes layout and scale. Pose and environment are selected separately.

- **Joint** fits learned pairwise relations with visibility constraints.
- **Labels** samples one of the top three training layouts without caption terms. **Caption** adds the words from the prompt.
- **Consensus** blends 30% of the selected layout with 70% of a coordinate-wise median over up to seven compatible proposals.
- **Tableau** compares proposals and variations in spread and blending. It penalizes occlusion, small visible area, scale changes and deviations from the central arrangement.
- **Medoid*** selects one real layout with the least total disagreement in pairwise displacements and relative sizes. The three-object diagnostic below motivated this additional test before image scoring.

All five alternatives keep Joint when fewer than two slots can be matched. Partial matches constrain only some objects. The framing policy can also reposition remaining layers. The generator uses no neural model for planning, selection or rendering.

## Head-to-head results

The broad set contains 24 DrawBench prompts, 24 T2I-CompBench complex prompts and 48 COCO validation captions. The pair set adds 48 separate COCO captions. Each method gets two seeds per prompt. The independent CPU rerun reproduced **1,728 of 1,728** PNG hashes. SANA-Sprint generated another 288 images using the same prompts and seed integers on the same host.

| Method | Broad top 1 /192 | Cosine | Aesthetic | Seed distance | All objects /74 | Pair top 1 /96 | Both /96 | Both + geometry /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint | 73 | 0.246 | 5.55 | 0.125 | 51 | 62 | 54 | 15 |
| Labels | 74 | 0.244 | 5.56 | 0.126 | 46 | 59 | 41 | 15 |
| Caption | 77 | 0.246 | 5.54 | 0.128 | 53 | 52 | 56 | 13 |
| Consensus | 78 | 0.246 | 5.56 | 0.124 | 55 | 55 | 53 | 22 |
| Tableau | 77 | 0.246 | 5.55 | 0.124 | 53 | 61 | 56 | 14 |
| Medoid* | 77 | 0.246 | 5.56 | 0.124 | 53 | 52 | 47 | 19 |
| SANA-Sprint | 182 | 0.316 | 6.53 | 0.085 | 69 | 92 | 83 | 34 |

Top 1 means the correct caption ranked highest among all 96 or 48 candidates under OpenCLIP. The next three columns are broad-set means. Aesthetic is a learned proxy. Greater seed distance can reflect mistakes. The broad detection test covers only 37 prompts with annotated targets. The last column requires both detections and plausible relative scale and displacement compared with one source photograph. It allows reflection and zoom. Other valid compositions can fail. See [definitions and limitations](REPRODUCE.md#what-the-scores-measure).

**Consensus vs Joint** gained 2.6 percentage points on broad retrieval (paired 95% interval −1.0 to +6.8) and 7.3 points on pair detection with geometry (−3.1 to +17.7). Its pair retrieval fell from 62 to 55. The broad gain came from six additional COCO hits and one fewer complex-prompt hit. The broad gap to SANA-Sprint was 54.2 points (44.8 to 63.5). This batch uses different prompts from [Weave](../weave77/README.md), so raw scores across experiments are not comparable.

## Did it learn scene structure?

[Three-object check](triads.json) supplies the actual three largest distinct classes in 1,513 other COCO validation scenes. The index contained exact class triples for 1,494. Each prediction gets a single horizontal reflection for the whole scene. Lower error is better. All three relations must pass for a close scene.

| Input | First match error | Medoid error | All close, first | All close, medoid |
|---|---:|---:|---:|---:|
| Labels only | 0.515 | 0.475 | 87 | 130 |
| Correct caption | 0.538 | 0.459 | 89 | 155 |
| Shuffled caption | 0.600 | 0.491 | 61 | 100 |

Caption-conditioned medoids reduced error by 0.0152 relative to labels alone (95% interval 0.0070 to 0.0237). The first match got worse. Even with the right nouns and the better rule, only 10.4% of triples passed. This tests layout in isolation. It supplies labels that the end-to-end generator has to infer.

[Layer diagnostics](measure.json) show why the image results differ. Among 56 pair outputs with exactly one planned layer per named class, Medoid placed 36 close to the annotated geometry and Joint placed 27. In the rendered pair set, Medoid also left 47 layers over half hidden by the projection estimate, compared with nine before transfer and four with Tableau. Preserving visibility can weaken contact. In a [post hoc check](touch.json) of 20 action images, a relevant wrist or ankle came close to the prop in 14 Consensus images, four Joint images and three Tableau images. This proxy also counts accidental overlap.

## What still fails

In one [shuffled inspection](review.zip?raw=true) of 24 second-seed thumbnails, I judged 23 reference scenes coherent. For each of Joint, Caption, Medoid and Tableau, 17 images contained recognizable but broken or disconnected pieces and seven lacked the main content. None looked coherent to me. This small review excluded Labels and Consensus. The styles are easy to distinguish. See [ratings](review.json) for the individual decisions.

Only 66 of 192 broad images changed. Of the 105 misses shared by every CPU method, 83 had unchanged layouts. The program proposed no foreground for 26 images. Even choosing the best CPU rendering after seeing the correct answer would yield just 87/192 hits. A prompt asking for a Pomeranian in wrestling attire produced fruit and boots. The new layout index cannot supply a missing dog. A stronger next test would generate a joint proposal for the subject, its action and its supporting environment before selecting any crops.

[Novelty checks](repeat.json) found 288 distinct files per method and no near-duplicate pairs by the low-resolution test. Source reuse remains substantial. In [66,178 detailed surface patches](local.json), 62.6% correlated at least 0.95 with one of the registered donors, and 19.2% reached 0.995. This is a recombination system. Neither file uniqueness nor these checks establish originality relative to an unknown training corpus.

## Time and resources

One AMD EPYC 9254 host with a 5.1 CPU quota, 62 GB host RAM quota and one NVIDIA L4. The CPU methods use no GPU. Times include writing a PNG for 24 matching requests, with one worker and weights already loaded. The final column applies the $0.69/hour pod rate to mean time, excluding setup, scoring, storage and idle time.

| Method | Median / p95 ms | Peak RSS MiB | GPU GiB allocated | USD per 1,000 |
|---|---:|---:|---:|---:|
| Joint | 288 / 391 | 378 | 0 | 0.0548 |
| Labels | 292 / 429 | 392 | 0 | 0.0577 |
| Caption | 293 / 425 | 392 | 0 | 0.0584 |
| Consensus | 287 / 428 | 395 | 0 | 0.0577 |
| Tableau | 290 / 415 | 392 | 0 | 0.0574 |
| Medoid* | 293 / 425 | 396 | 0 | 0.0581 |
| SANA-Sprint | 689 / 729 | 6540 | 10.17 | 0.1348 |

[Scores and intervals](results.json) · [Raw plans, hashes and scores](logs.zip?raw=true) · [Timing](compare.json) · [Failure inventory](difficulty.json) · [Reproduction steps](REPRODUCE.md)

Retain source-photo credits in the portable JSON and galleries. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The separate reference images come from SANA-Sprint.
