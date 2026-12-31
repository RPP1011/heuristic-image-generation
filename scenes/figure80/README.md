# Figure · Drawing people from an editable skeleton

This experiment changes only the way the CPU generator draws people. Every variant gets the same prompt interpretation, placement, joints, colors, object surfaces and scenery. **Shading and clothing detail made the planned pose much easier for a detector to recover. Caption retrieval stayed weak.** Atelier ranked first for its own caption in 64 of 192 broad images. SANA-Sprint did so in 183.

![Five fixed poses with six drawing treatments](demo.jpg)

Each row uses one skeleton. Context is the previous renderer. Rig builds tapered limbs. Nearest fits one training outline, Blend fits five and Sculpt lights the resulting surfaces. Atelier adds cloth texture, folds, hems, hair and facial details. The fourth row shows how overlapping legs can still fuse. These five examples illustrate individual operations and are separate from benchmark selection.

[Full comparison sheet](fresh.jpg) · [Two-object sheet](natural.jpg) · [Broad gallery](fresh.zip?raw=true) · [Pair gallery](natural.zip?raw=true) · [Failure index](MISSES.md) · [Reproduce](REPRODUCE.md)

Unzip either gallery and open `viewer.html` offline. Switch between seeds and toggle Layout to inspect the skeletal target and planned object bounds. Expand the trace to see training annotation IDs and the context behind each decision. Every main benchmark output has a preview. The sheets take every twelfth broad prompt or sixth pair from seed A. All metrics use 1024 × 1024 source images.

## Edit a person

Download [kit.zip](kit.zip?raw=true) and run these commands in the extracted directory with Python 3.10. Six example programs include their source materials. Replaying them requires neither a model download nor a GPU.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-27.json --out original.png
python draw.py --replay natural-27.json --style blend --layer 0 --tip wrist0 720 140 --out edited.png
python draw.py --replay natural-27.json --layer 0 --place 0.3 0.55 0.4 --out moved.png
```

For a new prompt, use the same packages in a checkout of this branch, starting in `scenes/figure80`.

```bash
source env.sh
bash archives.sh
python draw.py "A man throwing a tennis ball on a court." --method atelier --seed 42 --out serve.png
```

This creates a PNG and an editable JSON program. The example infers a tennis racket from related captions, even though the user only mentions the ball. The person draws on COCO mask annotations 484684, 1260236, 508632, 1690053 and 257256. Edit the pose and the same outlines follow the new joints. The program can add an unwanted object or leave a prop floating.

## Where the improvement comes from

[Context](context.py) uses a sparse index of 118,287 training scenes to infer categories, pose cues and scenery. [Body fitting](bodyfit.py) builds a separate 3.4 MB library of 9,500 person masks from 8,277 training images. No person photograph pixels enter this library. Other objects still use registered photographic textures from earlier experiments.

[Drape](drape.py) compares 13 normalized joint positions in both orientations. It selects five distinct training images and excludes the scene's pose and object sources. A regularized moving least-squares warp transfers each outline to the common pose. A weighted blend of signed distances refines a geometric body. [Tailor](tailor.py) uses a depth estimate to shade the limbs and clothing. The local body canvas is 256 pixels square before scaling into the scene. All these operations run on CPU without neural models.

| Treatment | Silhouette IoU | Strict joint recovery | Either side assignment | Person found in pairs |
|---|---:|---:|---:|---:|
| Context | 69.6% | 44.7% | 51.0% | 36/48 |
| Rig | 64.2% | 49.7% | 67.4% | 41/48 |
| Nearest | 73.3% | 52.3% | 67.6% | 39/48 |
| Blend | 75.5% | 54.5% | 68.1% | 38/48 |
| Sculpt | same as Blend | 62.0% | 77.3% | 48/48 |
| Atelier | same as Blend | 80.1% | 85.2% | 48/48 |
| SANA-Sprint | — | — | — | 47/48 |

- [Outline accuracy](hold.json) uses 689 separate validation images with known joint locations. Blend gains 5.83 percentage points over Context, with a paired 95% interval of 5.53 to 6.14 points. This measures the outline given the pose.
- [Pose recovery](keypoints.json) uses the 86 complete scenes with exactly one planned actor. The last joint column allows a whole-body left-right label swap. [Mismatched targets](measure.json) placed at the same center and scale score 29.9% for Atelier. SANA-Sprint is free to choose its own pose, so there is no target skeleton to score.
- [Person recognition](people.json) uses a different detector on the 24 prompts that explicitly pair a person with another category, two seeds each. Atelier gains 25.0 points over Context, with a paired interval of 10.4 to 41.7. A single missed detection by the reference cannot establish superiority.
- [Exploratory control](factor_results.json) applies the same finishes to Rig without any learned outlines. Adding the full Atelier finish to Rig raises joint recovery by 18.9 points to 86.2%. Adding fitted outlines afterward changes it by −1.0 points, with an interval from −3.6 to +1.8. Both finished versions reach 48/48 person detection. On the 76 broad images containing actors, fitted outlines improve the aesthetic proxy by 0.100 and alignment by 0.0033, with one additional top-ranked caption.

## Head-to-head results

The [broad set](holdout.json) has 96 held-out natural-language prompts from Flickr8k, T2I-CompBench and COCO. A disjoint [pair set](natural.json) has 48 COCO prompts with two named categories. Each prompt gets two fixed seeds. The one-step BF16 reference and neural judges run in separate processes. No evaluator selects images or enters the CPU generation path.

| Method | Broad top 1 /192 | Alignment | Aesthetic | Seed distance | All targets /74 | Pair top 1 /96 | Both /96 | Close /96 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Context | 67 | .2475 | 5.693 | .1125 | 48 | 50 | 58 | 20 |
| Rig | 64 | .2468 | 5.640 | .1134 | 57 | 42 | 59 | 22 |
| Nearest | 63 | .2482 | 5.656 | .1171 | 61 | 42 | 57 | 20 |
| Blend | 62 | .2477 | 5.655 | .1162 | 60 | 43 | 55 | 20 |
| Sculpt | 65 | .2499 | 5.705 | .1145 | 63 | 46 | 67 | 22 |
| Atelier | 64 | .2498 | 5.735 | .1187 | 63 | 46 | 66 | 21 |
| SANA-Sprint | 183 | .3150 | 6.408 | .0971 | 72 | 88 | 82 | 29 |

Top 1 asks whether OpenCLIP retrieves the generating caption among all prompts in that set. Alignment, aesthetic proxy and seed distance use the broad set. All targets covers 37 broad prompts eligible for category checks. Both requires both pair categories at confidence 0.5. Close also requires relative placement and scale near the annotated example, which can penalize other valid layouts.

Atelier's broad detection gain over Context is **20.3 points** [9.5, 33.8]. Its top-1 change is **−1.6 points** [−5.2, 1.6]. Pair detection rises by 8.3 points [2.1, 15.6] while close placement changes by 1.0 point [−5.2, 7.3]. Intervals resample prompts with both seeds. No claim of parity follows from these proxies.

![Every sixth two-category prompt for seed A](natural.jpg)

## What still fails

**Caption specificity.** [Error analysis](errors.json) shows that both subjects were detected but the caption still lost on 33 of 66 such Atelier images, compared with 6 of 82 for the reference. Among the 48 complex-prompt renders, 18 had no literal subject match and 12 had no foreground layer. All 18 missed top 1. A request for clouds can add a plane. A prism between two shapes can yield scenery alone. Increasing person detail cannot fix those plans.

**Visual coherence.** In a [shuffled thumbnail review](review.zip?raw=true), one assistant marked human figures coherent in 13/24 Context, 14/24 Rig, 7/24 Blend, 11/24 Atelier and 23/24 reference images. Missing hands, merged legs and awkward occlusions remain visible. Styles often reveal the reference and this small review has no independent human raters. [Grades](review.json) are separate from caption compliance.

**Originality.** All methods produced 288 distinct PNGs each and zero within-method near duplicates under the [32-pixel test](repeat.json). The median nearest-image RGB distance was .153 for Atelier and .198 for SANA-Sprint. Atelier used 172 distinct five-source combinations for 192 figures. Across non-person surfaces, [64.2% of 78,611 local windows](local.json) correlate at least .95 with a registered source. Seed variation does not establish originality. Source texture reuse is substantial and there is no comparable training-corpus audit for the reference.

## Runtime and reproducibility

One L4 pod with AMD EPYC 9254 host CPUs, 5.1 CPU quota and a quoted $0.69 per hour. Timings include PNG writes on the same 24 prompt and seed pairs. Costs project mean elapsed time onto the whole pod rate and exclude setup, training, evaluation and idle time.

| Method | Median / p95 ms | Peak RSS MiB | GPU GiB allocated | USD per 1,000 |
|---|---:|---:|---:|---:|
| Context | 361 / 499 | 387 | 0 | 0.0705 |
| Rig | 376 / 502 | 389 | 0 | 0.0725 |
| Nearest | 395 / 539 | 413 | 0 | 0.0751 |
| Blend | 392 / 531 | 414 | 0 | 0.0745 |
| Sculpt | 392 / 520 | 414 | 0 | 0.0742 |
| Atelier | 405 / 546 | 414 | 0 | 0.0768 |
| SANA-Sprint | 680 / 689 | 6244 | 10.17 | 0.1323 |

A clean rebuild regenerated both training indexes and reproduced all **1,728 main CPU image hashes**. Separate replay tests recovered all six kit examples, checked both edits, regenerated 96 benchmark images and recomputed the main tables from archived scores.

[Results and intervals](results.json) · [Plans, hashes and raw scores](logs.zip?raw=true) · [Timing](compare.json) · [Reproduction steps](REPRODUCE.md)

Keep the source credits in portable programs and galleries with adaptations. COCO and LVIS annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Photographic adaptations retain [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). The separate reference images come from SANA-Sprint.
