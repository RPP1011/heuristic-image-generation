# Alloy · Building objects from two sources

**Learned placement improved composition. Surface fusion still leaves substantial evidence of the original photographs.** This CPU experiment combines registered objects, articulated figures and procedural scenery in an editable scene. No neural network participates in planning, rendering or sample selection. SANA-Sprint remains well ahead in the same-host test.

[Download the offline inspector](inspector.html?raw=true) and open the saved HTML in a browser. Drag the slider to compare each fused object against two aligned inputs, their color blend and the spatial weights. Switch between the initial layout, refitted layout and a revised drawing order where available. All 12 objects in six examples have source credits.

![The inspector shows how the two dogs contribute to one texture and how that dog is placed in the scene](studio.png)

For “A dog is sitting on an unmade bed with pillows,” the placement model picked a configuration supported by 141 training examples. It moved the dog and bed together but drew the bed in front of the dog, hiding 59% of the dog. Reversing their order makes the whole dog visible. The pillows still float below the bed and the dog's pose does little to convey sitting. Visibility alone cannot establish contact or action.

## Run locally

Extract [kit.zip](kit.zip?raw=true) and run the following commands in the extracted directory. Python 3.10, NumPy and OpenCV suffice for replay. The kit embeds all six programs and their assets. [examples.zip](examples.zip?raw=true) also includes the original 1024 × 1024 PNGs.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-06.json --out before.png
python draw.py --replay natural-06.json --depth --out bed.png
python draw.py --replay natural-00.json --restore-layout --out original.png
python draw.py --replay natural-00.json --layer 0 --surface mean --share 0.25 --out altered.png
```

For **new prompts**, start in `scenes/alloy71` in this branch with the earlier experiments present. The shell scripts extract the CPU runtime and assemble the source archives locally.

```bash
source env.sh
bash archives.sh
python draw.py "A cat near a dog" --seed 27 --out pets.png
python draw.py --case 6 --method alloy --out unframed.png
python draw.py --case 6 --method joint --depth --out refitted.png
```

Joint is the default. Use `--shape` to control source A's silhouette contribution, `--share` for its target contribution to the surface and `--layer` for a zero-based object index. Values between zero and one are accepted. Edge weights vary across the image. The separate `--depth` option requires two to six ordinary objects without articulated people. Keep each JSON program with its PNG for attribution, inspection and replay.

## Head-to-head at 1024 × 1024

We ran 144 held-out prompts, two seeds and seven methods for **2,016 primary images**. Each method saw the same captions and seed integers. The broad test combines 48 PartiPrompts and 48 COCO validation captions. A separate test uses 48 COCO validation captions naming a pair of objects. Half of those pairs include people. Each generated image competes against all captions in its set. Counts below use both seeds.

| Method | Broad top 1 /192 | Broad all detected /84 | Pair top 1 /96 | Both detected /96 | Both detected and close /96 |
|---|---:|---:|---:|---:|---:|
| Vista · baseline drawings | 71 | 48 | 55 | 29 | 2 |
| Solo · one registered texture | 79 | 62 | 53 | 46 | 5 |
| Mean · weighted color blend | 71 | 55 | 54 | 38 | 4 |
| Alloy · fused gradients | 80 | 59 | 57 | 47 | 5 |
| Frame · Solo with refitted layout | 81 | 56 | 56 | 41 | 17 |
| Joint · Alloy with refitted layout | 80 | 57 | 56 | 43 | 15 |
| SANA-Sprint 1.6B · one step | 183 | 79 | 93 | 83 | 45 |

“Close” measures the relative positions and size ratio against one annotated photograph, allowing left-right reflection. Objects can be far apart and pass this test. The detector can miss drawn subjects. All recognition and quality scores are automatic proxies. No human preference study was run.

- **Placement.** With surfaces fixed, Joint gained 12 close matches and lost two relative to Alloy. The paired change was +10.4 percentage points (exploratory 95% interval +2.1 to +19.8). Of the 10 net gains, nine involved people. But the detector found a person in only 26 of 48 such images, down from 33. Across 92 plans with exactly one layer per target, the normalized layout error fell from 1.255 to 0.800. The model selected a nonzero learned placement weight in 95 pair and 23 broad images.
- **Surface.** Alloy gained 4.7 points on broad caption retrieval over Mean (+0.5 to +8.9), and 0.5 points over Solo (−4.7 to +5.7). There is no clear advantage over a single registered texture. Both objects were detected in 47 pair images with Alloy versus 29 with Vista.
- **Drawing order.** A follow-up reran evaluation on all 288 Joint outputs with 24 changed renders. Of 110 eligible scenes, five had an object more than half hidden before the change and zero afterward. Pair retrieval rose from 56 to 58, detection from 43 to 45, and close matches from 15 to 17. The close-match interval includes zero. Broad retrieval stayed at 80. This follow-up was designed after seeing the dog failure.
- **Missing subjects.** The 20 broad images without foreground layers scored 0 top matches versus 18 for Sprint. The 10 images with only people scored 2 versus 10. Even among 162 images with editable objects, Joint scored 78 versus 155. Expanding the vocabulary alone would leave a large gap.

[Browse all broad images](fresh.zip?raw=true) or [all pairs](natural.zip?raw=true) by extracting the archive and opening `viewer.html`. The galleries show reduced previews of every primary output, with both seeds, captions, source credits and layout overlays. The [broad sheet](fresh.jpg) and [pair sheet](natural.jpg) sample every twelfth or sixth prompt respectively at seed A.

## Quality, diversity and reuse

| Broad test | Mean text similarity | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|
| Solo | 0.2524 | 5.514 | 0.1165 |
| Alloy | 0.2514 | 5.492 | 0.1092 |
| Joint | 0.2524 | 5.466 | 0.1123 |
| SANA-Sprint | 0.3169 | 6.492 | 0.0771 |

Greater distance between seeds can reflect failure to preserve the prompt. All seven methods had 288 distinct image hashes each. At low resolution there was one near-duplicate pair per CPU method (both seeds of broad prompt 39) and none for Sprint.

Across 506 object occurrences, the generator used 558 source regions in 378 distinct unordered combinations. A nearest-neighbor test recovered one parent first in **430/506** fused surfaces, versus 437 for Mean and 487 for Solo. A parent was among the top five in 467 fused cases. Median high-frequency correlations with the closer and other registered parents were 0.748 and 0.519. The pipeline still depends heavily on recognizable source imagery. This audit has privileged access to object masks and cannot determine novelty relative to Sprint's training set.

## Latency and cost

| Matched 24 images | Median / p95 ms | Peak host RSS | Peak GPU allocated | Estimated USD / 1,000 |
|---|---:|---:|---:|---:|
| Alloy | 296 / 390 | 356 MiB | 0 | 0.0203 |
| Joint | 345 / 513 | 356 MiB | 0 | 0.0239 |
| SANA-Sprint | 954 / 1,014 | 6.27 GiB | 10.17 GiB | 0.0652 |

All timings used one RunPod host with an EPYC 7443, 5.1 CPU quota, 31 GB RAM quota and RTX 2000 Ada 16 GiB. Estimates apply the whole-host rate of $0.24/hour to mean elapsed time. They exclude setup, idle time, storage and evaluation. Concurrent host work and warmup differences limit precision.

See [reproduction instructions](REPRODUCE.md), [scores](results.json), [timings and placement](compare.json), [subgroups](segments.json), [composition and coverage](diagnosis.json), [order changes](order_summary.json), [source recovery](reuse.json), [near duplicates](repeat.json), [primary logs](logs.zip?raw=true) and [order logs](order.zip?raw=true).

COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted art retains [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. Programs and galleries credit the underlying photographs. Reference images come from SANA-Sprint.
