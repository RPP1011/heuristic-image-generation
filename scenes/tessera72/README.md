# Tessera · Learning regional shape and color

**The generator can now draw objects without loading individual training photographs or outlines. Recognition fell sharply.** With 144 new prompts at 1024 × 1024, the statistical model retrieved the correct caption for 45 of 192 broad images. Photographic fusion reached 64 and SANA-Sprint reached 180. This experiment is useful for editing and diagnosing the representation. It falls far short of Sprint.

[Download the offline studio](studio.html?raw=true) and open the saved HTML in a browser. It shows 11 editable objects from six scenes. Each slider adds a learned variation to the outline, color or both. The browser shows a working-grid preview and writes a command to reproduce the edit at full resolution.

![Live controls on a fitted teddy bear model, showing four regions learned from seven training examples](studio.png)

## Edit an example

Extract [kit.zip](kit.zip?raw=true) and run these commands inside the folder. The six portable JSON programs include the learned fields. [examples.zip](examples.zip?raw=true) also contains their original PNGs.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay natural-08.json --out bear.png
python draw.py --replay natural-08.json --layer 0 --axis 1 -1.5 --out changed.png
python draw.py --replay natural-08.json --layer 0 --axis 1 -1.5 --channel color --out color.png
```

Axis 0 varies the whole object. Axes 1–4 vary the numbered rectangles in the studio. The regions have a spatial interpretation. They do not consistently correspond to semantic parts such as ears, eyes or legs. Values range from −3 to 3. Repeat `--axis` to edit multiple controls.

For new captions, run the following from `scenes/tessera72` in a checkout of this branch. The default is the primary Tessera method. The last command uses an exploratory sampler.

```bash
source env.sh
python draw.py "A cat near a dog" --seed 27 --out pets.png
python draw.py --case 8 --method whole --out global.png
python draw_codes.py --case 8 --method coupled --out coupled.png
```

To run new captions with just the extracted kit, concatenate [part 00](trees.zip.00?raw=true) and [part 01](trees.zip.01?raw=true) in that order with `cat trees.zip.00 trees.zip.01 > trees.zip`. Put [poses.zip](../gesture64/poses.zip?raw=true) and [fields.zip](../vista65/fields.zip?raw=true) alongside it. Keep all three archives compressed. Use `draw.py` there. The empirical sampler is in the repository.

## A fair comparison on the same machine

We ran six CPU methods and one-step SANA-Sprint 1.6B with the same prompts and seeds. The primary evaluation covers 2,016 images with no reranking. The broad test mixes 48 PartiPrompts with 48 COCO validation captions. Another 48 validation captions specify two object categories. Each prompt has two seeds.

| Method | Broad top 1 /192 | Broad targets found /78 | Pair top 1 /96 | Both found /96 | Both found with matching layout /96 |
|---|---:|---:|---:|---:|---:|
| Vista · earlier drawings | 48 | 57 | 50 | 30 | 4 |
| Joint · photographic fusion | 64 | 58 | 50 | 35 | 8 |
| Center · mean fields | 43 | 32 | 38 | 4 | 0 |
| Whole · one global control | 45 | 35 | 39 | 11 | 2 |
| Split · reversed local color changes | 44 | 34 | 45 | 9 | 0 |
| Tessera · shared shape and color controls | 45 | 35 | 41 | 12 | 2 |
| SANA-Sprint | 180 | 74 | 89 | 75 | 40 |

Top 1 means an external image encoder ranked the requested caption first among all captions in that set. Detection requires all target categories at confidence ≥ 0.5. The layout test compares normalized separation and relative size against one annotated photo, allowing horizontal reflection. Other arrangements may also satisfy the text. The encoders and detector are separate evaluation tools. There are no human preference scores.

The planner emitted no foreground in 38 broad images. Tessera and Joint both matched 4 of those captions, compared with 37 for Sprint. On 90 broad images with regional controls, Tessera and Whole each matched 30, Joint 44 and Sprint 80. Adding regional controls alone left most of the prompt gap intact.

Extract [fresh.zip](fresh.zip?raw=true) or [natural.zip](natural.zip?raw=true) and open `viewer.html` to inspect every primary image in reduced resolution, switch seeds, inspect program parameters and see credits. [Broad](fresh.jpg) and [pair](natural.jpg) contact sheets are also available.

## Did learning the parts help?

The model stores 974 views of 820 categories. The 273 views with two observations have a mean only. The 467 views with three observations add a global control. The 234 views with seven observations add four regional controls. Each control is a principal component of a joint field of signed distance and color. The algorithm chooses two levels of rectangular cuts to capture residual variation after the global component.

**Fitting a known object.** We withheld one member of each seven-member view, refit on the other six, and estimated coefficients from the withheld object itself. The mean joint error was 35.70 for the average, 32.91 with one global control, 30.65 with four additional fixed quadrants and 30.51 with learned rectangles. Learned boundaries improved error by 0.43% versus fixed quadrants. Mask overlap was 0.792 versus 0.790. Most of the benefit came from adding controls. These are reconstruction results with a supplied target.

**Sampling from text.** We tested 306 isolated object occurrences against 80 category names. Recognition rose from 70 correct with the silhouette alone to 124 with Tessera. Whole reached 133 and Joint reached 220. Tessera's change relative to Whole was −2.9 percentage points (exploratory 95% interval −6.8 to +0.7).

**Source identity.** Across all 452 object occurrences, a nearest-neighbor search over 3,585 training regions returned a member of the selected view first in 265 cases with Tessera, 304 with Whole, 193 with Center and 377 with Joint. The statistical renderer retains information about the small training cohorts. A lower retrieval rate can also reflect loss of detail. This evidence cannot establish originality.

## What happens if the controls vary together?

We made 576 more renders after inspecting the primary test. Both follow-ups sample empirical control values. Coupled takes a 75/25 blend of two training members' coefficients. Independent keeps the global coefficient but shifts which members supply each region while preserving each coordinate's sampling distribution.

| Follow-up | Isolated top 1 /306 | Source recovered /306 | Broad top 1 /192 | Pair top 1 /96 | Both found /96 | Matching layout /96 |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 117 | 136 | 46 | 43 | 6 | 1 |
| Coupled | 137 | 201 | 43 | 46 | 10 | 1 |

Coupling improved isolated recognition by 6.5 points (+2.3 to +11.1) while increasing source recovery by 21.2 points (+14.4 to +28.1). Neither caption difference was conclusive. The examples show a persistent composition problem. In the broccoli prompt the vegetable floats beside the person in every CPU version.

![Six evenly spaced pair prompts, including the two empirical sampling variants and Sprint](overview.jpg)

## Image quality, variation and cost

| Primary method | Broad aesthetic proxy | Broad seed distance | Median / p95 ms | Host RSS | GPU allocated | USD per 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 5.352 | 0.097 | 435 / 625 | 356 MiB | 0 | 0.0298 |
| Tessera | 5.016 | 0.093 | 370 / 458 | 339 MiB | 0 | 0.0242 |
| SANA-Sprint | 6.437 | 0.086 | 981 / 992 | 6.08 GiB | 10.17 GiB | 0.0666 |

Each method produced 288 unique image hashes. Tessera had 14 near-duplicate pairs at 32-pixel resolution and Sprint had zero. The closest Tessera pair came from “an antique chest” and “a snail.” Greater seed distance can reflect a failure to preserve the requested subject.

Timings cover 24 matched prompts on one EPYC 7352 host with 5.1 CPU quota, 31 GB RAM quota and an RTX 2000 Ada 16 GiB. Estimates use mean time and $0.24 per host-hour, excluding setup, idle time, storage and evaluation. Concurrent host work and warmup differences limit precision.

Read [reproduction instructions](REPRODUCE.md), [main scores](results.json), [timings](compare.json), [coverage](coverage.json), [source and recognition audit](isolation.json), [held-out fits](held.json), [empirical comparison](empirical_summary.json), [duplicate check](repeat.json), [main logs](logs.zip?raw=true) and [follow-up logs](followup.zip?raw=true).

Keep each image with its JSON program and credits. COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted artwork retains [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. Reference images come from SANA-Sprint.
