# Fresco · inspectable full-scene painting

**Result.** Directional strokes improved on circular dabs. Repainting cut two-object detection from 38 to 11 of 96 images, while SANA-Sprint reached 89. Keep this as an optional editable output. The [failure analysis](#why-keep-working-on-the-scene-representation) shows why further styling alone is unlikely to close the gap.

[Open the offline inspector](studio.zip?raw=true) by extracting `studio.html` and opening it locally. Click a stroke to read its color, position, size and angle. Change the number of passes, width, rotation or color. Compare the same seed with the original scene and SANA-Sprint. The browser approximates the ellipses. The Python player reproduces the benchmark pixels.

![Inspector showing the two-vehicle example](studio.jpg)

## What the generator learns and what it paints

The existing [Joint generator](../alloy71/README.md) learns placements from annotated images, fits silhouettes and combines gradients from two aligned object crops. It can synthesize an articulated person and a background from labeled regions. [Fresco](fresco.py) treats that entire scene as a target and fits a stack of opaque brushstrokes, from broad underpainting to small high-contrast marks. A local structure tensor steers each ellipse along edges. Every arm uses the same underlying layout, masks, object choices and background.

This is a non-neural, source-dependent generator. Its learned components come from earlier experiments. The paint rules are handcrafted and the stroke parameters are fitted per image. An exported `.paint` program contains only instructions, metadata and attribution. A scene `.json` additionally stores the assets and decisions needed to change the underlying objects and recompile the strokes.

## Run locally

Download [examples.zip](examples.zip?raw=true) and [kit.zip](kit.zip?raw=true). Extract both in an empty directory. Use Python 3.10 there.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python paint.py natural-00.paint --out replay.png
cmp replay.png natural-00.png
python paint.py natural-00.paint --levels 2 --out broad.png
python paint.py natural-00.paint --width 0.55 --angle 25 --out sketch.png
python draw.py --replay natural-00.json --layer 0 --share 0.25 --out edited.png
python draw.py --replay natural-00.json --method grade --out graded.png
```

For new prompts, use a checkout of this branch. Run the following from `scenes/fresco74` after installing the same dependencies. Keep the earlier experiments alongside it.

```bash
source env.sh
bash archives.sh
python draw.py "A cat sitting beside a laptop" --seed 27 --out cat.png
python draw.py --case 39 --group fresh --method detail --out field.png
```

[paint.py](paint.py) reads one list per scale. Each stroke stores center x and y, major and minor radii in quarter pixels, orientation in degrees and blue, green and red byte values. Order matters. The player draws on a fixed paper color with no photographic input. With [draw.py](draw.py) you can also adjust source weights and scenery, change a pose or edit the scene JSON. Repainting a scene can change strokes anywhere that competes for the same per-pass budget.

## Head-to-head test

The test covers 144 held-out prompts at two seeds each, with 1,728 CPU renders and 288 one-step SANA-Sprint 1.6B renders at 1024 × 1024. External models score fixed outputs. They play no role in generation or selection. The [broad gallery](fresh.zip?raw=true) and [composition gallery](natural.zip?raw=true) contain both seeds for every prompt. Unzip each in its own directory. The sheets show evenly spaced examples from the first seed.

![Broad test, every twelfth prompt](fresh.jpg)

### Caption retrieval and visual scores

OpenCLIP ranks the true caption against all 96 captions in the broad set. Counts include both seeds. The quality column shows the LAION aesthetic prediction. Human preferences were not measured. Seed distance is one minus the image-embedding cosine similarity. Large distances can reflect drift away from the prompt.

| Method | Parti / 84 | COCO / 108 | Total / 192 | Mean alignment | Quality | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Joint | 31 | 40 | 71 | .2488 | 5.387 | .121 |
| Grade | 34 | 41 | 75 | .2472 | 5.599 | .115 |
| Round | 32 | 33 | 65 | .2450 | 5.001 | .108 |
| Fresco | 33 | 39 | 72 | .2491 | 5.395 | .110 |
| Detail | 32 | 41 | 73 | .2492 | 5.411 | .110 |
| Ink | 30 | 41 | 71 | .2489 | 5.404 | .110 |
| SANA-Sprint | 83 | 101 | 184 | .3149 | 6.508 | .083 |

Grade applies a common color curve. It increased the aesthetic score by 0.211 over Joint (paired 95% interval 0.177 to 0.248). Its caption advantage of 2.1 percentage points is uncertain (−1.0 to +5.2), and mean alignment declined by 0.0016.

Round and Fresco paint the graded scene at four scales with matched centers, colors and counts. Elongating and steering the strokes raised the aesthetic estimate by 0.394 (0.333 to 0.457) over Round. Compared with Joint, Fresco gained just 0.008 (−0.062 to +0.075). The median broad Fresco image used 22,120 strokes. Detail added a fifth scale, reaching a median of 34,666. Ink deepened dark edges on the two finest passes.

### Object recognition and composition

The broad detector check covers 43 COCO prompts with named, annotated targets. The separate pair set uses 48 two-category prompts. Pair retrieval ranks captions within those 48. Close geometry requires both categories to be detected and their relative displacement and scale to fall within tolerance of the annotated example. Other arrangements may be valid. A detector trained on photographs may undercount painted objects.

| Method | Broad targets / 86 | Pair retrieval / 96 | Both detected / 96 | Close geometry / 96 |
|---|---:|---:|---:|---:|
| Joint | 60 | 48 | 38 | 11 |
| Grade | 57 | 43 | 33 | 9 |
| Round | 28 | 40 | 3 | 0 |
| Fresco | 42 | 44 | 11 | 4 |
| Detail | 48 | 49 | 20 | 4 |
| Ink | 49 | 48 | 20 | 6 |
| SANA-Sprint | 84 | 92 | 89 | 52 |

Fresco lost 28.1 percentage points of pair detection relative to Joint (−39.6 to −15.6). Detail narrowed that loss to 18.8 points (−32.3 to −4.2). Even before rendering, only 30 of 96 planned arrangements passed the geometry test. The exact same CPU plans included both requested categories in 88 cases. Recognition and scene planning both need work.

![Composition test, every sixth prompt](natural.jpg)

### Why keep working on the scene representation

Even an oracle allowed to pick any of these six finishes after seeing the correct caption would reach just 90 of 192 broad hits. Across the 34 renders with no explicit foreground word match, only one got the caption right under any finish. Sprint got 33. Another 69 of the 158 explicitly matched cases failed under all six finishes. Vocabulary alone cannot close that gap.

The closest pair in the low-resolution duplicate check came from **a tuba** and **a whale**. Both plans chose empty paper. Each method produced 288 distinct hashes, yet Joint and Fresco each had six near-duplicate pairs and Sprint had none. The nearest pair below was selected by the audit after rendering.

![Two unrelated prompts with near-identical output](failure.jpg)

Given approximate object pose and an unmasked crop of the final image, the [source audit](trace.json) recovered one of the two donors as the nearest of 3,585 regions for 141 of 436 Joint objects and 151 of 436 Fresco objects. A donor ranked in the first five for 205 objects under either method. An independently replayable paint program can still carry recognizable source detail. We cannot measure novelty against Sprint's training set here.

### Time and resources

| Method | Median / p95 ms | Peak RSS MiB | Estimated USD / 1,000 |
|---|---:|---:|---:|
| Joint | 425 / 633 | 357 | .0294 |
| Grade | 446 / 642 | 361 | .0308 |
| Round | 613 / 808 | 360 | .0407 |
| Fresco | 637 / 821 | 361 | .0419 |
| Detail | 778 / 932 | 361 | .0495 |
| Ink | 775 / 939 | 361 | .0495 |
| SANA-Sprint | 1,023 / 1,072 | 6,248 | .0701 |

The 24 matched first-seed measurements used the same EPYC 7352 host with 5.1 CPU quota, 31 GB RAM quota and an RTX 2000 Ada. Only Sprint used GPU memory during generation, peaking at 10.17 GiB allocated. Costs apply $0.24 per host-hour to mean elapsed time, including PNG writes. They exclude startup, idle time, storage and evaluation. Concurrent work and different warmup conditions limit speed comparisons.

See [reproduction steps](REPRODUCE.md), [paired estimates](results.json), [geometry and timing](compare.json), [failure groups](diagnosis.json), [duplicates](repeat.json), [source matches](trace_rows.json) and [raw logs](logs.zip?raw=true).

Keep each image with the source information in its JSON or paint program. COCO and LVIS annotations are credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted artwork retains [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) terms. Reference images come from SANA-Sprint.
