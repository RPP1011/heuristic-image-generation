# Which details make a subject recognizable?

A twelve-tone drawing recovered 50 of 80 requested subjects in an external detection test. Shuffling the same colors inside the same outlines reduced that to 8. A class-specific grayscale ramp retained 47. The location of light and dark regions carries much of the recognition signal here.

**The contours still encode individual photographs.** On a separate three-way test, even two tones identified the source in 227 of 228 cases. We have an editable representation of an example. Learning how to synthesize the spatial arrangement of these regions remains open.

![Five first-seed comparisons including the clipped cow and the train-station parsing failure](tone_examples.jpg)

## Try it

From the repository root, run the following commands with Python 3.10 or newer.

```sh
cd scenes/levels
python build.py
```

Open `tone_studio.html` in a browser. Try **A cat resting on the kitchen floor.** with seed **1102980268**. Switch between two and twelve tones, transfer another class's palette, change the view or edit five shape coefficients. Save a 1024 × 1024 PNG and its JSON program. The studio works offline and contains no RGB source crops, reference renders or neural models. The separate `tone_study.html` includes all 896 comparison thumbnails and the recorded programs.

For command-line use after building, install Playwright and its browser.

```sh
python -m pip install playwright==1.66.1
python -m playwright install chromium
python sample.py 'A cat resting on the kitchen floor.' --seed 1102980268 --out cat.png
```

This writes `cat.png` and `cat.json`. [Reproduction guide](reproduce.md) · [Prompts and seeds](prompts.json) · [Measurements](report.json) · [Source identification](reuse.json)

## What the generator learns

1. The existing [planner](../relations), [figure rig](../articulation) and [setting model](../settings) parse the text and lay out the scene. Unknown subjects can produce a background alone. People use the existing articulated renderer.
2. For each of 79 other classes, the [form model](../forms) supplies three annotated views and a learned deformation field for each. [Tracing](trace_levels.py) computes smoothed luminance inside the mask at 256 px, traces the silhouette and eleven nested brightness thresholds at quantiles, and simplifies the polygons. A typical view retains 2,353 vertices across layers, including 30 on the outer mask. The checkpoint keeps the paths and deformation basis. It discards the original RGB texture and numeric brightness thresholds.
3. [Palette fitting](palettes.py) uses 1,255 masked objects from 1,231 other COCO training photos, with no image ID overlap with the 236 photos used for geometry. It sorts each object's pixels by luminance and averages the RGB triples in twelve equal-population bands. [Aggregation](compile_colors.py) trims the largest and smallest floor(n/8) observations per channel and band across objects in the class. The class colors are learned. The choice of twelve bands and the tracing operation are hand-designed.
4. [The renderer](levels.js) fills successive paths with those colors, then applies the shared warp, requested tint, reflection and placement. The program exposes the selected source, coefficients, palette, paths' vertex count and scene plan. Shape and colors are separately editable. The paths entangle material, shadows, markings, viewpoint and anatomy.

## Matched comparison

[Prompt selection](prompts.py) produced 20 pairs differing in the subject noun, eight two-target requests and 16 randomly sampled COCO validation captions from distinct images. We excluded exact normalized COCO training captions. There were no normalized text matches with the six preceding studies from surface parts through forms. This is a small diagnostic set with familiar classes. We cannot establish what captions SANA saw in training.

All methods receive the same 64 texts and two seeds each at 1024 × 1024. Both sides of each noun pair share seeds. No candidate ranking or rejection. For the six heuristic variants the source IDs, object boxes, poses, object keys and settings agree across variants. The photo control uses the original WebP texture clipped to the same traced outline. SANA-Sprint runs separately in one step at bfloat16. Neural networks are used only for the external reference and evaluation.

| Appearance | Target /80 | Both /16 | Correct caption /128 | Natural captions /32 | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Solid silhouette | 16 | 0 | 39 | 10 | 5.34 | .067 |
| Shuffled color | 8 | 0 | 35 | 4 | 5.29 | .076 |
| Two tones | 18 | 1 | 63 | 14 | 5.57 | .083 |
| Twelve gray tones | 47 | 4 | 64 | 9 | 5.31 | .104 |
| Twelve colors | 50 | 4 | 68 | 11 | 5.79 | .096 |
| Source photo | 69 | 12 | 78 | 12 | 6.03 | .130 |
| SANA-Sprint | 78 | 15 | 123 | 30 | 6.69 | .078 |

[Detection](../forms/detect.py) uses Faster R-CNN ResNet-50 FPN v2 at 0.5 confidence. “Both” requires both labels anywhere, without checking their relation. The detector may favor photographs. [Caption retrieval](../relations/score.py) ranks all 64 texts using OpenAI CLIP ViT-B/32. The natural column is a subset of the preceding column. Aesthetic scores are from a LAION linear predictor. Seed distance averages one minus CLIP cosine between each prompt's two outputs. It can increase with errors and does not measure originality. No human preference study was performed.

[Paired bootstrap](analyze.py) with 10,000 resamples of 20 noun pairs, keeping both prompts and seeds together, estimates the twelve-color detection advantage over shuffled at **52.5 percentage points** (95% interval 40 to 65). The difference from gray was only 3.75 points (0 to 7.5). The gap to SANA was −35 points (−47.5 to −22.5). These intervals describe this prompt design. The diagnostic comparisons are exploratory.

Assigning the two images to the two texts in each pair gave both twelve colors and SANA 40/40. That test is easy to satisfy with silhouettes or context cues. Requiring both correct caption retrieval and detection of all requested classes on the 96 controlled renders gave only **34/96** for twelve colors and **90/96** for SANA. The examples show a misparsed train station, cropped animals and implausible ground contact. Better foreground detail alone cannot fix those errors.

## How much source information survives?

The [audit](audit.py) compares each canonical object before warping or placement with the three source views of its class. It computes luminance correlation only where all three views are opaque, also checking three pixels away in each cardinal direction. We require 256 shared pixels, leaving 76 classes. The highest correlation identified the source for 227/228 views for each of two tones, gray and color, versus 88/228 after shuffling. Median true-source correlations were .746, .889, .889 and .013 respectively. This tests identification among known views, not similarity of entire generated scenes to arbitrary training images.

Shuffling permutes the traversal order of 16 px blocks on opaque interiors, preserving order within each block and leaving translucent edges alone. The audit verified the exact opaque RGB multiset on all 237 views before deformation. Interpolation can change final pixel counts. The 128 twelve-color images have distinct file hashes, yet 158 foreground placements reuse just 101 source IDs. Median mask IoU with the undeformed view is .934.

## Runtime

On one AMD EPYC 7443P host with an RTX 2000 Ada 16 GB, sequential batches of 128 draws per method used one image per call. Browser planning and drawing took a median 11.95 ms (p95 23.43 ms) for twelve colors. Canvas may defer work. A [second pass](export_ms.json) through the studio took **93.38 ms** median (p95 124.38 ms) through PNG encoding, transfer of image and program to Python and base64 decoding. Every PNG matched the benchmark hash. Both measurements exclude setup and disk writes.

SANA took **857.98 ms** median (p95 868.55 ms) through synchronized generation to a PIL image, excluding loading, encoding and writes. These timing boundaries differ. Peak sampled browser and Python process-tree RSS was 730 MB for twelve colors, with no CUDA request. SANA recorded 6,381 MB host high-water RSS and 10,920 MB peak allocated CUDA memory. Summed RSS can count shared memory more than once. All timings exclude the external judges. The pod rate was $0.24/hour.

## Sources

[COCO](https://cocodataset.org/#download) supplies masks, photographs and captions. [Visual Genome](https://visualgenome.org/) supplies inherited layout data. Source records and license links accompany each studio program. Keep the credits with exported images. Original foreground photos have CC BY 2.0 or CC BY-SA 2.0 licenses. Foreground adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [palette summaries](donors.json.gz) include image and annotation IDs, license IDs, source URLs and file hashes.
