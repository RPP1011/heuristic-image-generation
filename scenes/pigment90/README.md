# Pigment · editable object color and material

Pigment can recolor an object without moving it. In 48 paired edits it kept all 48 scene layouts fixed. Object recognition got worse after recoloring, and the learned palette gave no clear benefit over preset colors. **SANA-Sprint remains substantially ahead on broad prompts.**

## Try an edit

Download and extract [studio.zip](studio.zip?raw=true), then open `studio.html` offline. Pick one of eight scenes, change either subject, exchange appearances or restore the original. All 512 combinations are previews from the CPU renderer. The digest identifies the full 1024 × 1024 PNG. The preview grid is precomputed.

To render an edit at full resolution, extract [kit.zip](kit.zip?raw=true) and save the studio's edit file in the same directory as the matching scene file. For example, use the first scene with Python 3.10 on Linux.

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
python draw.py --replay confirm-00.json --edit confirm-00-edit.json --out scene.png
python draw.py --replay confirm-00.json --layer 0 --material wooden --tone blue --out paint.png
```

The kit has 16 portable scenes. Each program includes source credits, placement, appearance operations and the image components for replay. For **new prompts** use the full branch checkout from the repository root.

```bash
cd scenes/pigment90
bash assets.sh
source env.sh
python draw.py "A red car beside a blue truck." --seed 2313 --out car.png
python draw.py --replay car.json --layer 0 --tone yellow --out yellow.png
```

The [parser](scope.py) associates modifiers with individual mentions before building the geometry. The [renderer](surface.py) applies the fitted color and texture statistics to each foreground separately. This is a non-neural, CPU-only system that combines annotated photographic parts, mask completion, learned layout statistics and procedural rendering. It has a limited vocabulary. The 26 surface words and the operations were specified by hand. The [parameters](pigments.json) were estimated from 2,933 captioned training photos. Some associations are wrong, including a blue shade for gold.

## What changing one word does

Each pair below shows the first seed before and after changing the first object's color. These are every third controlled pair in order.

![Eight edits comparing Infill, fixed colors, Pigment and SANA-Sprint](edits.jpg)

The [controlled gallery](confirm.zip?raw=true) covers 24 noun pairs with an original, a single-color change and a two-color exchange, all with two seeds. Compare each image with the next variant. The systems see the same text and seeds. SANA-Sprint generates each image from scratch. Its score for keeping the second object unchanged measures what happens on a new text request, outside any dedicated editing pipeline.

| Method | Both detected /144 | Both colors correct /144 | Local edit /48 | Geometry unchanged /48 | Swap assignment /48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Infill | 57 | 41 | 3 | 0 | 32 |
| Neutral | 72 | 1 | 0 | 48 | 24 |
| Fixed | 36 | 34 | 12 | 48 | 34 |
| Pigment | 34 | 26 | 12 | 48 | 33 |
| Reverse | 34 | 0 | 0 | 48 | 15 |
| Relief | 32 | 23 | 10 | 48 | 34 |
| SANA-Sprint | 134 | 47 | 0 | — | 40 |

A local edit needs both objects detected in the original, a large pixel change inside the first box and little change in the second. Pigment passed all 12 cases with both detections. It failed the remaining 36 by definition. The difference from Infill across all 48 edits was +18.8 percentage points (paired 95% interval +4.2 to +35.4). Only 6/48 had both objects detected in the requested colors before and after the change. The other object's inner box had zero measured change in all 21 originals where it was detected. Small affected regions alone do not establish successful edits.

The hue test is brittle. For example, it accepted just 8 of 67 detected SANA-Sprint objects requested in blue. In a separate [shuffled thumbnail review](color_review.zip?raw=true) I judged both objects recognizable in the requested colors on 14/24 Pigment originals, 14/24 Fixed, 12/24 Infill and 23/24 SANA-Sprint. These are [subjective assistant judgments](manual.json). Style and shared imagery can reveal method identity.

### Does the repaint obscure the subject?

Before recoloring, 189 of 288 requested object occurrences were detected. Pigment lost 58 of those detections and added five, leaving 136. This isolates an effect on the detector given the same scene program. It cannot distinguish visual damage from sensitivity to unusual colors.

As an [exploratory follow-up](luma.json), I restored the original per-pixel brightness while keeping as much of the new chroma as possible. Detections rose from 136 to 149, or +4.5 points (paired 95% interval +0.7 to +9.0). Both objects were detected in 43 images, up from 34. Correct color pairs rose only from 26 to 28 (−4.9 to +8.3 points). Fixed went from 34 to 39 correct pairs. This follow-up reused the same data and needs an independent test.

### Are colors and materials assigned to the right nouns?

In the [T2I-CompBench gallery](focus.zip?raw=true), the generator saw both orders of the modifiers in 16 color and 16 texture prompts. Assignment compares which pairing of two images and two prompts CLIP prefers. Ties receive half credit. A score of 50% is compatible with ignoring an edit.

| Method | Color /32 | Texture /32 | Changed images /64 |
| --- | ---: | ---: | ---: |
| Infill | 23 | 17 | 22 |
| Neutral | 16 | 16 | 2 |
| Fixed | 21 | 16 | 32 |
| Pigment | 20 | 18 | 64 |
| Reverse | 14 | 14 | 64 |
| Relief | 21 | 17 | 64 |
| SANA-Sprint | 27 | 25 | 64 |

Pigment changed every image and preserved geometry for 62/64 swaps. It beat reversing the bindings on controlled prompts by 37.5 points. On the less constrained prompts its combined assignment rate was 59.4%, compared with 62.5% for Infill and 81.3% for SANA-Sprint. The difference from SANA-Sprint was −21.9 points (95% interval −35.9 to −7.8). See [intervention measurements](interventions.json) and [trial records](intervention_rows.json).

## General generation at 1024 × 1024

![Every twelfth broad prompt, first seed across all seven methods](fresh.jpg)

The [broad gallery](fresh.zip?raw=true) covers 96 fresh captions from Flickr8k and COCO with two seeds. Extract and open `viewer.html` to change prompts and seeds and inspect the program and sources. Rank 1 means the image retrieved its own caption out of the 96 via CLIP. The detector checks all requested categories on the 76 eligible outputs. Aesthetics is a learned proxy. Seed distance is one minus CLIP image cosine similarity. Higher distance can reflect unstable content.

| Method | Rank 1 /192 | All detected /76 | Text cosine | Aesthetics | Seed distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Infill | 82 | 59 | 0.2550 | 4.768 | 0.149 |
| Neutral | 79 | 58 | 0.2536 | 4.763 | 0.146 |
| Fixed | 86 | 59 | 0.2559 | 4.731 | 0.146 |
| Pigment | 84 | 59 | 0.2561 | 4.735 | 0.146 |
| Reverse | 85 | 59 | 0.2559 | 4.738 | 0.145 |
| Relief | 84 | 52 | 0.2559 | 4.645 | 0.134 |
| SANA-Sprint | 184 | 72 | 0.3195 | 6.473 | 0.085 |

Only 22/192 Pigment renders had an active appearance operator. Its retrieval difference from Infill was +1.0 point (paired 95% interval −2.1 to +4.7). The gap to SANA-Sprint was 52.1 points. I rated the main subject coherent on 14/24 Pigment thumbnails, 19/24 Infill, 14/24 Relief and 24/24 SANA-Sprint across a [mixed sample](quality.zip?raw=true) of broad and modifier prompts.

The [person–object gallery](natural.zip?raw=true) separates 16 repeated captions from 16 new ones. On the new captions Pigment had both detections in 16/32 images and matched the annotated relative geometry in 2/32. SANA-Sprint scored 29 and 3 respectively. The position test compares with one particular photograph, even when the caption permits other arrangements. [Full results](results.json) · [Box overlap](position.json) · [Operator use](reach.json)

All 256 Pigment outputs across the broad and person–object sets had different hashes. None fell below 0.05 normalized 32 × 32 RMSE against another output or a registered photo or its flip. Yet 85 of 144 multilayer scenes used just one foreground donor. In 127,092 textured foreground patches, 6.87% had correlation at least .95 with their donor. Relief lowered that rate to 3.43% while also hurting detection and aesthetics. The [source audit](novelty.json) and [repeat check](repeat.json) cannot prove originality. SANA-Sprint's complete training bank is unavailable for an equivalent source audit.

## Time and resources

Same rented machine with an AMD EPYC 9254, a 5.1 CPU quota, 62 GB host RAM quota and one NVIDIA L4. These are [24 paired requests](compare.json) per system, one at a time. CPU generation used one worker. SANA-Sprint used one BF16 step. Dollar figures extrapolate mean request time at $0.69/hour, excluding setup, training, evaluation and idle time. They are not a bill. CPU runs had a warmup and the SANA sample includes its first request. Contention and the small sample limit precision.

| Method | Median / p95 ms | Peak RSS MiB | GPU allocated GiB | USD / 1,000 |
| --- | ---: | ---: | ---: | ---: |
| Infill | 281 / 706 | 331 | 0.00 | 0.0664 |
| Neutral | 283 / 686 | 330 | 0.00 | 0.0654 |
| Fixed | 271 / 693 | 331 | 0.00 | 0.0653 |
| Pigment | 271 / 661 | 332 | 0.00 | 0.0640 |
| Reverse | 288 / 675 | 329 | 0.00 | 0.0653 |
| Relief | 300 / 725 | 331 | 0.00 | 0.0702 |
| SANA-Sprint | 689 / 698 | 6132 | 10.17 | 0.1343 |

A clean refit reproduced the frozen banks and all 2,304 main CPU images byte for byte. Offline checks cover 80 method replays, 144 renders from text and a browser export at full resolution. The galleries and studio passed offline Chromium checks at 390 pixels wide.

The highest priority is recognizable subjects in plausible scenes. A better palette alone reaches too few natural prompts. The next test should measure subject completeness before applying any material changes, and isolate the contribution of the source crop from the final rendering.

[Reproduction guide](REPRODUCE.md) · [Main measurements](logs.zip?raw=true) · [Controlled measurements](confirm_logs.zip?raw=true)

Keep the credits in the galleries and programs with adaptations. COCO annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source photos are credited individually under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Photographic adaptations retain CC BY-SA 2.0. Reference images come from SANA-Sprint.
