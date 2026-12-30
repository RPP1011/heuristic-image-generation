# 42 · Learning appearance from three photographs per view

**The renderer can put colors in the right places while making the objects hard to recognize.** Across 96 controlled renders, the evaluator assigned the two known nouns to the right halves 93 times with Fusion. Asked to identify each object independently among 48 possible nouns, it got both right zero times. Removing the tint raised that to 21. The drawing baseline scored 15, one-step SANA-Sprint scored 58. This experiment falls well short of the goal.

[Download the offline editor](fusion_studio.zip) and open the extracted HTML. Switch between Drawing, Silhouette, Mean, Natural and Fusion. Inspect each layer's source photographs, weights, orientation, scale and position in the program. Save the JSON alongside any exported image for attribution. [Rebuild the lab](reproduce.md) to compare both seeds of all 96 prompts, see the evaluator’s predicted labels and try the later luma tint.

![First two direction pairs and first relation caption, seed A](scenes.jpg)

## What changed

[Training](fit.py) uses photographs and polygon masks from COCO train2017. The 56 common object categories exclude people. Candidates are ranked by area with a penalty for touching the frame. The fitter requires a CC BY 2.0 label and available Flickr attribution. Within a category it chooses two disjoint groups of three from up to 16 candidates, minimizing mask disagreement and log aspect difference after allowing reflections.

Each group lives on a 128 × 128 grid. A distance transform fills exterior pixels from the closest valid interior. Farnebäck optical flow aligns softened silhouettes and luminance to their mean. Subtracting the mean displacement and clipping each coordinate at 14 pixels limits the warp. A majority mask defines the outline. Principal component analysis over aligned RGB values finds one direction in the space of three source weights. The model stores two endpoints and a shared 255-entry color palette, leaving one index for transparency.

At generation time a seed picks the view, reflection and interpolation coordinate. The [renderer](fusion.js) interpolates the two endpoints in a single pass. The mean condition fixes the coordinate to one half. Fusion applies the requested color to the object’s deviations from mean brightness. Other nouns fall back to [the earlier drawing model](../syntax/). No neural features enter training, selection or rendering. A separate neural scorer and reference generator run only for evaluation.

The [audit](analyze.py) checks that the previous program is identical after removing the appearance fields and mode, including positions, colors and seeds. Silhouettes and aspect ratios can change the occupied area. Geometry and texture still share the same three examples. Two views and one appearance parameter afford limited variation. Higher output resolution cannot restore details missing in a crop or lost to averaging.

## Direction, color and identity

The [manifest](prompts.json) contains 24 new noun pairs with distinct nouns, two opposite directions per pair, two shared seeds and alternating red and blue. Half use horizontal directions and half vertical. All swap panels received the fitted appearance. The evaluation splits each 1024 × 1024 image in half, pads each half to a white square and compares each with OpenCLIP ViT-B/32 noun embeddings. Objects crossing the split can affect both predictions.

| Method | Assigned given two nouns | Both identified out of 48 | Red and blue in order | Both identified and colors in order |
|---|---:|---:|---:|---:|
| Drawing | 94 | 15 | 68 | 13 |
| Silhouette | 80 | 3 | 96 | 3 |
| Mean | 95 | 21 | 0 | 0 |
| Natural | 96 | 21 | 0 | 0 |
| Fusion | 93 | 0 | 96 | 0 |
| SANA-Sprint | 90 | 58 | 7 | 5 |
| Luma tint, exploratory | 91 | 0 | 94 | 0 |

All entries are counts out of 96. Mean and Natural deliberately ignore requested colors on photo layers. The [color test](score.py) checks channel dominance above .15, mean excess of .0015 in both colors and signed centroid separation above .12 canvas widths. It rewards large, saturated regions. It cannot determine which object owns each color. On the [looser thresholds](sensitivity.py), SANA-Sprint’s combined score rises from 5 to 43 while Fusion remains at zero. This sensitivity makes the combined metric unsuitable for declaring a winner.

After observing the failure, [the luma follow-up](tint.py) projected the requested hue onto a plane of constant weighted RGB brightness, preserved 35% of the original color and constrained values to the RGB gamut. It still failed all 96 two-object tests. This is a diagnostic on reused prompts. The failure could reflect lost detail, the evaluator’s color associations or both. For example, on the 96 panels expected to contain red objects the evaluator predicted apple 25 times with Fusion. Each method had only four apple panels in total.

## Are the results recognizable copies?

Nominal weights range from one sixth to one half before palette rounding, relighting and tint. A source can still have disproportionate influence on shape, selection and recognizable detail. [The source manifest](sources.json) lists each photograph, credit, license, instance ID, digest, orientation, endpoint weights and reconstruction error. [A frozen replay](replay_fit.py) verified all 336 image hashes and reproduced all 112 fields on the fit machine.

For each field we searched its entire interpolation interval analytically for the minimum RGB root mean squared difference from any of the three registered sources on the consensus mask. The median closest distance was 34.9 levels out of 255, with a minimum of 16.2 and maximum of 64.3. These measurements are before tint and shading. They do not capture perceptual similarity or geometric copying.

[The retrieval audit](attribution.py) compared each rendered half with all 336 masked training objects, taking the better orientation for each photograph. The within-noun column counts how often the closest of the six same-category photos belongs to the selected triple. The global column asks whether the closest of all 336 belongs to that triple. Drawing and SANA-Sprint use the triple selected by the paired Fusion render as a control.

| Method | Correct individual panels | Selected triple within noun | Selected triple globally |
|---|---:|---:|---:|
| Drawing | 78 | 88 | 16 |
| Silhouette | 36 | 105 | 15 |
| Mean | 87 | 122 | 44 |
| Natural | 92 | 123 | 44 |
| Fusion | 44 | 105 | 21 |
| SANA-Sprint | 147 | 96 | 65 |

All counts are out of 192 panels. The two directions reuse the same source examples and do not constitute independent trials. The natural textures retain a detectable association with the selected view. SANA’s high global count also shows why nearest-neighbor matches alone are weak evidence of copying. [Inspect individual predictions and similarities](attribution.json). This audit covers our photo bank only. It cannot rule out memorization in either system.

## Transfer beyond paired objects

The main test also includes 24 COCO validation captions with annotated noun pairs and relation words, plus 24 sampled without that filter. The selector skips validation image IDs used in the preceding four rounds of caption tests. The photo model affected 48 of 48 relation images and 32 of 48 unfiltered images. The second benchmark samples four new [PartiPrompts](https://github.com/google-research/parti) per category across 12 categories. Neither benchmark feeds examples into training. Each prompt has two seeds. All images are 1024 × 1024.

| Benchmark and method | Top-1 prompt | Image-text cosine | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|
| Main · Drawing | 44/192 | .261 | 4.39 | .102 |
| Main · Natural | 38/192 | .238 | 3.97 | .108 |
| Main · Fusion | 28/192 | .255 | 4.13 | .085 |
| Main · SANA-Sprint | 140/192 | .340 | 6.57 | .079 |
| Parti · Drawing | 22/96 | .211 | 4.11 | .095 |
| Parti · Fusion | 23/96 | .212 | 3.96 | .096 |
| Parti · SANA-Sprint | 88/96 | .311 | 6.46 | .089 |

Top-1 compares a generated image with all 96 main prompts or all 48 Parti prompts. Fusion’s main retrieval rate fell 8.3 percentage points relative to Drawing. The 95% paired bootstrap interval is −14.6 to −1.6 points, keeping seeds together, resampling reversal pairs within axes and captions within strata. On Parti, just 40 of 96 images changed. Both heuristic modes missed all subjects on six outputs. The single extra correct image provides little evidence of transfer.

Aesthetic scores use a LAION linear head. They are proxies without human ratings. Seed distance is one minus image embedding cosine. All 192 main Fusion and SANA-Sprint PNGs were unique within each method. Median seed-to-seed low-resolution RGB RMS distance was .167 for Fusion and .224 for SANA-Sprint. Median distance to the nearest other prompt was .165 and .221. The generated subjects can still share the same template.

![First seed of the first sampled prompt in each PartiPrompts category](broad.jpg)

## Cost and reproducibility

| Batch one, warm | Mean ms | Median ms | p95 ms | Estimated USD per 1,000 |
|---|---:|---:|---:|---:|
| [Fusion](export_ms.json) | 295 | 290 | 363 | .022 |
| [SANA-Sprint](reference_ms.json) | 494 | 493 | 504 | .037 |

Sequential replays reproduced every main PNG digest on the same Xeon Gold 6342 host with an RTX A5000 at $0.27 per hour. Fusion runs on CPU through Chromium and includes PNG export and transfer to Python. The one-step BF16 reference includes CUDA synchronization and PNG encoding in memory. Summed renderer and browser RSS peaked at .77 GiB and may double-count shared memory. The reference process reached 6.06 GiB RSS with 10.17 GiB peak GPU allocation. Estimated cost assumes continuous use and excludes setup, training, storage, evaluation and idle time. Timings exclude the separate Parti and tint experiments.

The next experiment I would try is to preserve independent part boundaries and local contrast during registration. The first bird loses the separation between beak, legs and body. The zebra retains a stripe pattern. An object-wide average treats these features alike. A new evaluation should hold out both prompts and categories for any learned rule that chooses which details to retain.

[Report](report.json) · [Parti records](broad.json) · [Pixel distances](pixels.json) · [Reproduction guide](reproduce.md)

[Photographs and authors](sources.json) from COCO train2017 under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) were cropped, mirrored, aligned, blended, quantized and recolored. [COCO annotations](https://cocodataset.org/#termsofuse) and [Google Quick, Draw! sketches](https://github.com/googlecreativelab/quickdraw-dataset) were normalized, resampled and recombined under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
