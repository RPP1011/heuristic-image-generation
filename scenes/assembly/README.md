# Where does a wheel go?

This experiment transfers parts between sketch programs. It works best as a controllable drawing tool. It still falls well short of SANA-Sprint on broad image generation.

![Five first-seed comparisons with the previous renderer, host alone, separated parts, fixed placement, outline fit and SANA-Sprint](scenes.jpg)

Run `python build.py` from this directory and open **assembly_study.html**. Try *A yellow apple with rabbit ears and a smiling face*. The drawing program exposes the donor sketch, stroke IDs, placement rule and final transform for each part. Choose **Compare** to inspect every prompt and both seeds. See [reproduction instructions](reproduce.md) for Node, Python and benchmarking.

## How it works

1. The [previous engine](../strokes/) learned 96 pen movements and three sketch variants for each of 345 subjects. The new renderer uses that complete library, including its lexical substitutions.
2. I manually identified groups of strokes in 37 ordinary drawings. The six labels are wheels, ears, wings, smile, handle and clock hands. The [fit](fit.py) removes the marked strokes, measures each part relative to the remaining body and takes the median normalized center and size. A threshold turns that center into an interior or edge attachment. The resulting [rules](parts.json) include the observations that produced them. This is supervised segmentation. The system did not discover the meanings on its own.
3. The [compiler](assembly.js) recognizes one body followed by up to three supported parts. It picks donor strokes by seed or requested subtype, closes open exterior contours for paint, preserves aspect ratio, and inherits the requested color. The heuristic contact search slides each outer part along its predicted axis to meet the new outline. Interior features keep the learned position. The final composition is reframed at 1024 × 1024. No neural models participate in generation.
4. If assembly parsing fails, the older renderer handles the entire caption. A [compiler sweep](coverage.json) resolved 2,034 of 2,070 simple noun and part requests. Six names failed for all parts, including *paper clip* and *The Mona Lisa*. This test checks the program only. Even a valid program may yield a poor picture.

## Study design

I wrote [96 prompts](prompts.json) and fixed the seed list before rendering. Each has two seeds. The first 48 switch a part on 24 bodies. The next 24 swap red and blue between two parts on 12 other bodies. The final 24 cover natural scenes, typography, people, materials and spatial descriptions. The assembly fit uses no completed hybrid as an example. The body categories are already in the sketch library, with *sofa* mapped to *couch*. I designed the controlled tests around the available roles. That limits what the results tell us about general use. The data behind SANA-Sprint may overlap these concepts.

All methods render the same prompts and seeds. Previous uses the full earlier engine. Body parses the new grammar and draws the host alone. Separate extracts the same parts and lays them out in a row. Fixed uses the median boxes. Outline adds the contact search. Body and part strokes are held constant across the three placement conditions. The open set falls back to identical earlier outputs in all five heuristic conditions.

## What changed

| Method | Single part /96 | Color swaps /48 | Open /48 | All /192 | CLIP cosine | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous | 43 | 9 | 4 | 56 | .261 | 4.47 | .071 |
| Body | 28 | 6 | 4 | 38 | .249 | 4.36 | .071 |
| Separate | 36 | 12 | 4 | 52 | .261 | 4.21 | .088 |
| Fixed | 41 | 7 | 4 | 52 | .264 | 4.55 | .085 |
| Outline | 44 | 5 | 4 | 53 | .265 | 4.55 | .085 |
| SANA-Sprint | 93 | 20 | 48 | 161 | .361 | 7.03 | .083 |

Outline changed the overall retrieval rate by −1.6 percentage points compared with Previous. The paired 95% interval spans −8.9 to +5.7 points. This study gives no clear evidence of an overall improvement.

The first four numeric columns count images where OpenCLIP ViT-B/32 ranked the actual caption highest among 96. The other columns average image and caption similarity, the LAION linear aesthetic score and one minus the image cosine between the two seeds. Large seed changes can include mistakes. These scores cannot establish visual quality or novelty. There are no blinded human ratings yet.

### Placement is better than recognition

| Method | Exterior strokes touch /240 | Vertical color swap /16 | Body /96 | Part /96 | Both /96 |
|---|---:|---:|---:|---:|---:|
| Previous | — | 12 | 30 | 69 | 19 |
| Body | — | 0 | 56 | 15 | 7 |
| Separate | 0 | 0 | 51 | 23 | 13 |
| Fixed | 81 | 14 | 45 | 39 | 14 |
| Outline | 234 | 16 | 43 | 43 | 15 |
| SANA-Sprint | — | 14 | 83 | 83 | 70 |

[Geometric contact](geometry.json) counts intersections between rasterized pen strokes for the body and each exterior component, including the two wheels separately. It only applies to methods with explicit part paths. Contact at a single point counts. This can reward an ear attached to a stem or a wing attached to a handle. The diagnostic approximates quadratic paths at full resolution and does not check plausible joints.

[Color movement](binding.json) uses only final pixels. For the eight caption pairs with ears first or wheels second, the upper part changes from red to blue and the lower one from blue to red. Across both seeds there are 16 paired trials. A pass requires opposite changes in red minus blue above 48 levels, at least 1,049 pixels for each sign and over 51.2 pixels of vertical centroid separation in the expected direction. This exploratory test favors a stable composition and cannot tell what changed color. A whole-scene shift can pass. Even the old renderer passed 12. The two-pass difference from SANA-Sprint here is too small and specialized to claim superiority.

The last three columns use all 96 single-part images. The evaluator independently chooses a body from 36 phrases and a part from six phrases. It can recognize a separate rabbit as evidence for ears. The outline method scored 15/16 each for smiles and ears, 9/16 for wheels, 3/16 for clock hands, 1/16 for wings and 0/16 for handles. On color swaps, the evaluator ranked both swapped captions correctly within a pair on only 2/24 outline trials and 0/24 reference trials. This makes it a weak test for color binding.

![First example of each role across five methods](roles.jpg)

The red teapot shows the improvement clearly. Its wheels now touch the body. They also sit at different heights. The transferred handle on the banana looks like a solid tab because the renderer closes the contour and fills it. The clock hands lose the circular dial that gives them meaning. The small teapot nearly disappears between its wings. Each failure calls for a representation of the surrounding shape, including holes, shared boundaries and relative scale. Adding more part names alone would leave these errors intact.

### How much of the source remains?

For the 144 controlled images, [nearest-neighbor search](neighbors.json) compares the union of transformed pen paths with 66,240 source drawings. Each drawing becomes a centered, size-normalized, blurred 48 × 48 line map. The original body sketch was the closest match in 124/144 body-only outputs and 32/144 assemblies. Median similarity to the nearest drawing dropped from .889 to .777. The underlying host strokes are identical. The extra paths and changes to the normalized framing explain why this measure can fall without the generator inventing new body geometry.

All 192 PNGs per method were distinct for both outline and SANA-Sprint. That is a weak check for duplicate outputs. The sketch search cannot measure novelty relative to the reference model's training set. Establishing parity still requires independent prompts, a fair novelty audit and human quality judgments.

## Runtime and verification

Both methods ran on the same RunPod host with a Xeon Gold 6342 and an RTX A5000 at $0.27 per hour. The heuristic runs in CPU headless Chromium. SANA-Sprint uses the GPU. Timings cover batch-one generation and PNG encoding after loading. The browser additionally transfers base64 to Python. PNG compression settings and output styles differ. Neither timing includes file writes, installation, network transfers or evaluation.

| Warm replay | Median | 95th percentile | Host RSS | GPU allocation | Implied rental per 1,000 |
|---|---:|---:|---:|---:|---:|
| Outline | 353 ms | 426 ms | 0.72 GB | CPU only | $0.027 |
| SANA-Sprint | 493 ms | 506 ms | 6.69 GB | 10.92 GB | $0.037 |

Host memory is a sampled browser process-tree sum for outline, which can double-count shared pages, and a process high-water mark for the reference. GPU memory is the PyTorch allocation peak. Rental estimates multiply mean latency by the host rate, assuming continuous serial use. The CPU method could run without a GPU rental. Speed on these simple drawings says little about runtime at matched quality.

All 192 outline PNGs and all 192 SANA-Sprint PNGs matched on sequential replay. An additional 100 browser checks reproduced the archived hashes across both builds and all five heuristic modes. Curve editing, reset, gallery navigation and a 390 px viewport passed. The offline [review tool](blind.py) generated a model-blind ballot of 192 pairs. The [report](report.json) includes paired 95% percentile intervals using 10,000 bootstrap samples. It averages seeds first, keeps each pair of related prompts together and resamples within the three groups.

## Source credit

The drawings adapt the [Google Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google and contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The program resamples, clusters, averages, recolors and recomposes the strokes. Preserve attribution with exports. Lexical substitutions use [WordNet](../strokes/WORDNET_LICENSE). The reference column uses [NVIDIA SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers).
