# Can a shared pattern library replace photo textures?

The generator now builds surfaces from a coarse color grid and overlapping 8 × 8 brightness patterns. **All 510 patterns were used by at least ten categories outside their training groups.** Pattern placement matters. Keeping it intact made 121 of 237 objects recognizable to an external classifier. Shuffling the same patterns reduced that to 67.

This trades some recognition for less close matching to source patches. The best interpretation is that the generator learned a reusable vocabulary for surface detail. It still gets the outline, palette and instructions for placing patterns from examples of the target class.

![Six first views with identical outlines, comparing the earlier transfer, a color grid, shuffled patterns, consensus and sampling](objects.jpg)

The bicycle frame and the folds around the elephant's trunk partly reappear when the pattern placements are restored. The cat loses its eye and the pizza loses its individual toppings. The sampled and consensus versions look very similar even when many pattern IDs differ.

## Try it locally

From the repository root on this branch, run

```sh
cd scenes/glyphs
python build.py
```

Open `pattern_studio.html` locally. It contains the shape and scene models, two pattern libraries and 237 surface programs. It omits the registered photo textures. Enter a prompt, change the seed, then vary the finest scale, edge strength or pattern variation. The panel shows the most frequently placed patterns on the first object and how detail accumulates at each scale. Hover over a pattern for its ID, count and training support. The studio also exposes pose and shape controls, a box overlay, a PNG export and program JSON.

Open `pattern_study.html` for the photo control and 896 recorded previews. The builder uses the Python standard library and reads the previous shape checkpoint, including its photo data, before stripping the textures for the standalone version. See [reproduce.md](reproduce.md) for the CLI, tests and refit.

## Learning and assembly

1. **Keep geometry fixed.** Use the [same 79 categories and three views per category](../views/README.md), the [pose and interaction model](../interact/README.md), layout, deformation, color requests, layer order and backgrounds. The [analysis](analyze.py) checks the object lists, poses, boxes, source annotations and settings across variants. Each heuristic takes only prompt and seed for the benchmark. No neural model is involved in learning, rendering or output selection.
2. **Learn shared detail.** Split categories into two groups of 39 and 40. Each group uses a library trained only on the other group. Two photo IDs occurred in both groups and were excluded from library training for the opposite side. [The fold manifest](folds.json) records category and image IDs. Start with the three registered textures for each training view. Subtract upsampled luminance from the preceding scale at 32, 64 and 128 pixels. Collect 8 × 8 residual patches every four pixels, normalize by RMS contrast, and cluster a sample using mini-batch k-means. Each library keeps 255 of 256 centers after removing patterns with support in fewer than four classes. The lowest retained support was 31 and 34 classes respectively.
3. **Encode a view.** [The encoder](learn.py) stores a 16 × 16 color grid from the three sources with weights 0.50, 0.25, 0.25 and rounded channel values. For each of 1,459 possible positions it stores three bytes. They specify a consensus pattern, a strength, and a pattern selected using the first source alone. The consensus direction combines normalized edges weighted by square-root contrast and coefficients 0.46, 0.29, 0.25. Strength depends on average local contrast and agreement with the chosen direction. The compressed pattern checkpoint is 686,696 bytes, excluding geometry, credits and the scene models.
4. **Decode a program.** [The browser](glyphs.js) adds overlapping patterns using a separable squared-sine window. It upsamples the accumulated residual between levels and adds it to all three color channels. In sampled mode the probability of trying a replacement is 10.5%, 27.3% and 42% from coarse to fine. The replacement is either the first-source pattern or one of five similar patterns from the same library. Across 220 foreground occurrences, 54,436 of 171,971 active placements changed. This changes local shading more than overall structure.

The split tests transfer of **pattern shapes**. It does not test synthesis of an unseen class without examples. Every target view still uses three target-class photographs to learn its program. The approach has much in common with lossy image coding.

## Recognition and source dependence

[Isolated object results](objects.json) use the same 237 canonical views on gray backgrounds. OpenAI CLIP ViT-B/32 ranks 79 class prompts. [Patch comparisons](reuse.json) use the same 8,460 textured interior locations across all six variants.

| Surface | Top 1 /237 | Top 5 /237 | Close match at same position | Close match anywhere tested | Median whole-object correlation |
|---|---:|---:|---:|---:|---:|
| Earlier photo transfer | 179 | 217 | 65.73% | 66.00% | .958 |
| Color grid alone | 78 | 126 | 0.61% | 13.35% | .714 |
| Shuffled patterns | 67 | 123 | 0.00% | 0.28% | .594 |
| Consensus | 121 | 181 | 1.39% | 3.16% | .770 |
| Sampled | 116 | 174 | 0.93% | 2.55% | .768 |
| First-source directions | 129 | 184 | 2.07% | 3.79% | .831 |

The shuffled control permutes the consensus IDs among active cells within each level, preserving the color grid, outline, strength field and pattern counts. Consensus improved isolated top-1 accuracy by 22.8 percentage points over shuffling (paired 95% interval 16.5 to 29.5) and 18.1 over color alone (11.0 to 25.3). Switching to the first source's directions was evaluated after the initial comparison. The gain over consensus was 3.4 points (−2.1 to 8.9). These intervals resample whole categories.

[The audit](audit.py) uses 16 × 16 opaque patches at stride 16 before scene deformation. It requires luminance standard deviation of at least four in each output and at least one corresponding donor. A close match means luminance correlation of at least .98 after rounding to four decimals. The first test searches the three registered contributors at the same location. The wider search covers all nine contributor slots for that class at eight-pixel strides, excluding low-contrast and non-interior windows. Whole-object correlation uses the most similar of the three aligned contributors. Exact results depend on the threshold. At .90 the wider match rate is 37.0% for sampling.

The low close-match rate alone says little about originality. Shuffling scores best on that measure while destroying recognizable details. The test covers registered surfaces, not arbitrary crops from all training data. No equivalent training-set search was possible for SANA-Sprint.

## Full scenes at 1024 × 1024

![Five first-seed outputs with the old transfer, color grid, sampled patterns and one-step SANA-Sprint](scenes.jpg)

The [prompt list](prompts.json) contains 16 reversed subject pairs, half horizontal and half vertical, plus 32 random COCO validation captions. The natural sample excludes prior validation image IDs when recorded. Normalized texts exclude training captions from COCO and exact matches from eleven earlier studies. Training overlap for SANA-Sprint is unknown. Every system received the same 64 prompts and two seeds each, with both directions sharing seeds. No outputs were filtered or reranked. The examples above are indices 0, 5, 13, 19 and 43.

| Method | Direction /64 | Natural top 1 /64 | All top 1 /128 | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|
| Earlier photo transfer | 53 | 27 | 53 | 5.858 | .109 |
| Color grid alone | 1 | 15 | 27 | 5.250 | .067 |
| Shuffled | 0 | 17 | 30 | 5.248 | .086 |
| Consensus | 20 | 24 | 44 | 5.506 | .092 |
| Sampled | 20 | 22 | 43 | 5.469 | .091 |
| First-source directions, exploratory | 23 | 23 | 46 | 5.515 | .095 |
| SANA-Sprint 1.6B, one step | 51 | 61 | 97 | 6.783 | .072 |

- [Direction](../forms/detect.py) requires both requested objects to be detected at confidence .5 with centers in the correct order. All 64 planned layouts had the correct order. Sampling produced 43 missing-label failures and one reversed result. The detector was trained on COCO, which may favor photographic textures. A pass does not imply a coherent scene. The phrase “on a train platform” puts the subjects on a train, and the clock and couch float above the floor.
- [Caption scoring](../relations/score.py) ranks all 64 texts against each image. Natural top 1 counts only draws from the validation captions. Consensus gains 14.1 points over color alone (95% interval 3.1 to 26.6). Sampling trails SANA-Sprint by 60.9 points on natural captions (46.9 to 75.0) and 48.4 on direction (29.7 to 67.2). [Intervals](report.json) use 10,000 paired resamples of 32 captions or 16 subject pairs, grouping both seeds and reversals. These are exploratory comparisons.
- Quality uses a LAION linear aesthetic predictor. Seed distance is cosine distance between the two CLIP image embeddings. Larger distances can reflect errors. Each arm has 128 unique PNG hashes. Fourteen sampled PNGs were unchanged from the photo control. These automated tests leave human preference, broader style control and open-vocabulary generalization unresolved.

## Cost and sources

Warm sequential replay timed prompt through PNG bytes in Python on one Xeon Gold 6133 host with an RTX A4000. All 128 hashes per timed method matched the originals. Startup, writes to disk and judges are excluded. Browser time includes program export and base64 transfer. The reference uses bfloat16 and PIL PNG compression level 1.

| Method | Median | p95 | Host RSS | Peak CUDA allocated |
|---|---:|---:|---:|---:|
| Sampled patterns, headless Chromium | 273 ms | 322 ms | 1.28 GB | No CUDA |
| SANA-Sprint, one step | 803 ms | 827 ms | 6.46 GB | 10.92 GB |

Browser RSS sums sampled processes and can count shared pages twice. Reference RSS uses the process high-water mark. The same host runs different processors and encoders. At $0.25/hour these medians imply approximately $0.019 and $0.056 per thousand images at continuous utilization before loading, scoring and storage. Quality differs substantially.

COCO foreground adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Export the library credits and program JSON with images. [The source bank](../views/README.md) records original photo licenses and incomplete author metadata. Earlier assets and the external reference retain their respective terms.
