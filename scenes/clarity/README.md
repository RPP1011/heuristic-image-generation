# Clarity · What makes a generated object recognizable?

**Preserving an object's light and dark patterns helped more than moving it away from other objects.** On 96 fresh prompts, Clarity raised named-category detections from 48 to 56 out of 104. The cost is substantial reuse of the source photograph. The renderer still falls well short of SANA-Sprint, especially when several subjects have to interact.

- [Download the studio](clarity.zip), extract the HTML and open it offline. Generate a 1024 × 1024 PNG and save the JSON program alongside it. Choose a subject, remove the other layers and change its size. **Clarity · chroma only** and zero shape mixing are the tested defaults.
- [Download the holdout gallery](gallery.zip) to compare all 96 prompts and both seeds offline. Each 320 px preview comes from a hash-verified 1024 px output. The studio and gallery are separate files. The generator never reads evaluation prompts, neural features or scores.
- [Reproduce the experiments](reproduce.md) or inspect [the new test results](final.json), [isolation measurements](report.json) and [factor comparisons](factor.json).

![Four selected holdout examples, each with the first seed](comparison.jpg)

The bus is easier to recognize, but the program also adds a basket and stairs. The cat floats above the television. A detector can reward the right nouns without noticing either mistake.

## Fresh comparison

We chose chroma transfer after comparing variants on the earlier Anchor prompts. Then we froze that choice and ran [a new manifest](holdout.json) of 48 PartiPrompts and 48 COCO validation captions. [Selection](holdout.py) excludes previously used rows, image IDs and prompt text in [the exclusion list](exclude.json), as well as exact training captions for the COCO portion. There is no vocabulary filter. Each system receives the same two seeds and text at 1024 × 1024. The reference is one-step BF16 SANA-Sprint 1.6B. Exposure of external models to these prompts is unknown.

| Metric | Anchor | Clarity | SANA-Sprint |
|---|---:|---:|---:|
| Correct caption first among 96 | 54 / 192 | 59 / 192 | 180 / 192 |
| PartiPrompts portion | 26 / 96 | 30 / 96 | 91 / 96 |
| COCO portion | 28 / 96 | 29 / 96 | 89 / 96 |
| Mean CLIP similarity | 0.2336 | 0.2377 | 0.3151 |
| LAION aesthetic proxy | 4.36 | 4.38 | 6.69 |
| Named classes detected | 48 / 104 | 56 / 104 | 98 / 104 |
| Every class detected in multi-class subset | 0 / 22 | 3 / 22 | 19 / 22 |
| Mean CLIP distance between seeds | 0.148 | 0.154 | 0.090 |
| Median RGB distance between seeds | 0.241 | 0.246 | 0.235 |
| Median RGB distance to nearest other prompt | 0.189 | 0.190 | 0.214 |

The new object renderer activated on 100 images. The other 92 matched Anchor byte for byte. On the active subset the correct caption ranked first for 35 images, up from 30. Across the full test the retrieval difference was **+2.60 percentage points** (95% interval −1.56 to +6.77). Mean alignment improved by 0.00412 (+0.00190 to +0.00640). The aesthetic proxy difference of +0.027 was inconclusive (−0.025 to +0.084).

The increase in named-class detection was **+7.69 percentage points** (+2.08 to +14.29). For 39 of the 48 COCO captions, a name or listed synonym matched a non-crowd category in that image's validation annotations. We checked each such category once per seed. For 11 captions there were multiple classes. This tests co-occurrence. It cannot establish correct counts, colors, poses or spatial relations. The detector was trained on photographs and misses some recognizable illustrations.

Intervals are paired percentile bootstraps over 10,000 resamples of prompt clusters within source. Each cluster keeps both seeds and all relevant classes together. No multiple-comparison correction was applied. [Scoring](judge.py) uses external OpenAI CLIP ViT-B/32 features, a LAION linear aesthetic head on the same features and torchvision Faster R-CNN ResNet50 FPN V2 at 0.50 confidence. No human votes entered the scores.

## What changed

[Anchor](../anchor) combines registered photographs to form objects, which can blur features that do not line up. [Clarity](clarity.js) keeps one coherent brightness pattern. The existing parser, poses, groups, layout, background, placement search and light estimates remain fixed. The code checks those invariants in the development sweep. The replication checks the object plans, placement and backgrounds.

1. [Fit](fit.py) uses 336 attributed COCO training instances from [Fusion](../fusion/sources.json), six per category in 56 categories. It maps masked crops to 128 × 128, removes contaminated edge colors and assigns an 8-bit brightness rank to each interior pixel. Zero marks the exterior. The representation also records 32 mean RGB colors ordered by brightness.
2. A seed selects one of three examples in a view. Two other examples provide colors at matching ranks. For chroma transfer, the renderer replaces the brightness of those colors with the selected object's own brightness at the corresponding rank. RGB clipping, prompt tint and ambient lighting can change the final brightness.
3. The optional deformation compares horizontal and vertical silhouette endpoints with the three-object mean. A smoothed 9 × 9 displacement grid and aspect-ratio interpolation control the change. The default leaves deformation off. Inspect the `ordinal` record for source IDs, weights, color tables and the grid. The older `photo` and `regions` records still drive placement and light estimates.
4. Objects without a fitted photograph retain their original representation. People are articulated drawings. A change to a nearby object can still affect their detection scores.

### Novelty and source dependence

The selected foreground retains the silhouette and brightness ordering of a specific training object. [A fidelity audit](fidelity.py) reconstructed the brightness table at all 336 source masks. Before clipping, tint, lighting and resampling, the median per-object absolute brightness error was just **0.61 levels out of 255**, and median Pearson correlation with the source was **0.9994**. This measures the normalized interior of the training crops, not final images. It shows why a rank transform should not be treated as evidence of novel shape synthesis.

Every generator produced 192 distinct PNG hashes on the replication. None had another prompt within 0.01 RGB RMS after reduction to 32 × 32. Seed differences can reflect wrong or arbitrary background choices. The [earlier backdrop audit](../anchor/README.md) also found local reuse. These tests cannot certify originality, and the reference training corpus was unavailable.

## Development experiments on the previous 96 prompts

The isolation test uses the 106 named category occurrences that Anchor actually planned out of 118 targets. An occurrence is a category in one seeded output. The six interventions retain the full scene's placement and lighting estimates. They remove other classes, suppress shadows, replace the backdrop with gray, keep just the largest instance, center it, then scale its longer extent to 640 pixels. The last stage can also shrink an object.

| Anchor detections | Full | Alone | No shadows | Gray | Largest | Centered | 640 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 106 | 41 | 42 | 42 | 32 | 31 | 35 | 32 |
| Photo-based objects, 58 | 29 | 29 | 30 | 24 | 24 | 28 | 31 |
| Articulated people, 40 | 10 | 8 | 8 | 6 | 5 | 5 | 0 |
| Other drawings, 8 | 2 | 5 | 4 | 2 | 2 | 2 | 1 |

Removing other classes recovered six detections and lost five. Switching from the shadow-free original background to gray recovered three and lost thirteen. At the largest scale the detector missed every stylized person. The examples show why the score needs visual inspection. The figure remains visible and clearly looks like a drawing. The pizza, meanwhile, becomes much easier to identify when enlarged.

![Anchor layers at different scales and in different contexts](isolation.jpg)

We also isolated a variant that transfers the full palette and mixes shape at 0.65. It scored 46/106 in complete scenes and 35/106 in the 640 px view. That variant is called `clarity` in the development files. **The final studio default and holdout candidate use `chroma`.** The [development report](report.json) and [replication](final.json) keep these results separate.

### Which part of the appearance matters?

We tested the eight combinations of borrowed brightness, borrowed chroma and shape mixing, plus Anchor. Of the 192 seeded images, 86 contained a fitted object. The counts below cover the entire development set. Anchor's 192 hashes and thresholded detections matched the previous experiment.

| Style code | Borrow brightness | Borrow chroma | Shape mix | Caption hits / 192 | Class hits / 118 |
|---|---|---|---:|---:|---:|
| anchor | Original blend | Original blend | — | 46 | 41 |
| self | No | No | 0 | 54 | 58 |
| chroma | No | Yes | 0 | 55 | 55 |
| luma | Yes | No | 0 | 48 | 50 |
| palette | Yes | Yes | 0 | 48 | 47 |
| bend | No | No | 0.65 | 53 | 54 |
| chroma_bend | No | Yes | 0.65 | 49 | 51 |
| luma_bend | Yes | No | 0.65 | 46 | 47 |
| clarity | Yes | Yes | 0.65 | 44 | 46 |

[Paired comparisons](factor.py) average each switch across all four settings of the other two. For the 86 affected images, borrowing brightness reduced retrieval by 7.27 percentage points (95% interval −12.21 to −2.91). Borrowing chroma changed it by −1.45 points (−4.65 to +2.03). Shape mixing changed it by −3.78 points (−8.43 to +0.58). The own-palette control had more detector hits than chroma transfer. We chose the latter for the replication because it recombines sources and had the highest development retrieval count. That one-image lead over the control could be noise.

![Selected development cases include both improvements and regressions](examples.jpg)

## Runtime and resource use

The fresh trial ran on a single RunPod NVIDIA L4 with an AMD EPYC 9254 host at $0.69 per hour. One-step SANA-Sprint ran first on CUDA. The two CPU renderers then alternated order by prompt and seed. These are warm batch-one elapsed times including PNG export and file writing. Chromium also sends a JSON program and base64-encoded PNG through Playwright. The reference uses Pillow compression level 1. Hardware paths and codecs differ.

| Fresh test | Median / p95 | Process RSS | Peak CUDA allocation | Approximate rental per 1,000 images |
|---|---:|---:|---:|---:|
| Anchor | 225 / 332 ms | 1.33 GB | None | $0.043 |
| Clarity, chroma only | 232 / 339 ms | 1.26 GB | None | $0.044 |
| SANA-Sprint | 674 / 682 ms | 6.54 GB | 10.92 GB | $0.129 |

The rental estimates assume continuous use at median latency on this machine, excluding initialization, fitting and evaluation. CPU memory sums a worker and its children and may double count shared pages. The reference reports high-water RSS and tensor allocation, excluding driver overhead. [Raw timings](fresh_time.json) and the [reference log](reference.jsonl) are included. The latency advantage does not compensate for the quality and composition gap.

## Sources

The [foreground](../fusion/sources.json) and [background](../habitat/sources.json) manifests list authors, links, source hashes and [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) terms. Adaptations include masking, cropping, warping, brightness ranking, quantization, blending and recoloring. Keep source credits with exports. [COCO](https://cocodataset.org/) annotations and Google and contributors' [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the studio for additional notices.

[PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip), [torchvision](https://github.com/pytorch/vision) and the [LAION aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) are used for evaluation.
