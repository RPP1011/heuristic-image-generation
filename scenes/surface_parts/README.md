# Recovering detail in a non-neural text-to-image model

Can a learned surface replace photographic detail on editable objects? We compared a predictor that can access only a small color sketch with an encoder that keeps source-specific detail. Both use the [same vector fragments](../vector/README.md). We also ran a new comparison with one-step SANA-Sprint. The heuristic system remains far behind on natural scenes.

![Four fixed prompts with the vector model, predicted detail, encoded source detail and one-step SANA-Sprint](surface_comparison.jpg)

The four rows use fixed indices chosen before the reference renders. They show the first spatial prompt, first action prompt, a glass submarine and the first randomly sampled validation caption. See the full comparison for both seeds of every prompt, including failed requests.

## Run locally

From this directory with Python 3.10 or newer, run the following and open the two resulting files locally. No packages, network access, training photos or accelerator are needed.

```sh
python build.py
python viewer.py
```

- **surface_studio.html** generates 1024 × 1024 images. Change just the surface mode to hold the selected sources, prompt and seed fixed. Swap one side, move a joint or switch on the source overlay. The JSON export identifies the contributing photographs.
- **surface_study.html** contains the recorded renders, prompt reductions, timings, credits and scores. Toggle the controls to compare five methods. The embedded previews are downsampled to 320 px.

[Reproduction](reproduce.md) · [Measurements](report.json) · [Raw scores, traces, source records and logs](results.tgz) · [Fixed prompts](prompts.json)

## What the surface model learns

1. Start with two disjoint families per category. Each family has two first halves and two second halves. The vector generator picks one of each, then applies reflection, taper, bending, a join displacement and a width adjustment. We refitted 640 fragments and verified the vector checkpoint was byte-identical to the earlier one.
2. Retain a **32 × 32 RGB sketch** per fragment. Before downsampling, fill missing areas from the nearest retained pixel. Rasterization uses the original vector contours. Invert the local deformation for each visible pixel and use the same narrow blend at the join for every raster mode.
3. From six other photographs in each of 80 categories, collect 93,452 paired coarse and fine luminance patches across three scales. The 480 source photographs for this step are disjoint from all 640 fragment photographs. They are still COCO training data.
4. **Prediction** selects one of nine ridge regressions using the local edge direction or a low-gradient bin. It converts a centered 4 × 4 neighborhood to a 4 × 4 correction to bilinear interpolation. Apply it repeatedly at 64, 128 and 256 pixels. All levels share the same regressions. The test decoder verifies that deleting the source detail codes and dictionary does not change these outputs.
5. **Encoding** learns 192 normalized residual patches with k-means on 24,000 tiles. For each active tile in a source fragment, retain a pattern index and a quantized strength. Use the selected corrections at the same three scales. This is lossy storage of source information. The rotated control reverses each 4 × 4 pattern in place while preserving its strength and position.

The strict parser, optional phrase projection, layout, inverse mapping, tint and fragment-selection policy are shared. Outputs depend on labeled examples and preserve local structure from training. No neural features enter fitting, prompt reduction, selection or rendering.

## How much source detail persists?

Before applying scene transformations, decode each fragment, resize to its 192 px source frame and compare the interior with the warped source photograph. Erode five pixels at the outline and subtract a two-pixel Gaussian blur to isolate fine luminance variations. Require at least 100 eligible pixels and nontrivial source variation. This leaves 639 of 640 fragments.

| Surface | Median high-frequency correlation | Median absolute luminance error, 0–255 |
|---|---:|---:|
| Coarse | .274 | 11.31 |
| Predicted | .296 | 10.17 |
| Encoded | .878 | 5.95 |
| Rotated | .150 | 12.84 |

Prediction retains the mask and color sketch. Its lower correlation cannot establish originality. Rotation destroys alignment within patches and reduces the amplitude of the resulting high frequencies. It is an imperfect control for detail energy.

## New comparison with SANA-Sprint

We froze the renderer before testing 32 new prompts, two numeric seeds each, at 1024 × 1024. Six contrast pairs test changes to spatial order, color assignment, action, quantity or setting. Eight descriptions go outside the narrow vocabulary. Twelve captions come from randomly selected COCO validation images. No validation images enter the renderer. Normalized exact training captions and the previous 48 prompts were excluded. The earlier parser used aggregate validation diagnostics. The reference model's training set was not audited. These 32 prompts are now development data.

We used the [one-step 1.6B reference](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers) in bfloat16 with no intermediate timesteps. Each pipeline received the original text. The heuristic run automatically used the studio's first simplification when strict parsing failed. The reference ran separately and never supplied training data or intermediate features. Matching seed numbers does not align the underlying random samples.

Four prompts parsed directly, 27 used the simplified descriptions and one failed on both seeds. The heuristic lost actions, materials and environments, and sometimes inserted unrelated objects. For example, “A tiny glass submarine floating inside a goldfish bowl” became “boat and bowl”. A teapot shaped like a dragon became “tennis racket and train”.

| Method | Correct caption ranked first, all 64 | Correct over paired alternative, 24 | Aesthetic estimate | Caption cosine | Seed distance | Nearest training cosine |
|---|---:|---:|---:|---:|---:|---:|
| Original vector | 20 | 11 | 4.33 | .215 | .148 | .714 |
| Coarse | 21 | 12 | 3.71 | .219 | .124 | .720 |
| Predicted | 21 | 11 | 3.75 | .222 | .131 | .711 |
| Encoded | 23 | 12 | 4.31 | .228 | .141 | .718 |
| SANA-Sprint | 56 | 16 | 6.69 | .341 | .071 | .773 |

- OpenCLIP ViT-B/32 QuickGELU with OpenAI weights ranks all 32 original captions against each image. Missing outputs count as misses. On the open descriptions alone, encoded detail scored **2/16** and SANA-Sprint **16/16**. The paired column compares only the original prompt against its counterpart. Even the reference missed eight of 24 such tests. This is a proxy for composition with known ambiguity, especially for swapped roles.
- The other columns are means on the 62 matched draws, or 31 matched seed pairs. The [LAION aesthetic regressor](https://github.com/LAION-AI/aesthetic-predictor) also uses OpenCLIP features. These estimates are correlated. No human ratings were collected. The encoded version trailed the reference in top-one retrieval by 51.6 percentage points (95% bootstrap interval 31.8 to 72.4 points behind), with both seeds and both sides of each contrast resampled together. The sample is small and the confidence interval describes this prompt mix.
- Seed distance is one minus cosine similarity between the two outputs for a prompt. A large distance can reflect instability or omissions. Nearest training cosine compares the whole image with all 3,200 COCO training photographs in our bank. Context, image style and the subject can all affect this metric. SANA-Sprint has the highest nearest cosine even though our bank was never provided to it. Whole-image similarity alone is a poor test of copying. The aligned fragment audit above is more informative for this particular generator.

## Cost on one host

One RunPod host provided an AMD EPYC 9354 CPU and a 16 GB RTX 2000 Ada. Each method ran one image at a time. The non-neural renderer ran in Chromium on the CPU. The standalone reference ran afterward on the GPU. Timings exclude initialization, PNG encoding and disk writes. The heuristic timer adds parsing and rendering and excludes browser automation overhead. The reference timer includes text conditioning and synchronized GPU inference. The first matched draw of each method was discarded.

| Method | Median | p95 |
|---|---:|---:|
| Original vector | 7.8 ms | 10.3 ms |
| Coarse | 50.2 ms | 78.2 ms |
| Predicted | 58.4 ms | 91.0 ms |
| Encoded | 54.0 ms | 83.2 ms |
| SANA-Sprint | 847.6 ms | 933.4 ms |

The predicted-detail replay had a maximum sampled resident footprint of 777 MiB across the driver and browser processes. This sum can count shared pages more than once and miss transient peaks. The reference process reported a 5.93 GiB peak resident footprint and 10.17 GiB peak PyTorch GPU allocation. The pod rate was $0.24/hour including the GPU. These compute observations accompany substantially different image quality.

## Controlled object benchmark

[GenEval](https://github.com/djghosh13/geneval) uses public prompts inspected during development. This system's grammar and category set are designed around them. We used its external Mask2Former and CLIP judge. All methods below have one 1024 px sample per prompt with seed 40931 + 4 × prompt index. These scores are separate from the new SANA comparison.

| Task | Vector | Predicted | Encoded |
|---|---:|---:|---:|
| Single object, 80 | 16 | 49 | 69 |
| Two objects, 99 | 10 | 44 | 60 |
| Count, 80 | 14 | 31 | 49 |
| Colors, 94 | 17 | 27 | 53 |
| Position, 100 | 12 | 52 | 68 |
| Color binding, 100 | 7 | 12 | 31 |
| Task macro-average | .141 | .395 | .606 |

- The encoded version scored 21.1 percentage points above prediction (paired 95% bootstrap interval +17.0 to +25.1), and 13.1 points below the [earlier photo blend](../README.md) (−17.6 to −8.7). We added the full encoded run after seeing its strong first 80 results. The corresponding vector and blend scores are archived in their original studies.
- On those 80 single-object prompts, coarse color alone passed 46. The predictor gained seven and lost four relative to coarse (+3.75 points, interval −3.75 to +12.5). Rotating the source codes reduced passes from 69 to 43. These results suggest preserving continuous color information recovers much of the loss from reducing each fragment to nine pigments. The small extra benefit from learning edge filters remains uncertain.
- With **four seeds** per single-object prompt, prediction passed 205/320 against 59/320 for vector. The paired intervals use 10,000 bootstrap draws and resample whole prompts within tasks. Extra seeds for the other surface modes were not run.

## Implications

The main remaining errors precede texture synthesis. In the dog-and-cat example, the projection inserts a person and discards the chase and garden. In the submarine example, the layout has no containment operator. A useful next comparison would hold appearance fixed while testing whether the model can preserve roles, actions and relative geometry through planning, then evaluate those relations separately from object presence.

The original photographs are [COCO](https://cocodataset.org/) train2017 examples tagged with Flickr license IDs 4 ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)) and 5 ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)). The vector checkpoint lists the fragment sources, including creator names for 523 of 640, and pool_sources.json in the results archive records the filter and pattern training pool, including names for 386 of 480. Where the lookup failed, the records retain Flickr links and COCO IDs. The altered illustrations, fragment fields and comparison plate are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
