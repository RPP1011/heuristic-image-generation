# Can a better surface make the object easier to recognize?

The most useful result is an editing control. Changing one color now preserves the rest of the scene plan in 32 tested cases. Image quality and language coverage remain well short of SANA-Sprint. The combined filters recovered 105 of 192 prompts in a retrieval test, against 109 for the previous renderer and 188 for SANA-Sprint.

This experiment keeps the previous [scene planner and surroundings](../surroundings) and changes the pixels inside its foreground objects. The generator runs without neural networks, a GPU, a server or a network connection. The independent reference and automatic evaluators use neural models.

From the repository root, run

```sh
cd scenes/relief
python build.py
```

Open **relief_study.html** in a browser. Try the same seed in Previous and Combined, then change the light direction and inspect the colored normal map. The map depicts the first eligible form after deformation and flipping, before placement. Red points right, green points down and blue points toward the viewer. Use Comparisons to see every draw, including missing subjects. Use **relief_studio.html** for a smaller generator without benchmark results. [Reproduction instructions](reproduce.md) cover offline analysis, command-line generation, the Node API and fresh comparisons.

![First seed for prompts 1, 2, 3, 33 and 89](scenes.jpg)

## Three operations on the same form

All five heuristic columns share an object list, views, region programs, layout and setting for each caption and seed. The [analysis](analyze.py) also checks the per-form opacity hashes. The new [operators](relief.js) do not move any vertices, recover hidden surfaces or add object classes. They act on eligible 256-pixel layers before compositing at 1024. The person renderer is separate.

| Column | Intervention |
|---|---|
| Previous | Previous studio in directed mode. It offsets the target RGB by a fixed linear luminance term. |
| Tone curve | For a tinted layer, find the opacity-weighted 4th, 50th and 96th percentiles of luminance. Map the median to the requested color. Move the tails toward near-black or near-white with a minimum tonal span. |
| Fine detail | Subtract synthesized luminance from the aligned training crop. Remove the local 7 × 7 weighted mean of this error and add the bounded residual to each channel before warping. |
| Relief | Approximate height from the warped opacity at four scales. Differentiate it into a field of unit normals and add directional diffuse and specular light. Reflect the light direction when the form is mirrored. |
| Combined | Apply fine detail, fit the tint curve and light the result. |
| SANA-Sprint | Independent one-step BF16 reference using the original prompts. |

The detail operation explicitly reuses high spatial frequencies of the first source crop. The learned region colors, dictionary and deformations are inherited. The new filters and lighting coefficients are hand-written. Shading estimates curvature from the outer mask only. A broad wheel can look inflated and a printed stripe does not generate a ridge. Specular highlights can conflict with the original lighting.

## Design

Two seeds per prompt, 96 prompts, six methods and 1,152 PNGs at 1024 × 1024. The [prompt generator](prompts.py) excludes previous benchmark captions, previous validation image IDs, layout inventory images and normalized matches to COCO training captions. This split is held out from this experiment's checkpoint. Pretraining overlap for the reference or the evaluators is unknown.

- 16 authored color contrasts, 32 captions total. Only the color and necessary article vary. Each pair shares its two seeds.
- 40 random remaining COCO validation captions sampled with one caption per image.
- 16 more validation captions containing color words. Some words are ambiguous, including orange as a fruit.
- Eight authored open challenges involving unusual materials, composition, illustration and lettering.

[Target classes](targets.json) were annotated from captions before viewing outputs, with repeats collapsed. This is a supported-class diagnostic. For example, a submarine is outside the vocabulary and a teacup counts as a cup. Some ordinary tables are mapped to dining table. A detector hit does not verify instance count, spatial relations, realism or the correct material.

## Results

| Method | Top 1 / 192 | Pairs / 64 | Random / 80 | Color words / 32 | Open / 16 | Detected / 216 | Aesthetic | Diversity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous | 109 | 63 | 30 | 15 | 1 | 166 | 5.555 | 0.087 |
| Tone curve | 104 | 58 | 29 | 16 | 1 | 168 | 5.585 | 0.088 |
| Fine detail | 110 | 63 | 31 | 15 | 1 | 172 | 5.583 | 0.088 |
| Relief | 108 | 60 | 31 | 16 | 1 | 167 | 5.577 | 0.087 |
| Combined | 105 | 59 | 30 | 15 | 1 | 172 | 5.605 | 0.088 |
| SANA-Sprint | 188 | 62 | 78 | 32 | 16 | 205 | 6.594 | 0.082 |

[Top 1](report.json) counts how often OpenCLIP ViT-B/32 ranked the correct caption first among 96. The four prompt columns partition that count. Detected counts requested classes found by Mask R-CNN ResNet-50 FPN v2 at confidence ≥0.5. Aesthetic is a LAION linear predictor. Diversity measures image embedding cosine distance between the two seeds. All are proxies. Higher diversity can reflect errors and the aesthetic score is sensitive to style.

Combined changed 178 of 192 outputs. The operators processed 236 layers across these images. The tone curve applied in 80 images with explicit tints. Compared with Previous, Combined gained 0.050 aesthetic points (95% bootstrap interval +0.005 to +0.100) and lost 2.1 percentage points in caption retrieval (−4.7 to +0.5). Fine detail alone tied the combined class count and got five more captions right. The numbers do not establish an overall win for any new variant. Combined remains in the demo to expose all controls.

Compared with SANA-Sprint, Combined trailed by 43.2 points in retrieval (−50.5 to −35.9) and 0.989 aesthetic points (−1.230 to −0.752). The mean diversity difference was +0.006 (−0.009 to +0.020). Intervals use 10,000 bootstrap resamples of matched pairs and single captions, preserving the seed grouping and the one-third pair weight. They do not correct for multiple comparisons. There are no human ratings.

## What changed when the color changed?

When the caption changes, the planner can use the color word as evidence for a different scene. On the 32 same-seed comparisons, **zero** retained identical object names, bounding boxes and view indices as a group. That count includes any numerical box change. In the first example, changing red to green enlarges the apple and moves the shadow.

I added an exploratory **Stable color edits** option after observing this drift. It looks for one color immediately before a known noun, removes the color, normalizes “a” or “an” and plans that caption. If the target maps to exactly one eligible object without part edits, the renderer applies the original tint to it. Ambiguous or unsupported bindings fall back to Combined. The exported program includes the planning caption, target name, index and color. No benchmark labels or pair IDs enter the generator.

![Color edits using the first four pairs and first seed](contrasts.jpg)

The [intervention](stable_report.json) preserved the plan across **32/32** contrasts while changing every PNG. The [check](stable.py) removes only the color fields, final foreground hash and light-change statistic before testing equality. This is a test of plan stability. Reflections and shadows can still depend on the modified pixels. Combined and Stable both got 64/64 two-way choices. Stable recovered 58/64 captions against the entire set, compared with 59/64 for Combined. These pairs motivated the feature, so they cannot serve as independent evidence that it generalizes.

## Why color accuracy can mislead

On the paired captions, Combined got all 64 two-way choices but only 49 [joint hits](joint.json), requiring the right color caption **and** detections of all listed classes. The previous renderer got 46 and SANA-Sprint got 60. Combined minus Previous was +4.7 percentage points with a 95% interval of 0.0 to +9.4.

A separate [local test](local_color.py) compares pixels within the main subject's highest-confidence detection mask against the two named CSS colors in CIELAB. It counts a success when the median distance difference favors the requested color. A missing detection at 0.5 counts as a failure. Only the paired captions enter this check.

| Method | Main mask found / 64 | Correct local color / 64 | Both colors correct / 32 |
|---|---:|---:|---:|
| Previous | 47 | 45 | 19 |
| Tone curve | 48 | 44 | 19 |
| Fine detail | 50 | 48 | 22 |
| Relief | 46 | 43 | 17 |
| Combined | 49 | 45 | 20 |
| SANA-Sprint | 62 | 47 | 16 |

The [estimated difference](color_report.json) between Combined and SANA-Sprint is −3.1 points with a wide interval of −23.4 to +15.6. A bike with blue tires may score better here than one with a blue frame and black tires. Swatches ignore illumination and multi-material surfaces. This shortcut can reward unrealistic recoloring.

## Where to work next

The [class audit](subjects.json) finds a planned instance for 212 of 216 supported class requests. Of 44 detector misses in Combined, 40 had a planned object. For example, four backpack requests and four chair requests had a planned instance and no detector hit. These numbers include both seeds, so that is only two distinct captions for each. The diagnostic viewer can overlay the planned boxes.

Sixteen open draws expose a different failure. In ten, there is no planned subject. The **only** top-ranked open draw for Combined asks for a translucent jellyfish beneath an orange moon. The sole planned object is an orange fruit. The comparison sheet also shows a missing plate and a sitting dog for a sleeping-dog prompt. A retrieval score alone cannot tell us which entity or relation is missing.

The next experiment should evaluate whether an unseen noun phrase can be grounded using shared parts and relations without adding a class-specific template. It should score the intended object and action separately, including unsupported nouns and attributes that are also nouns. More surface tuning cannot repair an empty or incorrect scene plan.

## Timing and resources

The timed replays ran sequentially on the same RunPod machine with a Xeon Gold 6342 CPU and one RTX A5000, priced at $0.27 per hour. Both systems generated 192 batch-one PNGs and reproduced their original hashes. Timing excludes process startup, loading and evaluator runs. The CPU path includes Chromium UI updates, program transfer and PNG export through Playwright. The reference includes CUDA synchronization and PNG encoding at compression level 1. Different export paths and background activity limit precision.

| System | Median | Mean | 95th percentile | Host memory | GPU allocation | Busy cost / 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Combined on CPU | 381 ms | 395 ms | 585 ms | 1.25 GiB | None required | $0.030 |
| SANA-Sprint on GPU | 503 ms | 507 ms | 526 ms | 6.13 GiB | 10.17 GiB | $0.038 |

The mean favors Combined and its slow tail is worse. The cost column extrapolates continuous serial execution at the measured mean and the same rental rate. Actual setup, storage and idle time are excluded. The heuristic host figure is the highest sampled sum of worker and browser RSS during bulk generation and may double-count shared pages. The reference reports peak process RSS and peak PyTorch allocation. These are estimates with different measurement boundaries.

## Source reuse and verification

The [external screen](similarity.py) compares each full image to 1,288 checksum-verified object and material source photos. Median, 95th percentile and maximum nearest-photo cosine are 0.732, 0.795 and 0.859 for Combined, versus 0.771, 0.882 and 0.933 for SANA-Sprint. In ten Combined outputs the nearest photo was among the program's declared sources. Both systems emitted 192 unique PNG hashes.

This gallery cannot rule out memorization. Whole-image similarity can miss crops, recoloring and reuse of individual layers. It also favors shared photographic style. The generator reuses foreground material by construction. The reference training set is unknown here.

[Lighting checks](checks.json) verified horizontal light direction under reflection and no alpha changes on a circle. Zero-strength settings reproduced the corresponding control images on 16 subjects. The browser smoke test replayed 60 full-resolution PNGs, exercised region editing and verified mobile width. The original surface studio matched all 192 control outputs. A clean build reproduced both HTML files, the analysis reports and the first Combined image.

Photo adaptations in the heuristic examples are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep the program JSON with exported images. It identifies source photographs and authors with COCO codes 4 ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)) and 5 ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)). Adaptations include masking, deformation, recoloring, residual transfer and compositing. See [stable example credits](contrast_credits.json) and the study's program and credits panels.
