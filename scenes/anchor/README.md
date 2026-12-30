# Anchor · Can surface placement and lighting make a collage look coherent?

**The placement model learned a weak preference for real locations. It didn't improve caption retrieval.** In a 96-way comparison, CLIP retrieved the right prompt from 46 of 192 Anchor images. Gather got 48 and one-step SANA-Sprint got 182. Many errors start during interpretation. For example, a word association added a rainbow and stairs to a sports car.

## Try it offline

Download [anchor_studio.zip](anchor_studio.zip), extract it and open the HTML. Enter a description or try the initial bicycle example. Move the placement slider and toggle **Show surfaces and contact points**. White boxes follow the layers, gold dots mark near-bottom pixels and colors show the surface labels. Compare the original Gather renderer against placement alone, shadows, lighting and all effects. Save a 1024 × 1024 PNG and its JSON program together.

The [reproduction guide](reproduce.md) builds a larger lab with a 96-prompt gallery, two seeds, fine texture and an experimental parser switch. Open **Compare** and edit a case to start with the same low-resolution background used for the primary measurement. The generator operates offline with no neural models, test gallery, image search or scorer required.

![Three first-seed examples with two supplemental variants](examples.jpg)

These are selected examples. The gallery covers every seed in the main experiment. The printed ranks compare each output to the entire list of 96 captions. A high rank can come from drawing just one distinctive noun correctly.

## How the foreground meets the scene

1. [Gather](../gather) and its predecessors turn words into a scene graph with drawings, articulated poses, masked photographic fields, spatial relationships and groups. [Habitat](../habitat) recombines 25 tiles from four masked training photographs. The seed fixes the scene. None of the lighting options changes the choice of subjects, their relative positions or the background tiles.
2. [Fit](fit.py) takes every eighth COCO train2017 panoptic image by sorted index, excluding all 160 backdrop donors from frequency estimates. It samples five surface labels under each of 38,177 object boxes. Each category distribution shrinks toward the overall frequencies with 80 pseudo-observations. Bottom heights use a median and scaled median absolute deviation. The model covers 80 categories and a fallback. A separate 60 × 60 label map for each donor fills holes with the closest known surface. One donor has no labels.
3. [Anchor](anchor.js) follows the tile assignments and horizontal flip to assemble a surface map. It evaluates 221 translations, rejects new cropping and penalizes distance. Each visible layer votes using log surface probability and bottom height. Moving all layers together preserves hand attachments and group layout. A single translation cannot put every layer on a different support.
4. Local RGB, brightness and the left-to-right brightness difference around each layer control exposure, tint and reflected light. A blurred, flattened silhouette and near-bottom contact marks replace the fixed drop shadow. Airborne words suppress contact. These are screen-space approximations. No 3D normals or depth buffer are recovered.

In the JSON program, inspect `integration.fit` for displacement and `integration.layers` for the estimated light, bounding boxes before translation, sampled label IDs and selected category model. [Analyze](analyze.py) checks shared scene plans and translations for all primary variants.

### A placement test independent of image scores

[Ground](ground.py) compares the actual bottom center of a validation box with one random valid alternative of the same size in the same labeled scene. These 12,864 objects in 4,208 COCO validation images were excluded from the fit. This test knows true box sizes and uses inpainted annotation maps. It does not measure how often a rendered object looks grounded.

| Location score | Pooled | By category |
|---|---:|---:|
| Surface only | 52.34% | 55.42% |
| Height only | 50.96% | 52.67% |
| Surface and height | 51.37% | 54.99% |
| Surface at fixed height | 50.86% | 51.64% |

Ties count half. The combined category score improved over category height alone by 2.32 percentage points (95% bootstrap interval by image 1.68 to 2.98). Surface alone scored slightly higher than the combination. With height fixed, 69.4% of comparisons tied. This leaves very little evidence about horizontal location.

## Same prompts and seeds

[Selection](prompts.py) samples four previously unused PartiPrompts rows up to 350 characters per category, followed by 48 shuffled COCO val2017 captions from distinct images. It excludes earlier splits listed in the script and exact COCO training captions after trimming and lowercasing. No vocabulary filter favors the renderer. The [manifest](prompts.json) records each source ID and both seeds. The benchmark uses a one-step BF16 SANA-Sprint 1.6B reference with the same text, seeds and 1024 × 1024 output size. SANA-Sprint training exposure is unknown.

| Renderer | Parti hits / 96 | COCO hits / 96 | Overall / 192 | Alignment | Aesthetic proxy |
|---|---:|---:|---:|---:|---:|
| Gather | 21 | 27 | 48 | 0.2288 | 4.447 |
| Placement | 22 | 22 | 44 | 0.2295 | 4.454 |
| Placement + shadow | 21 | 24 | 45 | 0.2295 | 4.465 |
| Placement + light | 22 | 25 | 47 | 0.2295 | 4.468 |
| Anchor | 21 | 25 | 46 | 0.2296 | 4.480 |
| SANA-Sprint | 91 | 91 | 182 | 0.3137 | 6.542 |

One hit means the true caption ranked first among **all 96** prompts using normalized OpenAI CLIP ViT-B/32 similarity. Alignment is the mean similarity. The LAION linear aesthetic head shares the CLIP encoder. Neither score is a human judgment. The [full report](report.json) includes within-source retrieval and paired intervals from 10,000 bootstrap resamples of prompts within source, keeping each seed pair together.

The foreground moved in 177 of 192 renders. The change from Gather to Anchor was −1.04 percentage points on caption retrieval (95% interval −4.69 to +2.60), +0.00075 in alignment (−0.00135 to +0.00283) and +0.032 on the aesthetic proxy (−0.020 to +0.083). These estimates do not establish a benefit. The [comparison sheet](scenes.jpg) shows the same objects moving across conditions, including a family of owls reduced to one owl and a cat sitting beside a laptop instead of in front.

## Follow-up experiments on the same prompts

The [texture experiment](texture.py) keeps the program and tile assignments. [Detail](detail.py) extracts luminance residuals at 480 × 480 from the original 160 background donors. A dilated exclusion mask suppresses annotated foregrounds. [Weave](weave.js) blends the residuals with the same tile boundaries before the light probes run. The wrong-donor control cycles the four residuals by one, keeping the base colors and high-frequency material pool. Both detail variants include a 120 to 480 px resampling step.

| Variant | Hits / 192 | Alignment | Aesthetic proxy |
|---|---:|---:|---:|
| Coarse Anchor | 46 | 0.22957 | 4.480 |
| Wrong donor | 45 | 0.22948 | 4.340 |
| Aligned detail | 47 | 0.22901 | 4.590 |
| Aligned + prefer named objects | 47 | 0.22876 | 4.543 |

Aligned detail improved the aesthetic proxy by 0.111 over coarse Anchor (95% interval 0.061 to 0.161) and 0.250 over the wrong donor (0.190 to 0.308). The increase over the wrong donor suggests the placement of detail matters. There was no clear gain in prompt retrieval. The score can reward photographic texture even when the subject is incorrect.

In the original plan for the sports car, “bend” became a rainbow and “road” became stairs. The [parser experiment](literal.py) reruns the basic vocabulary matcher without word associations whenever it can find a direct object. With no match it retains the old fallback. Pose, group and spatial rules may still introduce other objects. These variants were developed after inspecting cases. Estimates are exploratory and need new prompts for confirmation.

The parser switch removed both spurious objects from the sports car example. It changed 42 images across 21 prompts, leaving total retrieval unchanged at 47. In fact the first car image fell from rank 1 to 3. The car still floats, and deleting other objects enlarges rendering defects. Correcting a particular word association is insufficient.

## Do the requested objects make it into the picture?

For 42 of the COCO captions, a noun or listed synonym also has a non-crowd annotation in the corresponding validation image. [Targets](targets.json) contains those classes. We used [Faster R-CNN ResNet50 FPN V2](presence.py) with torchvision COCO_V1 weights as an external detector on generated images, counting each named category at most once per image. The cutoff here is 0.50. This checks co-occurrence, leaving counts, colors, depth and spatial relationships untested.

| Method | Detected / 118 named classes across images | All detected / 84 images | All detected / 30 multi-class images |
|---|---:|---:|---:|
| Gather | 41 | 26 | 2 |
| Anchor | 41 | 23 | 1 |
| Aligned detail | 42 | 23 | 1 |
| Aligned + prefer named objects | 41 | 23 | 2 |
| SANA-Sprint | 115 | 81 | 27 |

With the confidence threshold relaxed to 0.30, the last column becomes 3/30 for Anchor and 29/30 for the reference. At 0.70 the values are 1/30 and 26/30. This small diagnostic uses a detector trained for photographs, so it can miss recognizable drawings. It also relies on a fixed vocabulary, which excludes six captions entirely and ignores unsupported concepts.

The [program inventory](inventory.py) matched 106 of 118 requested class occurrences using foreground names and a small alias table. It found all classes in 74 of 84 plans and 24 of 30 multi-class plans. Of the 106 name matches, only 41 crossed the detection threshold. Names are an imperfect proxy, especially for aliases and objects represented as scenery. Even with that caveat, the discrepancy calls for a direct test of whether shape, internal texture and occlusion make a planned object recognizable. A useful next experiment would render the same objects alone, against a common field and in their final scene to separate object synthesis from context and overlap.

## How much comes straight from training photos?

[Reuse](reuse.py) checks all 160 original backdrop photographs, including horizontal flips. It reduces each image to 128 × 128 RGB in [0,1] and compares the same spatial positions across an 8 × 8 grid. A 16 × 16 donor patch qualifies only if its RMS spatial contrast is at least 0.05. Below are the fractions of all 12,288 generated patches per method with a close match. The stricter threshold is about 10 levels per channel out of 255.

| Method | Patch RMS < 0.04 | Patch RMS < 0.08 | Smallest whole-image RMS |
|---|---:|---:|---:|
| Gather | 21.07% | 47.20% | 0.1404 |
| Anchor | 20.44% | 47.23% | 0.1336 |
| Aligned detail | 28.03% | 47.55% | 0.1346 |
| Wrong donor | 15.12% | 44.96% | 0.1340 |
| SANA-Sprint | 0.024% | 12.13% | 0.1347 |

Every strict match for Anchor and aligned detail pointed to one of the four selected donors. Whole-image distances alone miss this. The higher threshold also matches unrelated scenes. The test measures local reuse of known background material. It misses displaced, warped or recolored copies and does not cover all foreground sources or the SANA-Sprint training set. It cannot certify originality or compare memorization across complete training corpora.

## Variation, latency and resources

Both primary models produced 192 distinct PNGs. No output came within 0.01 RGB RMS at 32 × 32 of another prompt in the same set. Four Anchor outputs had no foreground. Seed variation can reflect mistakes, particularly when a change in seed selects a new backdrop for an unknown word.

| Batch one | Anchor | SANA-Sprint |
|---|---:|---:|
| CLIP cosine distance between seeds, mean | 0.144 | 0.097 |
| RGB RMS between seeds, median | 0.235 | 0.233 |
| Closest other prompt RGB RMS, median | 0.192 | 0.210 |
| Median / p95 elapsed time including export | 454 / 755 ms | 978 / 1,019 ms |
| Sampled or peak process RSS | 0.93 GB | 6.40 GB |
| Peak CUDA allocation | None | 10.92 GB |
| Exact 1024 px PNG replay | 192/192 | 192/192 |

The two timed passes ran sequentially after loading on the same RunPod instance with an Intel Xeon Gold 6133 and NVIDIA RTX A4000 at $0.25 per hour. Chromium ran the heuristic renderer on CPU. Playwright exported each image as PNG with base64 decoding and a JSON program. One-step BF16 SANA-Sprint used CUDA synchronization and Pillow PNG compression level 1. The different encoders, compute paths and variable shared host speed make this an end-to-end comparison. The cost at median latency under continuous use of this rented machine would be about $0.032 and $0.068 per 1,000 outputs respectively, excluding startup, training and evaluation.

Anchor memory sums the sampled worker and children during generation and can double count shared pages. Reference memory uses process high-water RSS. Tensor allocation excludes driver overhead. The timings apply to the two primary models only. The lab preloads extra textures and example data.

[Reproduce the measurements](reproduce.md) or generate a [randomized blinded ballot](blind.py) to review full-resolution image quality and adherence. No human votes entered these results. The renderer remains far below the reference on broad prompts.

## Sources

- [Backdrop photo credits](../habitat/sources.json) and [foreground credits](../fusion/sources.json) list authors, links and [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) terms. Adaptations include masking, resizing, inpainting, quantization, warping, fine detail extraction, recoloring and blending. Preserve applicable credits when sharing.
- [COCO](https://cocodataset.org/) captions, masks, boxes and keypoints and [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches by Google and contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The renderer uses adapted strokes, group statistics, layouts, word counts and shapes.
- [PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip), [torchvision](https://github.com/pytorch/vision) and [LAION aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) are used only for benchmarking. Exposure to evaluation prompts by the reference model and evaluator is unknown.
