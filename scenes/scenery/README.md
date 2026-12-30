# Can photo regions improve the setting?

**The caption selects meaningful scenery, but the simpler vector version wins the main comparison.** On 96 new prompts with two seeds each, the vector renderer retrieved the intended caption first 86 times, the stitched version 72 times and one-step SANA-Sprint 190 times. The score measures discrimination among these captions. It cannot establish visual quality or exact adherence.

![First two setting pairs and first natural caption, seed one](scenes.jpg)

The bicycle nearly fills the frame and obscures the road. Changing its setting preserves the distorted wheel. In the dog example, the surroundings change from grass to snow, but the paws appear to float. In the last row, the chair hides much of the dog. All five rows use the first seed and the first prompts of their respective groups. The viewer includes every result.

## Try it locally

Run `python build.py` in this directory and open **scenery_study.html** in a browser. It works offline. Choose **Mountains** and **Beach** to see the same seed. Pin an upper, middle or lower region to hold it fixed across seed changes. Toggle **Show only the background** to see the effect of subtracting every foreground layer. Under **Comparisons**, switch seeds or open a recorded case in the generator. The studio defaults to the new method so the experiment is easy to inspect. The earlier renderer remains available as **Vector marks**.

The CLI, exact model files, optional randomized human comparison and benchmark commands are in the [reproduction guide](reproduce.md).

## Test design

All methods saw the same [96 prompts](prompts.json) and 192 prompt and seed combinations at 1024 × 1024. The comparison includes 960 main outputs and a separate 192-image background-only check. Each column below gives the number of draws whose original caption ranked first among all 96 using OpenCLIP ViT-B/32.

| Method | Setting pairs /64 | Natural captions /64 | Broader prompts /64 |
|---|---:|---:|---:|
| Prior vector renderer | 50 | 28 | 8 |
| Stitch with the training prior | 16 | 17 | 7 |
| Caption selection with straight cuts | 40 | 26 | 9 |
| Caption selection with optimized seams | 38 | 26 | 8 |
| One-step SANA-Sprint 1.6B | 64 | 62 | 64 |
| Diagnostic background alone | 9 | 10 | 3 |

- **Setting pairs.** Sixteen subjects in two settings each, with matched seeds. Relative to vectors, stitching changed retrieval by −18.8 percentage points (95% paired bootstrap interval −32.8 to −6.3). Relative to stitching without scene text it gained 34.4 points (+21.9 to +46.9).
- **Natural captions.** The [sampler](prompts.py) shuffles COCO validation caption records, takes distinct image IDs and excludes normalized training captions and earlier test prompts. Only text enters the generator. The change versus vectors was −3.1 points (−18.8 to +12.5). This sample cannot resolve a small difference.
- **Broader prompts.** Eight hand-written families with four prompts each. Stitched images scored zero in landscape, material, style, unusual combinations and written text. Only action, geometry and relations contributed hits. Twelve prompts produced no foreground, including four landscapes and eight prompts such as the teapot and astronaut. Both vector and stitched methods scored 8/64.

The [report](report.json) and [analysis](analyze.py) include cosine similarity, retrieval, aesthetic predictions, seed distances and detector scores. Intervals use 10,000 resamples of 16 subject pairs, 32 natural captions or eight prompt families, keeping seeds together. They describe these small sets. The methods are correlated and the intervals are unadjusted for multiple comparisons.

## What did the metric actually measure?

The [removal control](control.json) rerenders each stitched plan without foreground objects or interactions. In the two-way choice between settings for the same subject, the background alone picked the right text **61/64** times. With objects present it scored **57/64**. On the harder 96-way retrieval task, foregrounds raised the same set from **9 to 38**. The setting contrast tests scenery, and a convincing subject needs a separate check.

Faster R-CNN detected the primary requested class at confidence ≥0.5 on 30/64 vector images, 36/64 stitched images and 62/64 reference images. The stitched change of +9.4 points has a wide interval (−3.1 to +25.0). These are presence checks. A person counts for a hiker and a chair for a pair of chairs. No check here guarantees count, pose or contact.

The optimized paths lowered the mean RGB difference between overlapping source pixels at the cut from 46.6 to 28.2 on a 0–255 scale. That is the quantity the algorithm directly optimizes. The LAION aesthetic predictor also preferred smooth joins to straight cuts across all three groups, but preferred vectors to both. There were no human votes.

The renderer used 175 of 324 sources in 185 unique ordered triples. One region appeared in 22 draws. The largest mean boundary-defined share of a single background before foreground compositing was 40.1%. All 32 matched-seed setting changes switched at least one source. No control that ignored scene text switched sources. The source IDs were disjoint from foreground texture photos, part layout anchors and sampled validation image IDs.

## Why test framing next?

In **42 of 42** setting draws with a single planned object matching the primary subject, its box spanned at least 80% of the frame along one axis. Even prompts describing a distant landscape get this close crop. Among the 35 stitched and reference pairs where both had a primary-class detection, the median ratio of detected box areas was **1.95×**. The stitched box was larger in 26. This comparison is exploratory. It conditions on a detector succeeding in both outputs and uses SANA as a framing reference. See the [per-image framing audit](framing.json).

A useful next comparison would learn subject scale and vertical position from captioned training boxes, then test wide views against close-ups for unfamiliar subjects and settings. Keep the renderer fixed, measure box coverage and subject detection together, and check whether the requested scene remains visible. Do not tune the framing model on these outputs.

## Speed and reproducibility

A warmed replay produced the same 192 PNG hashes for each timed system as the scoring run. Times include generation, PNG encoding and transfer to Python. They exclude model loading and disk writes. The stitched version runs on CPU in Chromium and SANA-Sprint runs on one NVIDIA A40. Both used the same Xeon Gold 6342 host. Different hardware paths and encoders limit the comparison.

| Method | Median ms | p95 ms |
|---|---:|---:|
| Stitched scene | 218 | 303 |
| One-step SANA-Sprint | 474 | 504 |

## What changed

The foreground is the [part model](../structure) in predicted mode. The four non-neural methods produced identical complete plans after removing the scenery field on every draw. Foregrounds can differ between the two prompts in a setting pair because the parser sees the full text. Only comparisons across methods for the same prompt and seed isolate the background change.

1. [Harvest](harvest.py) reads COCO train2017 panoptic annotations. It screens 3,998 masks, excludes 1,276 earlier texture sources and selects six examples per material and height. Each of the 324 sources supplies one 448 × 196 WebP region. It discards objects, unclassified pixels and a small boundary margin before resampling. Nearest retained pixels fill the gaps, averaging 2.61% of each crop. Annotations can miss objects.
2. The existing [caption regression](../settings/fit.py) estimates a distribution over 18 materials at six heights. The [selector](scenery.js) compares the interpolated estimates to four labeled rows per candidate. It adds a penalty for filled pixels, a seeded perturbation and adjacent color and label costs. Dynamic programming chooses the lowest cost combination of three separate photographs.
3. A second dynamic program finds a low color difference path through each overlap, with penalties for turns away from horizontal and distance from the center. A 24-pixel transition blends the joins. The straight-cut control uses the same regions. The no-scene-text control replaces the background profile with the training prior. The original text still determines objects and placement.

This is a non-neural, example-based generator with explicit source reuse. The height roles, materials, search costs and blending operation were designed by hand. The mapping from captions to vertical profiles was fitted. Photographic content can be recognizable and inconsistent in scale, light or perspective. The model has no single 3D world.

### Sources and reuse

[Bank audit](bank.json) · [Raw programs and scores](archive) · [All preview strips](previews) · [Reproduction](reproduce.md)

The scenery bank includes 219 COCO license-4 and 105 license-5 images. The source records include Flickr links, file hashes, crop coordinates and license identifiers. Flickr returned author metadata for 260 of 324 images. For the other 64, follow the links to check credit before redistribution. Retain the exported JSON with images. The original photos use [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Photo adaptations are offered under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The reference model and annotations retain their own terms.
