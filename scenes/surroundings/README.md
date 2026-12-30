# What is the subject sitting on?

**Surface cues help caption matching, but image quality still trails SANA-Sprint.** The previous renderer matched 78 of 192 captions, the learned variant with textures matched 90 and the version with explicit word handling matched 102. SANA-Sprint matched 187. All three heuristic methods matched only 2 of the 16 open challenges.

Experiment 34 adds two editable decisions to the [shared-light renderer](../world). A model predicts the surface underneath the main subject and a second surface or scene behind it. The generator uses counts, procedural drawing, reused image parts and geometric rules. SANA-Sprint, OpenCLIP and Mask R-CNN run separately for comparison and evaluation.

![A fixed blue cup with four surroundings](demo.jpg)

These four Node renders have the same foreground plan and pre-lighting raster. Each column uses a separate caption for the setting. The caption above the second image asks for a white blanket. The generated fabric is gray and flat. The model still struggles with folds and color. [Program](demo.cjs) · [Sources](demo.json).

## Try it

```sh
cd scenes/surroundings
python build.py
```

Open **surface_study.html**. Enter “A blue cup.” and set seed **548775**. Click **Generate**. In **Change surroundings only**, enter “a brick wall and a wooden table” and press Enter. Change that field to “on a striped tablecloth”. The foreground stays fixed. The **Underneath** and **Behind** selectors let you assign individual materials. **Program JSON** exports the choices, cue weights, contact points, ground line and source credits.

The smaller **surface_studio.html** omits the gallery and evaluation data. See [reproduction instructions](reproduce.md) for the CLI, Node interface and tests.

## Learning from masks

1. [extract.py](extract.py) downsamples COCO train2017 panoptic masks to 48 × 48. It finds the largest non-crowd object and measures the lower outline along each occupied column. A weighted vote favors the six pixels below the bottom portion of that outline. A second vote emphasizes pixels above and around the object. Background pixels elsewhere provide context when the contact is cropped.
2. We grouped the annotations into 12 surface and 12 background families. The [checkpoint](surface.json) adds one byte per scene to the existing [training index](../frames). It also records each surface's median upper edge, estimated from the tenth percentile of its visible pixel heights. No RGB photographs are needed for this fit.
3. [estimate.js](estimate.js) joins each caption word and bigram to its training scenes. Repeated mentions in different captions for the same photo weigh more. Smoothed log frequency ratios score each material. The strongest cue gets the highest weight, limiting the effect of correlated terms. Each pairing gets a correction based on how often its two members occur together.
4. [surfaces.js](surfaces.js) reconciles inconsistent interior and outdoor choices, blends the upper edge with the existing horizon estimate and feeds the result to the silhouette-based ground adjustment. It projects textures using depth-dependent coordinates and casts soft shadows onto nearby walls. Brick courses, seams, grain, checks, stripes and other marks are procedural. The optional explicit-material vocabulary is hand-written.

These labels describe nearby visible material. A window behind an object can win the vote even if another object is supporting it. One plane per scene also cannot represent several independent supports.

## Can a caption predict nearby materials?

We used the lowest caption ID per COCO validation image and kept 4,584 images with at least one usable mask label. This test uses the text only and scores the predicted labels before drawing. It is separate from the image benchmark. Validation images can appear in both tests. Training and validation image IDs are disjoint.

| Target | Images | Most frequent | Previous | Independent | Pair correction | After reconciliation |
|:--|--:|--:|--:|--:|--:|--:|
| Surface | 3,769 | 18.0% | 59.1% | 63.6% | 63.2% | 63.2% |
| Backdrop | 3,995 | 29.2% | 49.1% | 52.7% | 51.8% | 51.4% |
| Surface, coarse | 3,769 | 18.0% | 64.1% | 67.1% | 66.8% | 66.8% |
| Backdrop, coarse | 3,995 | 35.7% | 53.5% | 57.6% | 56.7% | 56.2% |

The labels available to the previous method are coarser. Its indoor backdrop counts as wall and its outdoor backdrop uses the predicted skyline. The coarse comparison merges wood and rug into floor and all wall finishes into wall. The final model gains 2.7 percentage points on coarse surface prediction (95% bootstrap interval +1.4 to +3.9) and 2.7 on coarse backdrop prediction (+1.3 to +4.2). Independent choices give the highest point estimates. The pair correction and conflict rules lose some accuracy. We kept the original method for the render comparison. [Predictions](predictions.json) · [Validation report](validation_report.json).


The aggregate hides failures. Exact table predictions rise from 357 to 482 out of 571, and cloth rises from 6 to 70 out of 124. Grass drops from 571 to 519 out of 678. The final learned policy gets **zero of 40 brick backdrops**. Only three were selected independently and those choices disappear after the consistency rules. The brick example at the top relies on an explicit vocabulary rule.

## Six-way rendering test

[96 prompts](prompts.json) × two seeds × six methods at 1024 × 1024. Each method receives the same caption and seed. All five heuristic variants use the same object and relationship records and check a 256 × 256 fingerprint of the foreground before relighting. The [sampler](prompts.py) excludes normalized training captions and the listed earlier prompt sets. The 56 validation captions use distinct image IDs outside the listed earlier studies and layout audit. Reference training overlap is unknown.

| Method | Surface choices | Texture rules |
|:--|:--|:--|
| Previous | Existing global horizontal bands | Previous |
| Textures | Existing global horizontal bands | New |
| Prediction | Local model | Previous, limited to familiar material families |
| Fitted | Local model | New |
| Explicit | Local model plus direct word overrides | New plus requested patterns |
| SANA-Sprint | One-step 1.6B reference, BF16 | Reference pipeline |

![First seed for two apple settings, a bicycle, a random caption and an open prompt](scenes.jpg)

The apple reaches the requested countertop but appears to hover above it. The bicycle gets brickwork only with explicit word handling. In the bottom row the generator supplies the cup and counter but omits the teapot and the pouring action.

The image shows indices 0, 1, 2, 32 and 88, fixed before rendering. The study viewer contains all 1,152 thumbnails. The 16 authored surface pairs intentionally emphasize vocabulary the explicit parser knows. The other groups are 40 random validation captions, 16 validation captions selected for surface words and eight authored open prompts. Use the random group to check for broader gains.

Top 1 counts the images where OpenCLIP ViT-B/32 ranks the original caption first among all 96. Two-way compares the two captions within each authored pair, awarding half credit to ties. Both correct requires strict preference for the right caption on both renders for a subject and seed. Aesthetic is the LAION score proxy. Diversity is cosine distance between the two seed embeddings.

| Method | Top 1 /192 | Pairs /64 | Random /80 | Surface /32 | Open /16 | Two-way /64 | Both correct /32 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Previous | 78 | 31 | 28 | 17 | 2 | 49 | 17 |
| Textures | 73 | 28 | 28 | 15 | 2 | 48 | 16 |
| Prediction | 83 | 31 | 32 | 18 | 2 | 48 | 16 |
| Fitted | 90 | 37 | 34 | 17 | 2 | 50 | 20 |
| Explicit | 102 | 46 | 36 | 18 | 2 | 61 | 29 |
| SANA-Sprint | 187 | 63 | 76 | 32 | 16 | 64 | 32 |

| Method | Aesthetic | Diversity | Detected /210 | Joint hits /60 | Both joint hits /30 |
|:--|--:|--:|--:|--:|--:|
| Previous | 5.961 | 0.076 | 149 | 32 | 9 |
| Textures | 5.880 | 0.073 | 154 | 32 | 9 |
| Prediction | 5.933 | 0.074 | 152 | 31 | 7 |
| Fitted | 5.585 | 0.075 | 156 | 33 | 12 |
| Explicit | 5.518 | 0.076 | 156 | 41 | 18 |
| SANA-Sprint | 6.602 | 0.080 | 193 | 59 | 29 |

Fitted versus Previous gains 6.3 percentage points (95% interval 0.0 to 13.0). Explicit gains 12.5 percentage points (95% interval 5.7 to 19.8). With the authored pairs removed, the Explicit change is 7.0 percentage points (95% interval 0.0 to 14.8). On the random validation subset the change is 10.0 percentage points (95% interval 0.0 to 21.3). Only eight open prompts were tested. These estimates should not be used to claim broad parity.

[Supported subjects](targets.json) were listed from the captions before inspecting generated images. Repeated instances collapse to one class per image. The list omits unsupported categories, includes a depicted bird in the origami caption and interprets “skies” in the snow caption as skis. Mask R-CNN ResNet-50 FPN v2 at confidence ≥0.50 provides the detection proxy. A correct detection can be in the wrong location, and a detector may miss a recognizable stylized subject.

A [joint hit](joint.json) requires strict two-way caption preference and detection of all listed subjects. The shoe pair has no supported class, leaving 60 images. Explicit raises joint hits from 32 to 41, a gain of 15.0 percentage points (95% interval +3.3 to +26.7). Fitted alone scores 33. This is a proxy for simultaneously preserving a subject and distinguishing a setting. It cannot verify actual surface contact. In the primary test the object program stays identical across settings in just 2 of 32 contrasts, which motivated the separate editing test below.

[Analysis](analyze.py) resamples prompts 10,000 times, keeping both seeds together and each matched pair together. The combined estimate preserves the fraction of paired prompts. Intervals are descriptive, without correction for multiple comparisons. No human votes were collected. See [report.json](report.json), [subjects.json](subjects.json) and [joint.json](joint.json).

## Where did the aesthetic score fall?

The [post hoc breakdown](effects.json) compares each draw with the previous renderer. The mean change for Explicit is −0.443, of which −0.027 comes from changing the selected surfaces, −0.348 from adding the texture and wall painting stage to those surfaces and −0.067 from explicit words. This decomposition depends on the order of the interventions.

The explicit parser recognized at least one material or pattern term in 126 images and changed the model's chosen surface, backdrop or pattern in 54. A term can confirm an existing choice without changing it.

The 66 images tagged as plain wall account for 66.7 of the total 85.1 lost score units. The renderer was painting a flat wall over details such as windows and framed pictures. That can remove useful context even when “wall” is a reasonable label. For the 104 examples where both the previous and Explicit methods choose an outdoor scene, the mean drop is 0.148. The 18 outdoor-to-indoor changes lose 1.475 on average.

**Exploratory check.** We then tried keeping the original room detail when the model inferred a generic wall. Explicit requests for a wall keep their original appearance. The option is called **Keep room detail**. It changed 60 images. We reused the other Explicit PNGs. The same scorer matched 96 of 192 captions (43, 35, 16, 2 across the four groups in table order) with an aesthetic mean of 5.761. The change from Explicit was 0.243 (95% interval 0.155 to 0.337). The intervention was chosen after looking at the results and needs a fresh test. [Room results](room_report.json).

## Holding the subject fixed

In the main benchmark both nouns and layout can respond to a new setting phrase. We added a second, optional text field after launching the main batch. The [locked test](locked.py) gives the foreground planner only the common subject text. The material selector sees the full original caption. The remaining plan and the foreground raster fingerprint must agree across both captions and both methods for each subject and seed. This is an editing test and uses additional structure supplied by the experimenter.

| Setting selector | Distinct edits /32 | Two-way /64 | Both correct /32 | Top 1 /64 |
|:--|--:|--:|--:|--:|
| Fitted | 28 | 52 | 20 | 29 |
| Explicit | 32 | 60 | 28 | 37 |

These are the same 16 authored contrasts, with no search over outputs. The two-way difference is +12.5 points (95% interval +1.6 to +25.0) in favor of explicit word handling. [Locked report](locked_report.json) · [Per-image scores](locked_scores.json).

![First four subjects under manual surface edits](edits.jpg)

[check.py](check.py) independently sets the selectors for all 32 subject-seed combinations. The first column uses wood and a plain wall. The second changes only the floor to a rug. The last two change only the backdrop from the first column. Each row uses the same underlying subject program. All 32 rows give four distinct images. These choices are deliberate interventions and can put a subject in an unlikely setting. [Checks and source credits](checks.json).

## Runtime and resources

Sequential, batch-one replays on the same RunPod host with an AMD EPYC 7542 and one GeForce RTX 4090 24 GiB. Each timed draw ends with PNG bytes in process memory. Chromium also returns the JSON program. Initial model loading, disk writes and evaluators are excluded. Each replay verified all 192 PNG hashes.

| Method | Mean ms | Median ms | p95 ms | Host GiB | CUDA GiB | Cost per 1,000 |
|:--|--:|--:|--:|--:|--:|--:|
| Explicit, Chromium CPU | 345.3 | 337.6 | 456.7 | 1.03 | No CUDA | $0.0854 |
| SANA-Sprint, CUDA | 332.5 | 327.9 | 349.0 | 6.10 | 10.17 | $0.0822 |

The rental rate was $0.89/hour. Costs extrapolate continuously busy time on that host, without setup, fitting, benchmarking or storage. The CPU method does not require a GPU rental. Host memory is the largest sampled total RSS of one worker and its browser subprocesses during bulk generation (shared pages may be counted twice) and the process high-water mark for the reference. CUDA is peak PyTorch allocation, excluding non-PyTorch overhead.

These figures compare the implementations on one rented host. PNG compression, process overhead and data transfer differ. The measured latencies describe warm, batch-one service and do not establish peak throughput. Host monitoring and file transfers continued during the replays.

## Reuse and limits

The [source screen](similarity.py) uses 1,288 checksum-verified training photos from the object and material libraries. For Explicit, median / 95th percentile / maximum nearest-photo cosine similarity is 0.719 / 0.785 / 0.836. For SANA-Sprint it is 0.784 / 0.886 / 0.913. In 7 of 192 Explicit cases the nearest photo was named in the object program. Explicit and SANA-Sprint produced 192 and 192 unique PNG hashes respectively.

The generator reuses adapted foreground parts. This comparison covers a limited gallery, can miss cropped or altered material and is sensitive to stylistic similarity. It cannot establish novelty, assess reference training overlap or substitute for a human preference test. Two seeds per prompt give a limited view of diversity.

All 192 Previous renders matched the unmodified world studio. A clean directory reproduced the current HTML files, the numeric reports and the first Explicit PNG. The offline browser check matched 60 full-resolution hashes and tested the controls and mobile layout.

The 80-class foreground vocabulary leaves many open prompts without the requested subject. The main limitation remains visible composition. The model can choose a plausible background while putting the wrong shape or size of object in front of it.

Photo adaptations in the heuristic examples are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep the exported program JSON with images for source attribution. It lists the original photographs and authors with COCO codes 4 ([CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)) and 5 ([CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)). Sources are cropped, transformed, recolored and composited. See also the viewer’s source links and [edit example credits](checks.json).
