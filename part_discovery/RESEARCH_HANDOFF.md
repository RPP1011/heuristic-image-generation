# Heuristic Learning research handoff

**30 December 2026** · Non-neural image representation, generation and control

**Decision. Keep the whole-image representation from experiment 08 as the benchmark. Make missing structure the next research target.** A larger code can preserve a previously unseen scene. The model still struggles to decide what should occupy that code without seeing the scene. Wheel experiments are useful regression tests for local editing, but their success depended heavily on how we selected and aligned examples.

## What the latest experiment settled

We selected 2,304 whole photographs from COCO unlabeled 2017 by a seeded shuffle. There was no category filter, alignment or object-centered cropping. No IDs or JPEG hashes overlapped the previous 2,401 photographs. Frames were resized to 128 × 128 RGB, which changes aspect ratios. We fit one representation on 2,048 images and reserved 256 for evaluation.

The encoder repeatedly groups neighboring regions, learns a shared principal component basis at each scale, passes 16 coordinates upward and keeps the remaining detail at its original location. Before discarding anything it has 49,152 coordinates, equal to the number of input color values. The hierarchy describes spatial scale. It does not identify parts or objects.

| Question | Evidence | Interpretation |
|---|---|---|
| How much fits in six inputs? | A general six-component PCA reconstructed held-out images at 14.53 dB PSNR and 0.309 SSIM. | The car-shaped mean in the earlier model carried most of its recognizable structure. |
| Does more capacity help? | At 1,024 fixed values the shared hierarchy reached 22.28 dB. At a similar byte budget, 682 values with positions reached 24.08 dB. | Choosing where to spend the available values matters. |
| How competitive is that code? | At roughly 4 KiB, color-decorrelated sparse DCT reached 23.63 dB and JPEG reached 30.58 dB. | The learned code beats a credible transform baseline by 0.45 dB. JPEG is still the better compressor. |
| Can it predict information it never received? | With only 256 coarse coordinates visible, conditional prediction scored 19.44 dB versus 19.35 dB for mean fill. It won on 240/256 frames. | The paired gain is consistent but small, averaging 0.094 dB with a 95% bootstrap interval of 0.083–0.105. |
| Can it generate a scene from scratch? | The conditional sampler and independent Gaussian sampler both produced noisy texture. The model explained 6.15% of residual variance at 4 × 4 and about 0.024% at whole-frame scale. | Local texture statistics transfer more readily than large-scale organization. No reliable object generation was established. |

PSNR measures pixel agreement on a logarithmic scale. SSIM measures structural similarity to a reference. Higher is better for both. Neither measures the realism of a fresh draw. Sparse storage charges four bytes per number and two per position. Shared weights and container headers are excluded. The 256 coarse coordinates in the prediction test differ from selecting the 256 largest coefficients of an observed image.

[See the first six test photos, reconstructions and unselected samples](https://github.com/RPP1011/Heuristic-Learning/blob/experiment/latent-capacity/part_discovery/latent_capacity.png)

## What we tried and what survived

### 1. Linear attention and spatial features

**Linear attention.** On the 128 × 128 COCO denoising comparison, the local predictor scored 29.302 dB, attention 29.331 and uniform pooling 29.338. Across 2,048 generated draws, a weak topic classifier favored the initial Gaussian samples over the attention refinement, 65.5% versus 54.6%. It recognized only 43.8% of the real single-topic examples. Keep uniform pooling as a control. This run gives little reason to favor attention. Prompt keywords selected examples for 16 fixed priors, so this was not a learned shared text and image space.

**Spatial relationships.** With a frozen ImageNet patch vocabulary, the directional linear readout placed its peak on a wheel in 10/186 car photos versus 3/186 with direction pooled. On another 300 car photos it won 13 to 6. The directional method reached only 15/257 on bicycles, below a shuffled-point comparison. Later image-balanced ranking improved the first car result to 14/186 but fell to 3/100 on fresh cars, versus 6/100 for the earlier readout. The original sets have become regression data. All contained targets, so these tests say little about false alarms.

### 2. Reconstruction and missing pixels

**Feature inversion.** On 80 validation photographs, discrete patch IDs produced 14.95 dB, nine color statistics 23.34 dB and all 71 continuous measurements 24.57 dB. At 53 × 53 sites, the 71-value representation contained 199,439 numbers for 84,672 RGB input values. Much of the apparent success came from retaining local appearance.

**Decoder redesign.** Preserving the signs of frequency coefficients lifted the revised 71-value decoder to 27.99 dB. Expanding to 124 values with unsigned frequencies scored 24.56 dB. The revised decoder reached only 15.82 dB inside a hidden 36 × 36 square. Boundary interpolation reached 17.73 dB with more direct access to nearby pixels. Keep signed features, and match the information available to baselines.

### 3. Sampling and recurring parts

**Whole feature grids.** A raster predictor, a global frequency mixture and a coarse-to-fine model generated color and texture. The stabilized raster model had the best validation negative log density, −3.629 versus −3.312 and −3.117 in the same standardized units. An unstable version scored even better while clipping 81.88% of RGB outputs. Overlapping neighborhoods made nearby records easy to predict. Density alone rewarded behavior that failed visibly.

**Feature discovery.** Four dictionaries learned from 285,815 proposals across 1,600 vehicle-enriched images. Two blind AI reviewers called the samples from gradient cluster 104 wheels. We used 358 labeled photos to name clusters after fitting. The top 25 real proposals from 104 hit wheel masks in 8 car photos and 3 bicycle photos. A graph-based group scored 7 and 12, yet its samples resembled a light. Separating appearance judgments from localization prevented us from equating either score with a transferable concept.

**Larger compositions.** Two independent searches recovered similar horizontal pairs about 4.8 and 5.6 window widths apart. The discrete model returned only 16 of 186 car photos, with eight correct pairs on the same vehicle, and zero correct pairs among 13 bicycle returns. Across 4,096 within-photo and scale shuffles, the maximum correct car count was five. Yet shuffled proposals produced more candidate pairs overall. The feature was informative, while frequency alone did not establish a special relationship. No reliable third feature emerged.

### 4. Programmable control

The vehicle generator aligned selected pairs and fit six appearance and deformation factors on 16 similar views. All-zero inputs already showed a car. On 64 new draws, the programmed spacing and size changes each passed 64/64 geometry checks. A warp of the finished image achieved the same result. Combined edits passed 59/64. The left appearance edit preserved the right half exactly, but a classifier of the two real appearance groups got just 30/58 correct, below the 33/58 majority guess.

A separate context repair test on 24 real car photos reduced root-mean-square error from 34.32 to 31.54, winning on 19. Mean absolute error worsened from 21.31 to 22.08. These are useful engineering controls. They do not demonstrate that the model learned to construct a car from separate parts.

## What I would try next

These are proposed experiments. No shared text and image latent space has been trained.

| Priority | Experiment | What would justify keeping it |
|---|---|---|
| 1 | **Learn reusable spatial groups across categories.** On a new broad split, learn groups of recurring signed feature patterns and relative offsets. Hide an entire region before feature extraction, excluding every overlapping feature. Predict its content from the remaining groups. | Beat boundary interpolation, a matched linear predictor and shuffled relationships with the same visible evidence. Report paired uncertainty and failures across scene types. |
| 2 | **Separate layout from texture.** Give the generator the real coarse layout in one condition, a sampled layout in another and shuffled spatial relationships in a third. Keep the detail generator and random seeds fixed. | If real layout rescues recognizable objects, prioritize the layout prior. If all three fail, revisit how parts are represented and decoded. |
| 3 | **Use language as a test of abstraction.** Fit regularized canonical correlation analysis between sparse caption features and pooled visual groups. Retain private visual coordinates for details absent from captions. | Improve held-out image-to-text and text-to-image retrieval over a simpler baseline. Test captions with the same nouns but swapped attributes or relationships. Include shuffled captions. |
| 4 | **Test independent control after discovery.** Learn how context changes when a recurring feature moves or changes appearance. Evaluate on new object families. | A blind comparison should prefer the learned edit over a direct warp while measuring target accuracy and change outside the edited area. |

**First milestone.** Freeze the current encoder, match the observed input budget, and test missing-region prediction on untouched photos. Report reconstruction, completion and unconditional sampling in separate panels. Keep the first draws, nearest training examples, and controls visible. A gain in only one task should only support a claim about that task.

## Evidence and replay

[Repository guide and runnable commands](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/latent-capacity/part_discovery) · [Earlier localization handoff](https://github.com/RPP1011/Heuristic-Learning/blob/47797a164a9486b4d61cc99cd60c89356f0d43ec/imagenet/WHEEL_RELATIONS_HANDOFF.md)

The history folder contains earlier source snapshots and selected reports. Rounds 5–8 include fitted models and offline replay tools. The individual bicycle overlap cache from round 5 is omitted. Its stored aggregate counts and ranking remain available. Numeric results from different resolutions, datasets or supervision levels should be compared within their own experiments.
