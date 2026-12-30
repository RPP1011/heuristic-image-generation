# Can a change of action change the same character?

Yes, in a limited setting. For five pairs of prompts about a single person, with no object to move, the previous system produced byte-identical PNGs for both actions at both seeds. With a learned pose distribution, **all ten pairs changed** and an external image-text model assigned all ten pairs correctly. These are designed contrasts. On 16 naturally written COCO captions with two seeds each, our final system matched the correct text first just **6/32** times against **28/32** for SANA-Sprint.

![A bicycle, horse, suitcase and two single-person scenes, including failed renders](pose_examples.jpg)

## Try the model

Run `python build.py` here and open `pose_studio.html` offline. The standard library is enough. Change the pose override while keeping the seed fixed, show joint positions, edit relationships or inspect the JSON program. The comparison tab shows all 672 results at 256 px. Generate at 1024 px locally and export the program with the PNG.

[Reproduction steps](reproduce.md) · [Inputs and seeds](prompts.json) · [Pose fit](pose_results.json) · [Matched-capacity test](contrast.json) · [Image metrics](report.json) · [Programs and measurements](results.tgz)

## What was learned

[Fit](fit.py) uses the largest annotated person in each COCO training image. Require a box at least 80 px high, a labeled nose and all 12 body joints, at least ten visible points, and a usable torso. Match caption phrases to 13 actions with a fixed vocabulary, then take a plurality vote over captions that match. Captions can refer to another person. Training uses **13,575 images** with no person pixels, neural labels or neural features. The evaluation split has 524 different COCO validation image IDs.

Center joints on the pelvis, normalize by shoulder-to-hip distance, and mirror toward a common facing direction. Cluster the resulting 26 coordinates by action. Drop very small clusters. Blend the closest observation to each center with 35% of its mean. The 95 retained pose templates have learned frequencies. [Contrast](contrast.py) also measures how much more common the action is among the nearest 125 training skeletons than across all examples. The ratio is smoothed and clipped. [Pose control](control.js) samples a template and projects it into the scene. [Figure drawing](figure.js) is a hand-written vector renderer. Skin tone, clothing palette and template selection use separate deterministic draws.

A pose distribution is scored by mean distance to the observed joints minus half the expected distance between two independent draws. The distance averages Euclidean joint errors in torso lengths. Lower is better. This diagnostic uses caption votes and the same canonicalization on validation annotations. The image generator sees one text string, never validation joints or labels.

| Distribution | Energy score |
|---|---:|
| One small pooled model, 7 templates | .3334 |
| Action hidden, all 95 templates mixed by frequency | .3150 |
| Condition on the action | .3077 |
| Further favor distinctive templates | .3168 |

The apparent 7.7% improvement shrinks to **2.3%** with equal template capacity. The paired difference against the 95-template control is −.00737 with a 95% image bootstrap interval of [−.01146, −.00336]. Favoring distinctive poses hurts this prediction score. The separate per-action breakdown in pose_results.json uses the smaller baseline.

## Image comparisons

All methods received the same text and numeric seeds, two draws at 1024 × 1024 per prompt. The first 40 texts form 20 designed pairs, sharing seeds within each pair. The last 16 were sampled from COCO validation captions with an explicit person term and a usable pose annotation. These 16 come from the same validation pool as the pose diagnostic. They were excluded from fitting. There is no exact text overlap with the prior context, surface or relation studies. This is a person-focused experiment. It cannot establish open-domain performance or absence of training overlap for the external models.

The earlier model uses the [relation planner](../relations) and photo fragments for people. The four new variants keep its prop choices, use its initial layout and draw a vector person. The blind control hides the action only from pose selection. The layout planner always sees the text. Distinctive poses use frequency times the local prevalence ratio. Contact adds hand-written pelvis placement and layer ordering for seats and mounts, or two-link arm adjustment and object placement for grips. It changes scale and position in addition to posture. The renderer still uses the original human template aspect ratio in initial layout. The five variants use no neural inference. The SANA-Sprint 1.6B reference uses one step.

| Method | Pair assignment /40 | Single image vs paired text /80 | First of 56 /112 | COCO subset /32 | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Earlier model | 27 | 42 | 23 | 6 | 4.42 | .173 |
| Action hidden | 24 | 44 | 30 | 6 | 5.35 | .119 |
| Action prior | 37 | 56 | 40 | 7 | 5.34 | .109 |
| Distinctive poses | 38 | 58 | 42 | 7 | 5.34 | .105 |
| Pose + contact | 39 | 63 | 42 | 6 | 5.31 | .097 |
| SANA-Sprint | 40 | 68 | 96 | 28 | 6.77 | .114 |

OpenCLIP ViT-B/32 scores images after rendering. Pair assignment asks whether the sum of both correct similarities beats the swapped sum. Ties within 1e−6 get half credit. The first two systems each tied 12 times. One very clear image can decide a pair even if the other fails. The second column of scores measures each image independently against the paired alternative. Top one requires beating all other captions. LAION's linear aesthetic score and cosine distance between seeds are proxies, with no human preference labels. We did not use these evaluators to choose seeds or rerank output.

Action conditioning improved pair assignment by 32.5 percentage points over the same-capacity blind control, with a 95% bootstrap interval of 15 to 50 points resampling whole prompt pairs. The contact heuristic added 2.5 points over distinctive poses, interval −5 to 10. The sample is too small to claim that addition helped. In particular, success on pair assignment does not imply realistic contact.

### Failure checks

- Keypoint R-CNN found a person with confidence at least .5 in 107/112 final images and 111/112 references. For each of 24 intended interactions, test whether a wrist or the midpoint of the hips falls within 6% of detected person height of the expected Mask R-CNN object mask. Require both detections at .5 and count misses as failures. The contact variant passed 9/24, up from 3/24 without contact. It passed 0/24 nearby-object controls. SANA passed 8/24 in **both** groups. This test confuses perspective and overlap with physical contact and is unreliable for ranking systems. The report includes 3% and 10% thresholds.
- The person can face away from the handlebars. A suitcase can be an open box. A sitting boy can float over the ground. The word “rider” can outweigh “walking” and “tennis” can overpower “standing”. There is no scene-specific background, detailed hand model, or learned clothing synthesis.
- All 112 final PNGs have different hashes, versus 100 for the earlier renderer. The 114 figures drew from only 44 distinct templates. Props used 82 unique source IDs across 168 fragment uses. Distinct pixel hashes do not establish originality. Novelty relative to the full training corpora remains unmeasured.

### Resources

One RunPod host with AMD EPYC 7443 and an RTX 2000 Ada 16 GB ran the methods sequentially. No GPU was requested by the canvas generator. Batch size one. Times include planning and in-browser drawing or synchronized pipeline inference. They exclude startup, PNG encoding, file transfer and evaluation. Browser timing can omit deferred raster work. Memory measurements are approximate and differ in accounting.

| Method | Median | p95 | Host memory | Peak GPU allocation |
|---|---:|---:|---:|---:|
| Earlier model | 105 ms | 136 ms | 913 MB | Unmeasured |
| Pose + contact | 56 ms | 68 ms | 721 MB | Unmeasured |
| SANA-Sprint | 858 ms | 869 ms | 6,379 MB | 10,920 MB |

Host memory is the largest sampled sum of resident browser and driver processes for our methods, versus process high-water RSS for the reference. At the quoted $0.24/hour the roughly ten-minute session including downloads, fitting, testing and judging amounts to about $0.04 in compute rental before other charges.

### Attribution

[COCO captions, keypoints and images](https://cocodataset.org/#download) and [Visual Genome](https://visualgenome.org/) supply annotations or the earlier renderer's inputs. The studio includes source links and credits for the original CC BY 2.0 and CC BY-SA 2.0 photo fragments. Adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Reference outputs are from the separately pinned [SANA-Sprint checkpoint](../reference.sh).
