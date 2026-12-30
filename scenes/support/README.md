# Learning where objects touch

**A better silhouette helped more than a better placement rule.** On 48 new captions mentioning a table, a detector found the table in 63 of 96 procedural renders and zero of 96 renders with the original table. Every planned bounding box was identical between those systems. This fixed one recognition failure. Matching the complete caption remained difficult. One-step SANA-Sprint retrieved 82 of 96 captions versus 19 with procedural tables.

![First four new table captions, first seed, including failures](confirm.jpg)

Read across each row from the contact model through two procedural variants to SANA-Sprint. In the first example the new table is legible, though the refrigerator is distorted. The second example puts the person's feet on the table and misses the shirt color. The third renders a single person for a group. The fourth loses the plate. All four procedural tables have the same basic design.

## Try it offline

Run `python build.py` from this directory and open **support_study.html**. Select **Comparisons** to browse all 960 main images as previews, inspect the programs and open a prompt in the generator. The smaller **support_studio.html** runs without the comparison data. Neither page needs a server, model download or network access to render. Export a 1024 × 1024 PNG and the program JSON with source credits.

For a controlled example use “A laptop on a dining table in soft afternoon light.” with seed `2127238798`. Switch between **Contour and shadow**, **Solid table · fixed boxes** and **Solid table · fit to top**. Try changing the seed and shifting the support point. The first method uses a learned contact map. The two solid modes are optional follow-up tests. The comparison browser retains the five original methods.

[Reproduction commands](reproduce.md) · [Generation code](support.js) · [Training](learn.py) · [Main prompts](prompts.json) · [Main results](report.json) · [Fresh table check](confirm.json)

## What the model learns

The training pass mines 6,467 object and surface pairs in 5,946 COCO train2017 images. It uses caption terms near “on” or “atop” and the largest qualifying panoptic segment per class. At least 6% of the object's occupied columns must have surface pixels just below their bottom edge. The search extends 2.5% of the surface span or four pixels, whichever is larger. These are noisy examples of visible adjacency. Physical support and occluded parts are unobserved.

For each surface the [checkpoint](supports.json) stores a smoothed 12 × 12 histogram of contact sites and medians for log span ratio, horizontal center, bottom position and contact fraction. Estimates for specific pairs receive weight n / (n + 12), with the balance coming from the surface. Dining tables account for 4,464 pairs, pillows just 30. On [282 validation pairs](validation.json), mean absolute error in log span ratio fell from .472 with global medians to .416. Bottom position error fell from .202 to .192 in units of surface height.

The generator inherits the [camera](../camera), object programs, poses and setting renderer. It applies this new operation to eligible scenes with exactly two nonhuman objects. The four main variants are cumulative.

| Mode | How it draws the scene |
|---|---|
| camera | Keep the previous layout and renderer. |
| boxes | Fit the learned relative positions and sizes, put the subject in front and reframe the pair. |
| snap | Search up to 169 neighboring placements using the silhouettes, site frequencies and the fraction of the support hidden. |
| contact | Add a soft local shadow clipped to the support. |

The new modes also recognize a blanket, pillow or rug after a support phrase. The parser borrows a bed slot and replaces it with one of four source-derived textures per material. The training code fills a convex outline with nearby interior colors. This can leave recognizable source texture. The system cannot simulate folding or weight.

## Does a more precise contact point help?

![First two controlled pairs and first fabric prompt at the first seed](scenes.jpg)

The main test uses 96 new prompts, two fixed seeds and five methods at 1024 × 1024. There are 16 matched “on” and “beside” pairs, 32 sampled COCO validation captions and 32 written prompts across eight families. The two wordings of a pair share seeds. The [selection script](prompts.py) excludes normalized matches to training captions and listed prior prompt sets. Natural captions also exclude prior image IDs. The reference uses [one-step SANA-Sprint 1.6B](../reference.sh) with the same prompts and seeds. The renderer never loads a neural model. Evaluation and reference inference run separately.

| Method | Lower boundary near surface | Support area hidden | Both objects detected | Support proxy passed |
|---|---:|---:|---:|---:|
| Camera | 65.2% | 6.0% | 12/32 | 10/32 |
| Boxes | 79.1% | 26.7% | 10/32 | 8/32 |
| Snap | 92.8% | 26.5% | 11/32 | 9/32 |
| Contact | 92.8% | 26.5% | 12/32 | 9/32 |
| SANA-Sprint | unavailable | unavailable | 27/32 | 19/32 |

The first two columns come from [replaying the internal layers](layers.py) of the 32 “on” draws, with PNG hashes checked. A column counts as touching if visible support is within 16 pixels below the last visible subject pixel. The search can improve this by covering more of the surface. The result says little about the physical plausibility of the pose.

The last two columns use [Mask R-CNN ResNet-50 FPN v2](detect.py) on final images. Both named classes must score at least .50. At a .50 mask threshold the subject center must be higher, overlap must be below half its area, and at least 10% of bottom columns must approach the support within −2 to +16 pixels. The report includes +4 and +32 alternatives. The estimated change in pass rate from camera to contact is −3.1 percentage points, with a paired 95% bootstrap interval from −12.5 to +6.3. The same proxy also flags 17 of 32 reference “beside” images and one of 32 contact “beside” images. Two-dimensional projections, multiple instances and detector bias limit this measure.

## Prompt coverage

OpenCLIP ViT-B/32 ranks all 96 captions for each image. The aesthetic score is a LAION linear predictor on those features. These are automatic proxies. No human preference scores have been collected.

| Main run | Relation prompts /64 | Natural /64 | Broader /64 | Total top-1 /192 |
|---|---:|---:|---:|---:|
| Camera | 15 | 23 | 15 | 53 |
| Boxes | 16 | 23 | 17 | 56 |
| Snap | 14 | 23 | 17 | 54 |
| Contact | 14 | 23 | 17 | 54 |
| SANA-Sprint | 28 | 64 | 64 | 156 |

All 64 natural outputs stayed byte-identical to camera. The operation activated for all 32 controlled “on” images and eight fabric images. On broader prompts 26 of 64 outputs had no planned foreground. The two additional correct broader matches came from fabric prompts. Text and landscapes each scored zero of eight. The [analysis](analyze.py) resamples pairs, natural captions or four-prompt families as units, keeping both seeds together.

After seeing zero activations on the sampled natural captions, we added a [separate stress set](observed/prompts.json) of 32 captions with evidence for support in COCO validation masks. This deliberately selected set overlaps the validation population used to check the medians. Its 64 draws stay separate from the main comparison. The [plan audit](coverage.json) found both nouns in 62 draws. The operation ran in 36. All 28 skipped draws had more than two foreground objects. Both classes were detected in 5 contact images, 6 camera images and 42 reference images. Only 4, 4 and 17 respectively passed the spatial test.

## Isolating the table drawing

![Same layout before and after substituting a table, then fitting the object to the top](tables.jpg)

A follow-up test replaces the table with a hand-written program for a trapezoidal top, apron, legs and seeded wood grain. Its design is fixed, with variable depth, inset and tone. This is a diagnostic for whether shape quality matters. The system has yet to discover this construction on its own. The solid mode keeps every box, including human placement computed against the original outline. The seat mode can also move and shrink an eligible subject to put its lower contour on the top.

On the 44 stress-set draws labeled with a table, [exploratory results](tables.json) improved from 0 detections to 8 with fixed boxes and 9 with fitting. The reference scored 26. Across the main and stress sets both variants reproduced all 190 images without a planned table byte for byte. On the main 192 draws the two variants each retrieved 56 captions. These runs reused the prompts that motivated the change.

### Fresh table test

For an independent check we [sampled 48 more captions](confirm.py) from distinct validation images with a table instance and an explicit “table” or “tables” mention. The sampler excludes earlier evaluation image IDs and normalized training and test captions. No support relation or renderer success is required. The test uses two seeds and all 48 captions as retrieval candidates. The primary comparison is solid versus contact at .50 detection confidence. The [audit](confirm_report.py) confirms identical object names and boxes in every paired draw.

| Method | Table at .30 | At .50 | At .70 | Top-1 /96 | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Contact | 5 | 0 | 0 | 14 | 4.95 | .107 |
| Solid | 83 | 63 | 39 | 19 | 5.69 | .084 |
| Seat | 83 | 61 | 37 | 19 | 5.67 | .082 |
| SANA-Sprint | 93 | 87 | 77 | 82 | 7.06 | .085 |

The paired change in detection was +65.6 percentage points (95% interval +54.2 to +77.1). Retrieval improved by 5.2 points (−2.1 to +13.5). Both use 10,000 resamples of captions. All methods produced 96 distinct files. The large category gain came with less variation across seeds. This narrow test contains explicit table mentions, while the exploratory set includes desks and complex support relations. The difference in detection rates may depend on framing and context. A classifier trained on COCO can respond strongly to a stereotyped outline even when other requested details are absent.

[Confirmation prompts](confirm/prompts.json) · [Full results](confirm.json) · [Raw measurements](confirm/archive)

## Diversity, source reuse and cost

On the main test, contact and reference each produced 192 unique PNGs. Average OpenCLIP cosine distance between seeds was .089 and .079 respectively. The mean aesthetic predictions were 5.71 and 6.57. A large seed distance can reflect an unstable subject. The [similarity check](similarity.py) compared every main output with 1,288 hash-verified source photos. Median nearest cosine was .717 for contact and .768 for the reference, with maxima .801 and .902. For 14 contact images the nearest source occurred in their own scene plan. Whole-image similarity can miss copied parts, and the gallery does not represent SANA-Sprint's training set. Novelty remains unverified.

COCO photo adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep the exported source records with the images. Original photos use [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) or [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). One of the 12 added fabric records has a source link without a retrieved author name. Reference images and COCO annotations retain their own terms.

The timed replays ran sequentially on the same RunPod host with an AMD Ryzen 7 7700 and RTX A4500. The timed replays verified all 384 main PNG hashes. Batch size was one, from loaded model to PNG bytes in Python. Times include browser transfer and exclude disk writes, model setup and evaluation. The browser returns a program too. Devices and PNG encoders differ.

| Method | Median | p95 | Host RSS | CUDA allocation |
|---|---:|---:|---:|---:|
| Contact in headless Chromium | 68 ms | 94 ms | 1.61 GB | None |
| SANA-Sprint | 522 ms | 532 ms | 6.56 GB | 10.92 GB |

Browser memory sums process RSS and can double-count shared pages. Reference memory uses process high-water RSS and peak allocated GPU memory. At $0.19 per host-hour the mean replay times imply roughly $0.004 and $0.028 per thousand serial images at steady utilization. These estimates exclude startup, storage, training and scoring. The procedural variants were evaluated separately and are outside these timings.

## Open question

Can the renderer infer a complete object from many partially occluded views? A useful next test would infer recurring surfaces, legs and their connections from training masks across several furniture classes. Compare the inferred programs with the same frozen layouts, measure held-out object recognition and whole-caption retrieval together, and check for loss of shape diversity. The gap on full captions and the repeated human placement errors remain substantial.
