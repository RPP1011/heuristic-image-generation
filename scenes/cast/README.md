# Cast · choosing a subject for the scene

**The learned cues weakly predict caption words, but the new selector showed no clear benefit for whole images.** On the broad test, Cast retrieved the right caption for 63 of 192 images, Perch for 65 and one-step SANA-Sprint for 182. Perch remains the baseline for future work.

[Offline editor](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/cast/scenes/cast/cast.zip) · [Full-size example with program](example.zip) · [All 1,536 previews](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/cast/scenes/cast/gallery.zip) · [Reproduction guide](reproduce.md)

Extract the editor and open `cast.html`. Enter “A dog is sitting down in a backseat.” with seed `874`. Open **Compare six candidates** to see all brightness rank maps, scores and caption cues. Select a candidate to use that numbered slot across the fitted subjects. The original and edited choices appear in the exported program.

![The same four prompts and seed with each of six possible source overrides](choices.jpg)

The second row changes both the cat and the suitcase. The placement is fixed, so changing the silhouette can reopen the gap between them. The giraffe example reveals a separate mistake. The language parser interpreted “brush” as an object and drew a paintbrush in the field. Selecting a better giraffe cannot fix that.

## What the selector learns

[Perch](../perch) computes the original layout, lighting and contact geometry. Cast then chooses one of six existing structural sources for each eligible subject. Changing the choice also changes its associated quantile palette. The available sources and category vocabulary are inherited from [Clarity](../clarity) and [Fusion](../fusion). This experiment adds no training photographs.

1. **Shape index.** [Training](fit.py) samples 39,652 COCO train2017 instances across 56 categories. It excludes all 336 source instances and their images from the neighbor pool, along with crowd labels, small masks and masks near the image edge. Each feature vector contains a 16 × 16 occupancy grid and log aspect ratio. Distance allows reflection. The shape score uses ten nearby examples, with fixed penalties for clipping, disconnected regions, long flat ends and low resolution. Only three source masks touch the image border.
2. **Caption evidence.** Eighteen hand-defined cue groups include seated, standing, lying down, in flight, front and side view. For each candidate and cue, the fit compares the frequency in captions of 32 nearby masks with the category frequency, smoothing with ten prior observations. It adds a capped bonus from the candidate's own training captions. The captions refer to entire scenes, which can associate a person’s pose with the wrong object. The resulting cues are weak hints.
3. **Choice.** [The renderer](cast.js) adds 1.4 times the combined cue evidence, normalized by the square root of the number of matching cues, to the shape score. Cast samples with seeded Gumbel noise at temperature 0.75 and penalizes repeating a photograph in one scene. **Shape only** uses the same noise and repeat penalty with the caption contribution disabled. **Highest score** takes the deterministic maximum without the repeat penalty. **Perch** keeps the original seed-based selection.
4. **Placement.** The horizontal center, baseline and longest bounding-box dimension are held fixed. The [trial](trial.py) checks those invariants and exact equality of the underlying programs across modes. Contact points and probes come from the original layer. Appearance changes can affect contact and clipping. `plan.cast.layers` records the original and selected slots, photo IDs, per-cue contributions, source metadata, original frame and effective new transform.

All selection, image synthesis and offline editing use ordinary numerical operations and browser rendering. SANA-Sprint and the neural evaluators run in separate processes. Their outputs never enter fitting or selection.

## Are the learned cues informative?

The [validation check](validation.json) asks whether a mask's neighbors predict a cue appearing anywhere in the image captions. It uses the largest eligible mask per category per image. It omits the candidate's direct caption bonus. Of 3,935 COCO validation masks, there were 172 category–cue tests with at least ten positive and ten negative images, spanning 51 categories. Mean within-category ROC AUC was **0.566** with a 95% category bootstrap interval of 0.547–0.586. Chance is 0.5.

| Cue | Eligible categories | Mean AUC |
|---|---:|---:|
| Lying down | 6 | .671 |
| Moving | 15 | .601 |
| Standing | 27 | .578 |
| Front | 20 | .554 |
| Seated | 43 | .547 |
| Side | 10 | .495 |

These are associations with caption words. The evidence is weak for viewpoint. The table is descriptive and does not establish a classifier for body pose.

### Is the cue signal visible in the chosen shape?

An [independent check](isolated.py) places every brightness rank map on a uniform gray field with the same maximum extent. OpenCLIP picks the most similar category from the 56 names. Under uniform sampling it identifies 69.94% correctly. Weighting by the shape score brings this to 70.33% (difference +0.39 percentage points, 95% interval −1.66 to +2.29). Taking the highest shape score yields 71.43%. At least one source is recognized in 54 of the 56 categories.

We also tested 49 pairs of opposing descriptions, such as “a photo of a cat standing” and “a photo of a cat sitting.” For each pair we changed the cue, computed the two candidate distributions and measured how much the expected image–text cosine margin moved toward the requested description. It moved in the expected direction on 31 pairs, averaging **+0.00309** (category bootstrap interval +0.00109 to +0.00516). This is a small effect in a controlled display. The following test asks if it survives compositing.

## End-to-end category test

[96 natural COCO validation prompts](focus.json) cover all 56 fitted categories. Each prompt names an annotated target chosen by a round-robin sampler independently of renderer success. Both seeds count, including the two prompts for which the target never got a photo layer. The [per-image records](focus_trace.json) include 342 fitted foreground instances. Only the prompt and seed are supplied to each generation method.

![Six prompts at their first seeds under the four selection policies and one-step SANA-Sprint](comparison.jpg)

The policies use a common plan and background. The two sampling methods use the same random variates. **Shape only versus Cast** therefore isolates the contribution of the caption cues. Perch versus Cast also changes the sampling scheme and the repeat penalty. Switching a source changes its palette as well as its geometry.

| Method | Target detected / 192 | Caption first / 192 | Mean cosine | Aesthetic proxy | Shared photo / 94 |
|---|---:|---:|---:|---:|---:|
| Perch | 128 | 61 | .2464 | 4.74 | 25 |
| Shape only | 130 | 53 | .2448 | 4.73 | 33 |
| Highest score | 127 | 61 | .2466 | 4.65 | 94 |
| Cast | 130 | 54 | .2454 | 4.69 | 38 |
| SANA-Sprint | 175 | 181 | .3222 | 6.75 | — |

[Paired results](analysis.json) use 10,000 bootstrap draws clustered by target category. Cast changed 171 images relative to Perch, gaining 20 detections and losing 18. The difference of +1.0 percentage point has a 95% interval of −4.9 to +6.7. The caption retrieval difference was −3.6 points (−9.2 to +1.6).

**Adding the caption cues to shape alone changed 43 images.** Three gained a detection and three lost one. Both methods recovered 57 of the 82 targets with a cue and a corresponding photo layer. They differed by one correct caption on the full set. The signal visible in the isolated comparison did not translate into a clear improvement for whole scenes.

The last column counts prompts in which the two seeds share at least one structural photo. The deterministic policy reused a photo for every eligible prompt and drew from just 86 unique photos across 342 instances. Cast used 190 and Perch used 203.

Look at the third row in the image above. Perch has a second cat inside the sink itself, an artifact of its source image. Cast removes that extra cat but leaves the intended one beside the sink. In the last row Cast selects a curled-up cat and the placement on the suitcase works better. These six examples illustrate behavior. The [offline gallery](gallery.zip) shows every result.

## Broad test at 1024 × 1024

The [broad sample](holdout.json) combines 48 PartiPrompts across categories and 48 natural COCO validation captions. All methods ran on both seeds for every prompt. Cast touched 137 of 160 eligible layers and changed 87 output images. Half the prompts had no fitted photo layer, so switching the policy left their outputs identical.

| Method | Caption first / 192 | Parti / 96 | COCO / 96 | Requested classes / 106 | All classes in multi-object images / 26 | Aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perch | 65 | 33 | 32 | 52 | 4 | 4.40 | .146 |
| Cast | 63 | 31 | 32 | 53 | 2 | 4.41 | .137 |
| SANA-Sprint | 182 | 93 | 89 | 105 | 25 | 6.43 | .098 |

[Paired estimates](final.json) keep both seeds together over 10,000 prompt bootstrap draws, stratified by dataset for caption and image metrics. The difference in caption retrieval was −1.0 points against Perch (95% interval −4.2 to +1.6) and −62.0 against SANA-Sprint (−70.3 to −53.1). Among the 96 images where Cast could intervene, the caption was retrieved first 29 times for Cast, 31 for Perch and 92 for SANA-Sprint.

**Diversity and reuse.** Mean seed distance is one minus CLIP cosine between the two images for each prompt. It fell by .0084 from Perch to Cast (95% interval −.0131 to −.0039). Both used 94 distinct foreground photos. The number of eligible prompts sharing a photo across seeds doubled from 11/48 to 22/48.

All three methods had 192 distinct PNG hashes each and zero cross-prompt pairs below .01 RMS difference on 32 × 32 RGB thumbnails scaled to [0, 1]. The median nearest cross-prompt difference was .198 for both heuristics and .210 for SANA-Sprint. This checks gross duplication within a run. It cannot establish novelty relative to training data.

## What accounts for the missing objects?

A [post-hoc audit](coverage.json) splits the 106 requested class and seed pairs in the broad COCO subset by the available representation. Each named class counts once per image, regardless of how many instances were requested.

| Requested class | Pairs | Perch detected | Cast detected | SANA-Sprint detected |
|---|---:|---:|---:|---:|
| Available photo layer | 50 | 35 | 37 | 49 |
| Person | 40 | 14 | 13 | 40 |
| Other class outside the photo vocabulary | 16 | 3 | 3 | 16 |

**People account for 27 of Cast's 53 misses.** Another 13 misses involve other classes outside the photo vocabulary. The detector can favor photographic subjects, and labels can be ambiguous. One prompt mentions a park bench on a “bed of mulch” and the planner supplies a literal bed. These counts identify where to look, without establishing the cause of any single miss.

How much could we gain just by choosing between the four existing heuristic outputs? On the category test, even a hypothetical reviewer who knows the scores and always chooses the highest matching image would get the caption right on **80/192**, against 181/192 for SANA-Sprint. A reviewer optimizing detection separately could get 157/192. Only 74/192 have a single output passing both checks. These are ceilings for the four recorded alternatives at fixed prompt and seed. They do not cover every possible combination of layers.

The next experiment should change what can be drawn. One option is to use [Grip’s articulated poses](../grip) as a control and test whether fitting the appearance of individual body parts to the same pose improves person recognition. Score action and object binding separately. Preserve the full broad test, including the prompts where there are no people.

## Resource use

The three broad-set runs used the same RunPod host with an Intel Xeon Gold 6133 and an RTX A4000, rented at $0.25/hour. The reference used the 1.6B SANA-Sprint model at 1024 × 1024, one step and BF16. Perch and Cast ran in offline Chromium on CPU. These [times](fresh_time.json) include writing PNGs, with browser transfer and JSON extraction for the heuristic methods. Measurements start after loading, retain the first generation and use batch one.

| Method | Median / p95 | Maximum reported host RSS | CUDA allocated | Rental per 1,000 at median |
|---|---:|---:|---:|---:|
| Perch | 535 / 859 ms | 1.17 GB | — | $0.037 |
| Cast | 543 / 822 ms | 1.13 GB | — | $0.038 |
| SANA-Sprint | 949 / 999 ms | 6.79 GB | 10.92 GB | $0.066 |

Rental estimates exclude setup, training and evaluation. Browser RSS sums Python and its children, so shared pages may be counted twice. The reference reports process high-water RSS and CUDA tensor allocations without driver overhead. Only the broad test is timed under isolated workloads. The category-focused batch used concurrent workers to test recognition.

## Limits and interpretation

This experiment tests selection under a fixed representation. It cannot draw a missing body part, infer the back of a subject from one view or generate a new pose between two available ones. View numbers identify two existing groups of source images. They are not calibrated camera angles.

**Measurement limits.** OpenCLIP ViT-B/32 ranks each original caption among 96 candidates in its set. The LAION linear predictor provides an aesthetic proxy. Faster R-CNN identifies a requested class if its highest confidence reaches .5. On the broad test the classes come from the intersection of caption mentions and COCO annotations. Presence alone cannot validate roles or spatial relationships. CLIP seed distance can also rise because a subject was lost. No human preference ratings were collected.

**Coverage and reuse.** The selected source ID is the training photo supplying the spatial brightness rank field. Colors can also come from two other photos. Shared-source counts omit backgrounds and secondary color sources. Two outputs can have different hashes while sharing substantial structure. The generator continues to rely heavily on training photographs. The data do not support a comparison of training-set memorization with SANA-Sprint.

## Sources

[Foreground](../fusion/sources.json) and [background](../habitat/sources.json) manifests give authors, source links, hashes and [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) licenses. Adaptations include masking, cropping, ranking, color transfer, warping and compositing. Keep credits with exports. The editor includes additional notices. [COCO](https://cocodataset.org/) annotations and [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip), [torchvision](https://github.com/pytorch/vision) and the [LAION aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) are used in the comparison.
