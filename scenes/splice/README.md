# Splice · assembling subjects from multiple sources

**The fitted joins reduce dependence on any single source, but most local texture still comes directly from the photographs.** On a fresh 96-prompt test, caption retrieval dropped from 40 to 38 of 192 images relative to Clarity. SANA-Sprint reached 180. Keep Clarity as the stronger baseline for further work. Splice is useful for inspecting how a subject is assembled.

[Download the offline studio](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/splice/scenes/splice/splice.zip) · [Browse all 960 previews offline](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/splice/scenes/splice/gallery.zip) · [Reproduce the study](reproduce.md)

Unzip either download and open the HTML. In the studio, try “The brown cat is lying on a luggage bag.” with seed `1786956566`. Choose **Source map** to see which photograph supplies each region. Switch between one, two and three sources, isolate a subject or export the 1024 × 1024 PNG and JSON program. The gallery contains this experiment's scores and both seeds. The older examples embedded in the underlying editor belong to earlier experiments.

![Five prompts with identical first seeds across Clarity, straight cuts, fitted cuts, three sources and one-step SANA-Sprint](comparison.jpg)

The first row illustrates a failure of the scene plan. Two cats appear as dark masses outdoors and there is no evidence of research. In the third row the cat and the luggage occupy separate positions. Joining different cats cannot put one on the bag. Even the reference struggles with the astronaut and horse roles.

## What the operation learns

[Clarity](../clarity) retains a 128 × 128 brightness rank field per masked object. Its default color scale preserves the primary source's brightness within each quantile and combines chroma from the other two sources. Splice changes **where the ranks come from** and leaves this color model intact. The generator uses only the prompt, seed, fixed data and explicit algorithms. Training the joins and rendering require no neural models.

1. For each of 56 classes, two views and three possible primary sources, [fit.py](fit.py) tries both orientations and the two orders of the remaining photographs. A dynamic program finds a path through the fields, moving at most one column per row. Local costs measure mask disagreement, rank differences, jumps, bending away from the center line and lateral motion.
2. The final selection penalizes disconnected foreground and uneven source proportions. The straight control keeps the same pair and direction and matches the foreground share to within 0.74 percentage points in every case. The three-source mode fits two noncrossing seams.
3. [splice.js](splice.js) reads the fitted paths. Each cell has an exact source before color, resampling, lighting, pose and occlusion. The source colors in the diagram correspond to the photograph indices. The regions have no learned anatomical labels.

![Per-cell structural provenance for six classes and four assembly rules](parts.jpg)

## How much material is new?

[Structural audit](audit.json) over all 336 primary configurations, with equal weight per configuration. The closest match for each metric can be any of the six rank fields for that class or its mirror. Windows are aligned to the same coordinates and include at least 32 foreground cells. A match requires all 64 ranks, including background zeros, to agree.

| Mode | Mean largest source share | Highest rank correlation, mean | Best mask IoU, mean | Exact 8 × 8 matches | Mean jump at join |
|---|---:|---:|---:|---:|---:|
| Clarity | 100% | 1.000 | 1.000 | 100% | — |
| Straight | 54.2% | .773 | .901 | 92.9% | 73.1 |
| Splice | 54.2% | .776 | .902 | 90.7% | 37.6 |
| Three sources | 41.0% | .690 | .877 | 81.9% | 41.3 |

Splice roughly halves the mean absolute jump across visible seam edges on the 0–255 rank scale. The optimizer directly rewards this property. Smaller jumps do not establish that the pose makes sense. The horse in the diagram has a detached hoof. Across the 156 actual fitted subject occurrences the largest share averaged 53.6% and exact patch reuse remained 90.7%. These are structural measurements before rendering. They exclude backgrounds and cannot establish originality of finished RGB images or novelty relative to SANA's training set.

## Fresh 1024 × 1024 comparison

[Manifest](holdout.json) with two fixed seeds each for 48 PartiPrompts and 48 COCO validation captions. The [sampler](holdout.py) excludes prior prompt rows, image IDs and text, and filters training captions from the COCO draw. No output selection. All methods see the same prompts and seeds. Only 49 prompts activate fitted subjects. All 94 unaffected images were byte-identical among heuristic variants. The shared first-stage scene plans and original Clarity replays are checked in [trial.py](trial.py) and [test.py](test.py).

| Method | Caption first /192 | Active /98 | CLIP similarity | Aesthetic proxy | Classes /108 | All in multi-class /28 | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clarity | 40 | 25 | .2199 | 4.43 | 40 | 1 | .150 |
| Straight | 36 | 21 | .2178 | 4.39 | 39 | 3 | .148 |
| Splice | 38 | 23 | .2180 | 4.40 | 41 | 3 | .148 |
| Three sources | 36 | 21 | .2173 | 4.39 | 40 | 2 | .147 |
| SANA-Sprint | 180 | 91 | .3173 | 6.54 | 106 | 26 | .087 |

[Measurements and intervals](final.json) use OpenCLIP ViT-B/32 text retrieval among all 96 prompts, an LAION linear aesthetic predictor and Faster R-CNN at 0.5 confidence for [captioned classes also present in COCO annotations](fresh_targets.json). These are automated proxies. They miss spatial errors, are sensitive to rendering style and do not substitute for blind human judgments. Scoring runs separately after generation.

- **Prompt adherence.** The Splice change in top-one retrieval versus Clarity was −1.0 percentage point with a paired 95% interval of −4.2 to +2.1. Mean cosine similarity fell by .00191 (−.00384 to −.00015). The gap to SANA-Sprint in retrieval was −74.0 points (−81.3 to −66.1). Intervals resample prompts 10,000 times with both seeds together and stratify retrieval by corpus. Multiple comparisons are exploratory.
- **Recognition.** For [the 56 targets directly affected by the join](paired.py), both Splice and Clarity reached 33 detections. Splice gained an elephant and a chair on both seeds and lost two phones, a skateboard and a train. The paired interval for the change spans −11.1 to +13.0 points. At thresholds .3 and .7, Splice scored 40 and 29 versus 37 and 32 for Clarity.
- **Composition.** The multi-class column tests co-presence only. An exploratory [exact count test](counts.py) on nine prompts with explicit numbers and detectable categories yielded 3/18 for Splice and Clarity, 2/18 for three sources and 11/18 for SANA-Sprint. It counts people together regardless of age or role. The small sample and imperfect detector limit interpretation.
- **Diversity.** All five sets had 192 unique PNG hashes. No cross-prompt pair fell below .01 RMS after area downsampling RGB to 32 × 32 on [0,1]. Larger CLIP cosine distance between seeds can also reflect changing the subject or losing prompt fidelity. This test has two seeds per prompt.

## Compute

One shared RunPod host with a Xeon Gold 6133 and RTX A4000 at $0.25/hour. The heuristic renderer ran in offline Chromium on CPU. The reference used the pinned 1.6B SANA-Sprint model, one step, BF16. Batch size one. Times include writing PNGs after loading, with the first generation retained. Browser timings include transfer of the program and PNG to Python.

| Method | Median / p95 | Max host RSS | Peak CUDA allocated | Rental per 1,000 at median |
|---|---:|---:|---:|---:|
| Clarity | 549 / 861 ms | 1.25 GB | — | $0.038 |
| Straight | 554 / 804 ms | 1.24 GB | — | $0.038 |
| Splice | 560 / 812 ms | 1.26 GB | — | $0.039 |
| Three sources | 551 / 841 ms | 1.19 GB | — | $0.038 |
| SANA-Sprint | 801 / 821 ms | 6.63 GB | 10.92 GB | $0.056 |

Rental estimates exclude setup, fitting and evaluation. [Host memory](fresh_time.json) sums Python and browser children after each image and may double count shared pages. [Reference RSS](reference.jsonl) is the process high-water mark. CUDA tensor allocations omit driver overhead. The hardware and software paths differ, and one host does not establish a general speed ratio.

## What to test next

Prioritize **relations and coverage**. A useful next test would bind a subject to a specific support surface, render contact and occlusion, and reverse the roles while holding appearance fixed. A detector can find both objects in either arrangement, so the evaluation needs to check the direction of the relation. The current assembly rule can remain an optional diagnostic.

## Sources

The [foreground](../fusion/sources.json) and [background](../habitat/sources.json) manifests list authors, links, source hashes and [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) terms. Adaptations include masking, cropping, warping, brightness ranking, quantization, seam fitting, blending and recoloring. Keep source credits with exports. [COCO](https://cocodataset.org/) annotations and Google and contributors' [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the studio for additional notices.

[PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip), [torchvision](https://github.com/pytorch/vision) and the [LAION aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) are used for evaluation.
