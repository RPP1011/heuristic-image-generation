# Perch · which object supports which?

**Perch closed the visible gap in 48 of 48 controlled support images, up from 15 with Clarity.** On the broad test, the new operation changed only two prompts out of 96. SANA-Sprint still dominates on caption matching, subject recognition and the aesthetic proxy.

[Offline editor](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/perch/scenes/perch/perch.zip) · [Full-size cat and suitcase edit](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/perch/scenes/perch/edits-00.zip) · [All 1,248 previews](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/perch/scenes/perch/gallery.zip) · [Blind review](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/perch/scenes/perch/review.zip) · [Reproduction guide](reproduce.md)

Extract the editor and open `perch.html`. Enter “A cat on top of a suitcase.” with seed `395600507`. Select **Show contacts** to see the outlines’ bounding boxes and sampled contact points. **Reverse roles** exchanges the operands while keeping the source drawings, photographs and backdrop fixed. Rewriting the sentence can also change the source selection. Use **Placement** to compare the older Clarity layout and simple box alignment.

![Five fixed-seed examples showing the prompt, contact guides, a role change with locked appearances and the reversed prompt](edits.jpg)

Each example archive includes the original and edited 1024 px PNGs, the matching programs and photo credits. Download [cat and suitcase](edits-00.zip), [apple and book](edits-04.zip), [bird and bicycle](edits-10.zip), [bus and truck](edits-24.zip), or [clock and book](edits-36.zip). The sheet names the aggregate archive produced by `python examples.py`. The repository distributes it in these five pieces.

The JSON records the input objects and inferred relation, fitting statistics, contact points and effective transforms. The original transforms remain in `plan.objects`. Use `plan.perch.fitted` when the binding is active. The new operation runs after the actual appearance layers are available. It uses [Clarity](../clarity) as the starting point because the [Splice experiment](../splice) found no reliable recognition benefit from cutting up subjects.

## What is learned

1. [Fit](fit.py) matches pairs of COCO training nouns separated by “on” or “atop” and filters by location, uniqueness and scale. The 1,941 retained observations yield 178 groups. Each [entry](model.json) gives sample count and medians of log size ratio, normalized vertical overlap and absolute horizontal offset. Groups with fewer than three observations are omitted. This is weak supervision from captions and object boxes. It can include mistaken associations.
2. [Bind](perch.js) looks for two subjects separated by a supported phrase and handles inverse directions. The relation grammar and cost function are hand-written. Grouped subjects, actors and more complex scenes can fall back to the prior renderer. For contact, category and pair priors are pooled with a global prior. Only 3 of the 24 directed support prompts have a retained pair-specific entry. For example, the model has 25 cat-on-suitcase observations, and the reverse direction uses backoff.
3. **Place and draw.** For each of 33 lateral shifts the solver compares the bottom contour of the upper layer to the top contour of the lower layer. It scores contact breadth, central support and excessive penetration. Both layers are scaled into frame, lighting is recalculated, and the upper subject is drawn last. A shadow is clipped to the receiving layer. The box control shares size priors and framing but omits contour fitting and the local shadow. Its left and above outputs match Perch byte for byte.

The model is a two-dimensional compositor. It cannot change articulation, infer a new viewpoint or determine whether a support could bear a load. Its generation path contains no neural model.

## The role-swap test

[24 pairs](pairs.json) × 2 orders × 2 seeds. Twelve pairs test support, six test left/right and six test vertical order without contact. The same integer seed is used across methods and reversed sentences. All 96 original Clarity plans already put the box centers in the requested order, as did the two new modes. The important checks are whether contours meet, both subjects remain recognizable and the output reverses correctly.

![Same seeds across Clarity, box alignment, Perch and SANA-Sprint](comparison.jpg)

### Mask contact

[Independent replay](masks.py) draws the transformed subject layers onto transparent canvases, verifies that the main PNG hash is unchanged and reads alpha ≥90. A pass requires the upper silhouette's centroid to be higher, a gap of at most three pixels somewhere or actual overlap, and less than half of the support hidden by the upper layer. The wider contact check additionally requires facing edges within three pixels or crossing in at least 10% of the narrower silhouette’s occupied columns. These are geometric diagnostics of the heuristic layers. SANA-Sprint does not expose equivalent layers.

| Mode | Contact /48 | Wider contact /48 | Median fraction of support covered |
|---|---:|---:|---:|
| Clarity | 15 | 12 | 0% |
| Box alignment | 21 | 6 | 0% |
| Perch | 48 | 48 | 2.68% |

[Raw mask measurements](masks.json) show the change clearly. The solver can close an air gap. It cannot turn a standing, cropped dog into a seated dog. The book can still be upside down. Some scaled-up objects dominate the frame.

### Finished-image evaluation

The same [Faster R-CNN evaluator](judge.py) independently identifies the highest-confidence box per requested class in each final PNG. Both classes must exceed or equal .5 confidence. Direction checks center ordering along the requested axis. The stricter score adds an overlap test for support prompts only. A reversal success requires the stricter criterion on **both** opposite sentences with the same seed.

| Method | Both visible /96 | Correct direction /96 | Strict /96 | Both reversals /48 | CLIP chooses correct order /96 | Aesthetic proxy |
|---|---:|---:|---:|---:|---:|---:|
| Clarity | 59 | 57 | 51 | 16 | 45 | 4.56 |
| Box alignment | 61 | 59 | 58 | 18 | 51 | 4.68 |
| Perch | 64 | 62 | 61 | 19 | 45 | 4.72 |
| SANA-Sprint | 74 | 58 | 44 | 14 | 52 | 6.64 |

**The strict score favors shallow overlap.** It requires horizontal overlap of at least 20% of the narrower box. The upper box's bottom must be between −15% and +65% of the shorter height relative to the support's top. This can penalize convincing perspective views, including a person riding a vehicle.

| Allowed maximum vertical penetration | Perch | SANA-Sprint | Paired difference in percentage points, 95% interval |
|---|---:|---:|---:|
| 65% | 61 | 44 | +17.7 [5.2, 29.2] |
| 100% | 61 | 55 | +6.3 [−5.2, 16.7] |
| Uncapped | 61 | 58 | +3.1 [−8.3, 14.6] |

[Threshold sweep](sensitivity.py) and [paired results](relations.json). Intervals resample the 24 object pairs 10,000 times with both seeds and sentence orders kept together. Even under the strict rule Perch’s improvement over box alignment was only three cases, with an interval spanning zero. The evidence supports a change in contact geometry. It does not demonstrate higher general compositional or visual quality.

## Natural language and false activations

The separate [COCO slice](natural.json) contains 48 validation captions whose two matched categories occur in the annotations, with “on” or “atop” between the nouns. I reviewed the captions before the heuristic trial and marked [28 plausible physical support relations](relations.py). These labels are from one text-only review. Both seeds are retained. All 48 captions are in the gallery.

The renderer acted on **16 of 28** support captions and **5 of the 20** others. This is important even when a fitted placement looks plausible. In caption 10, a bus parked on the side of a road is next to a bike. The lexical matcher skips the road and puts the bus on the bike. Caption 27 similarly gives a cat looking at a screensaver a physical relationship to the laptop.

![Five natural captions with two intended and three unintended activations](natural.jpg)

For the 16 activated support captions, actual mask contact increased from 11/32 to 32/32 across both seeds. Across **all 56** reviewed support images, the detector found both objects in 13 Perch images, 15 Clarity images and 49 SANA-Sprint images. The strict criterion gave 8, 7 and 8 respectively. Removing the upper overlap cap gave 10, 12 and 41. The latter contrast highlights how much the strict metric misses. [Caption diagnostics](diagnose.py) and [raw detections](natural_boxes.json) are included.

## General 1024 × 1024 test

[96 fresh prompts](holdout.json) from PartiPrompts and COCO validation, 48 each, with two fixed seeds. No output selection. The new rule ran on just two prompts. One asks for an avocado on a table and the existing vocabulary substitutes an apple. The other describes people waiting on a ball and the parser stacks a tennis racquet on a ball. The other 188 images are byte-identical to Clarity.

| Method | Caption first /192 | Mean CLIP cosine | Aesthetic proxy | Detected classes /96 | All in multi-class /20 | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Clarity | 43 | .2252 | 4.47 | 32 | 0 | .1334 |
| Perch | 44 | .2254 | 4.47 | 32 | 0 | .1331 |
| SANA-Sprint | 183 | .3146 | 6.59 | 88 | 15 | .0915 |

[Full report](final.json) with per-prompt bootstrap intervals stratified by corpus. Retrieval ranks each prompt against the 96 candidates with OpenCLIP ViT-B/32. Perch trails SANA-Sprint by 72.4 percentage points (95% interval 64.1 to 80.2). The two activated prompts do not support a useful subset interval. The aesthetic score uses the LAION linear predictor. COCO detections use [classes named in the text and annotated in the original photo](fresh_targets.json). Co-presence alone does not establish spatial accuracy. Neural models run only in reference generation and external evaluation.

**Diversity and reuse.** All methods yielded 192 distinct PNG hashes. No pair from different prompts had 32 × 32 RGB RMS below .01 on [0,1]. Seed distance is one minus CLIP image cosine. It can increase when the subject changes incorrectly. [Source selection audit](coverage.json) found 124 fitted foreground instances in 92 Perch images drawn from 79 distinct structure photos. Of 46 prompts using fitted foregrounds for both seeds, 15 reused at least one such photo. The generator still reuses training material extensively. These diagnostics cannot measure novelty against SANA-Sprint's full training distribution.

**Human evaluation.** The [offline review](review.zip) shows both seeds, randomizes prompt order and balances anonymized sides within each corpus. It asks about visual quality, prompt details, composition and useful variation. The included study uses 256 px previews. The [guide](reproduce.md) covers full-resolution generation and scoring. No human votes have been collected.

## Compute

One RunPod host with Xeon Gold 6342 and RTX A5000 at $0.27/hour. The renderer runs in offline Chromium on CPU. The pinned reference uses SANA-Sprint 1.6B, one step and BF16 on CUDA. Both run serially at batch one after loading. Timing includes PNG writing and, for the heuristic paths, transferring the program and PNG to Python. The first generation is included. The broad set provides the following [timings](fresh_time.json).

| Method | Median / p95 | Host RSS | Peak CUDA allocated | Rental per 1,000 at median |
|---|---:|---:|---:|---:|
| Clarity | 400 / 652 ms | 0.92 GB | — | $0.030 |
| Perch | 404 / 683 ms | 0.96 GB | — | $0.030 |
| SANA-Sprint | 505 / 530 ms | 6.65 GB | 10.92 GB | $0.038 |

On the role-swap set the Perch median was 435 ms versus 514 ms for the reference. Host memory sums Python and browser children after each image and may double count shared pages. Reference RSS uses the high-water mark and CUDA allocation excludes driver overhead. Rental estimates assume continuous use on this host and exclude setup, fitting, scoring and packaging. The renderer’s p95 is slower than the reference on the broad test.

## Implications

Keep the reversible placement operation as an editing tool. The larger problems are recognizing what each phrase refers to, choosing a complete subject in a suitable pose and matching the setting. A useful next comparison would keep the relation solver fixed and test whether selecting sources by pose, visibility and camera angle improves recognition without increasing dependence on individual training photographs.

## Sources

The [foreground](../fusion/sources.json) and [background](../habitat/sources.json) manifests list authors, links, source hashes and [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) terms. Adaptations include masking, cropping, warping, brightness ranking, quantization, blending and recoloring. Keep source credits with exports. [COCO](https://cocodataset.org/) annotations and Google and contributors' [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the studio for additional notices.

[PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip), [torchvision](https://github.com/pytorch/vision) and the [LAION aesthetic predictor](https://github.com/LAION-AI/aesthetic-predictor) are used for evaluation.
