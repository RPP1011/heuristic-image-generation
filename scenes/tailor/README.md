# Tailor · fitting a person to a scene

[Offline editor with all four policies](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/tailor/scenes/tailor/costume.zip) · [Full-size sample and program](example.zip) · [1,536 previews with pose overlays](https://github.com/RPP1011/Heuristic-Learning/raw/experiment/tailor/scenes/tailor/gallery.zip) · [Reproduction and label-hidden review](reproduce.md)

**Tailor made people easier to detect. The requested action and overall picture remain unreliable.** On the broad test, the detector found a person in 32/32 requested cases, up from 4/32 with Perch. Retrieval of the original caption went from 52 to 50 of 192 images. One-step SANA-Sprint got 190. The aesthetic proxy fell for the heuristic. Keep the controls and the failure cases for the next experiment.

![First seeds from each broad subset, starting with the first inactive prompt and first two with planned people](broad.jpg)

The skier has no convincing skis. The rider floats beside an outline of a camel. In the final row an adult in a suit replaces the requested child. The fitted library was built around adult captions. Even a perfect score for the category “person” misses these failures. The first and fourth rows show the unchanged renderer when no person is present. The rule for this sheet takes the first inactive prompt and the first two active prompts in each dataset.

## Try a controlled change

Extract `costume.zip` and open `costume.html`. Choose **Tailor** under Figure fitting, enter “A man standing beside a bicycle.” and set seed 874. Drag **Joint adjustment** toward zero. The projected crop returns to its rigid pose. The preview shows the original source image, the planned joints in gold and the fitted control points in cyan. The JSON program stores the source credit, candidate scores, reflection, left/right assignment, transform, residuals and mesh statistics. The image remains editable without a network connection.

![Four examples with Perch, a whole-figure fit, articulated Tailor and the corresponding controls](examples.jpg)

## What was learned and what was specified

The [previous study](../cast) left human figures as drawings. [Replaying its 40 requested person images](prior.json) reproduced all 40 PNG hashes. The planner supplied at least one figure every time. Faster R-CNN detected a person in 4 of 30 single-figure scenes and all 10 scenes containing six drawn figures. That suggested testing the rendering of a planned figure while keeping the rest of the scene fixed.

* **Perch** supplies the pose, prop positions, foreground objects, exposure probes and background in all conditions. The [original model](../perch) draws the person from strokes. The [new renderer](tailor.js) runs after placement. Other objects keep their original transforms. The person's new shape can change its shadow and the parts of other objects it covers.
* **Whole** uses the 94 segmented, attributed figure crops from [Actors](../actors/learn.py). Each has 13 labeled joints and a tag from the training captions. The planner's pose and the selected photograph must have different COCO image IDs. Each candidate is aligned by a regularized similarity transform, testing both reflection choices and both assignments of left and right joints. The score combines normalized joint error, scale and rotation penalties, a small bonus for one of six activity groups, a penalty for repetition and seeded Gumbel noise.
* **Tailor** uses exactly the same photograph as Whole. Joint locations, the neck and segment midpoints constrain a moving least-squares similarity field. The operator caps local magnification and displacement, then interpolates between the global and local maps. Default strength is .86. It maps a triangular mesh at four source pixels per cell and samples the texture with alpha-weighted bilinear interpolation. Triangles with reversed orientation or negligible area are discarded. When triangles overlap, the greater alpha wins. No hidden body surface is reconstructed.
* **Costume** is an exploratory follow-up after inspecting the fixed examples. [Training](costume.py) counts how often each word appears in captions for a source image. Its contribution grows with caption agreement and decreases with the number of source images sharing that word. Exact word overlap can reduce the fit cost by up to .30. No additional images enter the library. The program exposes the terms and bonus. A word can refer to a bystander or an object outside the crop.

The data provide example poses, appearance and word statistics. The 13-joint anatomy, fitting algorithm and scoring coefficients are specified by hand. The pipeline uses browser rendering and ordinary numerical operations. SANA-Sprint, OpenCLIP, Faster R-CNN and Keypoint R-CNN run separately for comparison and evaluation. None supplies generation inputs.

## Broad head-to-head test

[96 previously unused prompts](holdout.json) comprise 48 PartiPrompts and 48 COCO validation captions. Each method produced a 1024 × 1024 image for both seeds of every prompt. The program receives only the text and seed. The trial checks that the original scene plan is identical. All 154 images without planned people were byte-identical between Perch and Tailor.

| Method | Caption first / 192 | Person / 32 | Other classes / 84 | All classes on multi-object cases / 30 | Mean aesthetic proxy | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Perch | 52 | 4 | 50 | 4 | 4.39 | .146 |
| Tailor | 50 | 32 | 52 | 12 | 4.28 | .163 |
| SANA-Sprint | 190 | 32 | 78 | 27 | 6.52 | .086 |

[Caption first](final.json) means the correct prompt has the highest OpenCLIP ViT-B/32 cosine among its 96 candidates. On the 38 images where a person was planned, Tailor recovered 7 captions, Perch 9 and SANA-Sprint 38. Across the full set Tailor trailed Perch by 1.0 percentage point (95% interval −3.6 to +1.6) and SANA-Sprint by 72.9 points (−80.2 to −65.1). The LAION aesthetic predictor fell by .105 versus Perch (−.157 to −.059), and by .530 on the changed subset.

[Presence](broad.json) uses Faster R-CNN at confidence .5 on classes named in the COCO caption and present in its annotations. Each class counts once per image. The 32 person cases represent 16 prompts. The increase versus Perch was 87.5 points (+71.9 to +100). On multi-class scenes detection of all requested classes improved by 26.7 points (+6.7 to +46.7). This checks coexistence only. A photo-trained detector may favor photographic content, and a correct detection does not establish who is riding, holding or looking at what.

[Intervals](report.py) use 10,000 paired bootstrap resamples by prompt, keeping both seeds and their labels together. Broad caption and image metrics are stratified by corpus. Focused comparisons stratify on whether the prompt has a named annotated prop. These are exploratory percentile intervals without a multiple-comparison adjustment.

**Diversity and novelty.** Seed distance is mean one minus CLIP cosine for the two images of a prompt. It rose by .017 for Tailor versus Perch (+.009 to +.026). Variation can reflect mistakes. Each of the three methods produced 192 distinct PNG hashes. No cross-prompt pair in a method had RMS distance below .01 on 32 × 32 RGB thumbnails in [0, 1]. The median nearest other-prompt distances were .197 for Perch, .198 for Tailor and .206 for SANA-Sprint. Tailor's 50 broad figure instances used 29 distinct crops. Two of 19 active prompts reused a crop across seeds. These checks cannot establish novelty relative to either model's training set.

## Does fitting the joints actually help?

[96 additional natural captions](focus.json) require a person in the COCO annotations and a person word in the text. The first 64 prompts also name an annotated object. All seeds are included, even the four images with no planned person because the parser missed “guy” or “gentleman”. Object labels are used only for evaluation. The gallery has a pose switch for cases with a single planned person.

![Fixed first-seed comparison across rendering and selection policies on person prompts](comparison.jpg)

| Method | Person / 192 | All props / 128 | Person and all props / 128 | Caption first / 192 | Aesthetic proxy |
|---|---:|---:|---:|---:|---:|
| Perch | 22 | 31 | 3 | 28 | 5.33 |
| Whole | 188 | 50 | 49 | 22 | 4.63 |
| Tailor | 185 | 55 | 53 | 27 | 4.63 |
| Costume, exploratory | 185 | 55 | 52 | 30 | 4.65 |
| SANA-Sprint | 192 | 122 | 122 | 164 | 6.70 |

In the first row the source is dressed for snow sports while the caption asks for surfing. The second row changes the skater’s stance, but one foot still misses the board. In the television scene the planner makes people tiny relative to the screen. These failures involve different choices of source, contact and scale.

Most of the recognition gain is present with a single global fit. Tailor increased the share of images containing both person and props by 39.1 points over Perch (+29.7 to +48.4) and by 3.1 points over Whole (0.0 to +7.0). The annotations indicate coexistence. They do not specify that the person touches the object. The aesthetic score fell by .70 versus Perch (−.80 to −.61).

### Measuring control in the pixels

The [program traces](focus_trace.json) cover 244 fitted figures. Average root-mean-square joint error measured at the control points fell from .289 to .109 torso lengths. The field moved every figure's control points closer to its target on average. The renderer discarded 8,381 of 561,024 triangles (1.49%). Twenty-seven source rectangles extended outside the internal tile, which can include transparent margins. Warping can leave missing limbs or duplicate contours.

[Keypoint R-CNN](keypoints.py) independently estimated the pose from each finished image with one planned figure, covering 172 images per main heuristic policy. The highest scoring detection is used at or above .5 confidence. Undetected poses score zero. A global left/right swap is allowed to resolve viewpoint ambiguity, choosing the assignment with smaller total distance capped at two torso lengths per joint. Distances are measured against the projected 13-joint plan in units of its shoulder-to-hip length, clamped to the fit range.

| Fraction of joints within tolerance | Whole | Tailor | Paired gain with 95% interval |
|---|---:|---:|---:|
| All joints within .4 torso lengths | 80.2% | 90.7% | +10.4 pts [8.2, 12.6] |
| Wrists and ankles within .4 | 66.0% | 84.4% | +18.5 pts [15.0, 21.8] |
| All joints within .2 | 45.8% | 75.2% | +29.4 pts [26.6, 32.2] |

[Both photo methods](analysis.json) had a qualifying pose detection on all 172 images. This is a different model from the class detector. The pose estimator found a qualifying person on just 18% of Perch drawings, making a pose comparison with the drawings hard to interpret. SANA-Sprint has no obligation to use our internal pose. This check estimates how precisely the renderer follows **its own plan**, even when the plan is wrong for the prompt.

### Do caption words pick better figures?

[Costume](contrast.json) changed 138 images. Correct caption retrieval rose by 1.6 points versus Tailor (−3.6 to +6.3). Mean cosine increased by .00336 (−.00003 to +.00683). These results are inconclusive. Seed distance fell by .030 (−.044 to −.015). The 244 figures used 61 distinct crops compared with 71 for Tailor, and reuse between seeds rose from 19 to 45 of 94 eligible prompts. The follow-up used the same focused set after example inspection and has no independent broad score.

**Next experiment.** Keep the joint controls. Test a scene planner that places the person and object as a unit, with explicit constraints on the hands, feet and support surface. Use held-out prompts that distinguish riding from standing beside the same object. The camel and horse examples show why merely counting detections can reward the wrong composition.

## Time and resources

All broad runs were timed separately on a RunPod host with an Intel Xeon Gold 6133 and one RTX A4000 at $0.25/hour. The two heuristic policies ran on CPU in Chromium. The 1.6B SANA-Sprint reference used one inference step, BF16, batch one and synchronized GPU calls. Each [record](fresh_time.json) includes PNG export after loading. Heuristic time also includes transferring the PNG and extracting the scene program. The first timed image is retained.

| Method | Median / p95 | Host RSS | GPU allocated | Rental per 1,000 at median |
|---|---:|---:|---:|---:|
| Perch | 606 / 932 ms | 1.18 GB | — | $0.042 |
| Tailor | 604 / 914 ms | 1.20 GB | — | $0.042 |
| SANA-Sprint | 810 / 842 ms | 6.75 GB | 10.92 GB | $0.056 |

Browser RSS sums the controlling process and its children, and can double-count shared pages. The reference records process high-water RSS and peak CUDA tensor memory. The estimated costs omit startup, training, evaluation and idle time. The focused jobs overlapped each other and are excluded from speed claims. A lower median on this host says little about other hardware or batched throughput.

## Scope and sources

This is a conditional collage and deformation system. The learned assets are small and often distinctive. Recombining them does not provide evidence of original faces, identity, clothing or previously unseen body surfaces. The model cannot reliably satisfy age or activity cues. No human preferences were collected. [review.py](review.py) supports a local comparison using the paired seeds, either at preview resolution or with regenerated full-size PNGs.

* [Human sources](../actors/actor_credits.json) use [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) for license 4 and [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) for license 5. The images were cropped, masked, quantized, transformed and relit. Adaptations of BY-SA figures are shared under CC BY-SA 2.0. Keep the credits and indicated license with each export.
* [Object sources](../fusion/sources.json) and [background sources](../habitat/sources.json) use CC BY 2.0. [COCO](https://cocodataset.org/) annotations and [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* [PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip), [torchvision](https://github.com/pytorch/vision) and the [LAION predictor](https://github.com/LAION-AI/aesthetic-predictor) supply benchmark prompts, the reference and independent evaluation models.
