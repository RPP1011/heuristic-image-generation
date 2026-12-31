# Tandem · Does learning relative placement convey an action?

Experiment 52 adds an editable, non-neural interaction planner to [Tailor](../tailor/README.md). It learns where an object tends to sit relative to a posed body. The editor can move the two together while preserving their appearance sources and pose. In the controlled comparison, changing that offset makes contact much more frequent. An independent evaluator still confuses the action with standing beside the object about half the time.

**Try it.** Unzip [tandem.zip](tandem.zip), open `tandem.html` offline, and enter “A man riding a bicycle on the street.” Set seed 874 and move **Relative placement**. Switch **Scene plan** to compare with the original. [example.zip](example.zip) contains that PNG at 1024 × 1024 and its scene program. The [reproduction guide](reproduce.md) includes CLI generation, the fits and a label-hidden review tool.

![Comparing the original plan, separated placement, halfway and fitted placement](examples.jpg)

View [all 1,632 primary previews](gallery.zip) by opening the extracted HTML. The viewer switches between seeds and between paired actions. Previews are reduced and compressed. The evaluation used the full PNGs. The [broad](fresh.jpg), [controlled](focus.jpg) and [additional COCO](natural.jpg) sheets show a subset.

## What the model learns

1. [Fit](fit.py) reads COCO train2017 annotations. It selects the largest eligible person per image and records 13 joints in a hip-centered frame scaled by torso length. For each nearby category it records the center and dimensions of one object's box and distances from five groups of joints to the object polygons. Caption words provide weak action labels. A caption can describe someone else.
2. The [case library](model.json) fits 17,421 examples in 56 categories and chooses up to 18 per category using pose diversity, local density, contact and clipping. A separate standing pool yields 18 of 3,261 candidates. The fit excludes the photos used to render figures and objects. An example provides geometry independently of the two appearance sources.
3. The [planner](tandem.js) looks for a person, a supported action and one recognized object category. It ranks cases by verb agreement, clipping and distance to a chosen joint group, with seeded random variation. The vocabulary and wrist, hip and ankle rules are hand-written. Offsets, poses, proportions and contact distances come from the data.
4. The renderer selects one of six object fields by aspect ratio, mask fill and edge occupancy. It fits a separate figure to the skeleton and places both in the same coordinate frame. Reflection, placement strength and seed are inspectable. **Apart** uses the same selections and scale with a side-by-side offset. Centering can translate both subjects, and scene fitting or lighting may then change. **Standing beside** uses a separate standing pose and the same side-by-side rule in both modes.

Active plans replace the foreground. Extra subjects can disappear. A second recognized noun, even “train” in “train station”, can cause fallback to the previous planner. The fitted object may have a different viewpoint, shape or crop from the geometry example. Nothing enforces saddle contact, which hand grips a handle or how limbs should pass behind a foreground object.

## Broad comparison

[96 new prompts](holdout.json) combine 48 PartiPrompts sampled by category and 48 COCO validation captions. Each method gets the same text and two fixed seeds with one output per seed. All images are 1024 × 1024. Neural models run only as the reference and as external evaluators.

| Metric | Tailor | Tandem | SANA-Sprint |
|---|---:|---:|---:|
| Correct prompt first among 96 | 47/192 | 48/192 | 180/192 |
| PartiPrompts portion | 22/96 | 22/96 | 92/96 |
| COCO portion | 25/96 | 26/96 | 88/96 |
| Mean image–text cosine | .228 | .229 | .311 |
| Aesthetic proxy | 4.44 | 4.42 | 6.54 |
| Named COCO classes detected | 77/98 | 77/98 | 96/98 |
| All named classes on multi-class cases | 11/18 | 11/18 | 16/18 |
| Mean cosine distance across seeds | .163 | .164 | .088 |

Only **one prompt** activated the planner. The other 190 images match Tailor byte for byte. The one additional retrieval hit offers little evidence for generalization. The deficit versus SANA-Sprint is 68.8 percentage points on prompt retrieval (paired 95% bootstrap interval 60.9 to 76.6 points). See [full results](final.json) and [per-image scores](fresh_scores.json).

OpenCLIP ViT-B/32 ranks the exact text against the entire set, measures alignment and measures seed variation. A linear LAION predictor scores its image features. Faster R-CNN at .5 confidence checks [caption nouns also present in the validation annotations](fresh_targets.json). Presence can miss stylized figures, and it says nothing about count, role or correct arrangement.

Every method produced 192 unique broad PNGs. No cross-prompt neighbor fell below .01 RGB RMS on 32 × 32 thumbnails. The median nearest distance was .197 for Tandem and .213 for SANA-Sprint. These [pixel checks](fresh_pixels.json) cannot rule out copying parts. High seed variation can reflect drift from the prompt. We have no human votes or comprehensive training-set novelty test.

## Change only the action words

The [controlled set](focus.json) pairs riding, sitting on or holding with standing beside. Eight object categories × six contexts × two seeds give 96 paired decisions per method. Both captions in each pair share a seed. These scripted prompts test sensitivity to an edit. One scenario fell back, leaving 94 of 96 action images changed between Apart and Tandem. All 96 beside images are identical across those two methods. [Checks](analysis.py) verify the same pose, orientation, scale, layout case and foreground source IDs for active renders.

| Method | Action assignment /96 | Both detected /192 | Action close /96 | Beside separated /96 | Both spacing checks /96 |
|---|---:|---:|---:|---:|---:|
| Tailor | 53.5 | 129 | 58 | 4 | 1 |
| Apart | 47 | 135 | 1 | 71 | 0 |
| Tandem | 50 | 141 | 64 | 71 | 58 |
| SANA-Sprint | 91 | 184 | 90 | 29 | 27 |

**Action assignment** chooses between the correct and swapped pairings using summed image–text cosine. Chance is 48. Exact ties get half credit, including 21 ties for Tailor. Tandem gains 3.1 percentage points over Apart (95% interval −2.1 to +8.3). Its 12/12 on benches and 2/12 on suitcases illustrate variation by category. [Detailed estimates](analysis.json) use 10,000 paired resamples grouped by category. There are only eight groups. Treat the intervals as exploratory.

**Both detected** checks the person and object with Faster R-CNN. The separate [spacing test](proximity.py) uses the highest scoring Mask R-CNN mask of each class, requires confidence ≥ .5 and max-pools masks to quarter resolution. It requires the minimum gap ≤ 3% of person height in the action image and > 3% in the beside image. A missing detection fails its check. Reducing the cutoff to 1% or raising it to 8% leaves Tandem at 64 close action images.

Only 26 of the 58 Tandem pairs passing both spacing checks also get the action right. A large, misplaced object overlapping a person's torso can score as close. A person beside a bicycle may reasonably touch it, and even disjoint surfaces can overlap in projection. This explains why the spacing test should carry little weight as a measure of image quality. With SANA-Sprint, 65 of the 69 pairs failing the spacing test still match the actions correctly.

The 188 active controlled images use 67 layout source images, 81 pose sources, 50 actor photos, 40 object photos and 163 different actor–object photo pairs. Recombination and deformation are visible in the program, as is repeated use of the same people.

## Transfer to naturally worded interactions

A [separate sampler](natural.py) selects 48 new COCO validation captions using a person term, an action cue, a person annotation and at least one mentioned, annotated object in the rendering vocabulary. It does not run the planner to accept prompts. This set deliberately favors covered subjects. The planner activates on 35 prompts. All 48 remain in the comparison.

| Metric | Tailor | Tandem | SANA-Sprint |
|---|---:|---:|---:|
| Person detected | 92/96 | 94/96 | 94/96 |
| Person and all target objects detected | 49/96 | 60/96 | 93/96 |
| Correct caption first among 48 | 32/96 | 35/96 | 91/96 |
| Mean image–text cosine | .242 | .241 | .320 |
| Aesthetic proxy | 4.73 | 4.77 | 6.76 |

Relative to Tailor, joint detection rises 11.5 percentage points (paired 95% interval 0 to 22.9) and retrieval rises 3.1 points (−4.2 to +10.4). [Both intervals](transfer.json) resample captions and keep the two seeds together. The remaining gap is largely in the objects on the presence measure. The evaluator finds the person about as often for both Tandem and the reference. It cannot tell if the person has the right attributes.

## Exploratory variant · Prototype

The early examples include an oversized open suitcase and a standing figure for a seated prompt. [Prototype](prototype.py) clusters compatible training layouts by category and action, prefers common shapes and scores the rendered object's silhouette against the training mask in both orientations. It chooses from [200 representatives](centers.json). Clustering, ranking and silhouette choice change together.

I reran the controlled and additional natural sets with this policy, adding 288 images. [Preview sheets](alternative.zip) compare each with Tandem. [Results](contrast.json) show the tradeoff.

| Metric | Tandem | Prototype |
|---|---:|---:|
| Controlled joint detection | 141/192 | 165/192 |
| Controlled action assignment | 50/96 | 54/96 |
| Controlled both spacing checks | 58/96 | 71/96 |
| Controlled exact caption retrieval | 32/192 | 24/192 |
| Controlled layout sources used | 67 | 31 |
| Natural joint detection | 60/96 | 57/96 |
| Natural exact caption retrieval | 35/96 | 29/96 |

The estimated change in action assignment spans −7.3 to +14.6 percentage points. Fewer layout sources and improved object visibility in the scripted cases did not translate into higher retrieval. Prototype stays optional. There was no additional broad run of this policy.

## Where did the named objects go?

I [joined the program traces to the photo catalog](reproduce.md#compare-program-sources-with-detections) to see whether missing detections reflected missing assets. This counts one observation per named and annotated class per image. It measures which source the renderer used, without assuming that source is visible or recognizable in the result.

| Tandem test | Actor detected when used | Object detected when matching field used | Object detected outside field vocabulary |
|---|---:|---:|---:|
| Annotated broad subset | 20/22 | 53/66 | 4/10 |
| Additional COCO | 94/96 | 67/104 | — |
| Controlled | 191/192 | 142/192 | — |

Every target class covered by the actor or photo vocabulary has a matching source in these traces. In particular, all 104 object targets on the additional COCO set have a matching object field, yet 37 escape detection. These include six phone targets, five horses and five cakes. This narrows the failure to appearance, scale, occlusion, placement or evaluation error for those instances. A correct category alone says little about attributes or count.

The [broad sheet](fresh.jpg) shows a separate problem. “A bowl of Chicken Pho” gets a bird and a bowl as independent objects. “A baseball game” gets a single large ball. A foreground class audit misses those interpretation errors entirely. The next useful comparison would test phrase-level scene planning across the entire prompt distribution, with individual object renders to distinguish lost detail from occlusion in the final composition.

## Cost on the same host

The broad runs used one RunPod host with an Intel Xeon Gold 6133 and an RTX A4000 rented at $0.25/hour. The browser ran on CPU. The pinned 1.6B SANA-Sprint reference ran in BF16, one inference step, batch size one, with CUDA synchronization. Broad runs were separate and include the first image after model loading. Each [timing](fresh_time.json) includes PNG export. The heuristic also returns its program and transfers the PNG from the browser.

| Method | Median / p95 | Max host RSS | Peak CUDA allocated | Rental per 1,000 at median |
|---|---:|---:|---:|---:|
| Tailor | 570 / 940 ms | 1.18 GB | — | $0.040 |
| Tandem | 580 / 958 ms | 1.18 GB | — | $0.040 |
| SANA-Sprint | 1,023 / 1,074 ms | 6.85 GB | 10.92 GB | $0.071 |

RSS sums browser processes including the driver, so shared pages can count twice. The reference records process high-water RSS. CUDA allocation measures tensors. The rental extrapolation excludes startup, fitting, scoring and idle time. Focused runs overlapped and are excluded from this table. These timings are specific to this host and implementation.

## Data and attribution

The renderer crops, masks, quantizes, deforms and relights existing assets. It has a limited set of identities, materials and views. Preserve the appropriate source credits when exporting an image.

* [Human sources](../actors/actor_credits.json) use [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) for license 4 and [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) for license 5. The images were cropped, masked, quantized, transformed and relit. Adaptations of BY-SA figures are shared under CC BY-SA 2.0. Keep the credits and indicated license with each export.
* [Object sources](../fusion/sources.json) and [background sources](../habitat/sources.json) use CC BY 2.0. [COCO](https://cocodataset.org/) annotations and [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* [PartiPrompts](https://github.com/google-research/parti), [SANA-Sprint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers), [OpenCLIP](https://github.com/mlfoundations/open_clip), [torchvision](https://github.com/pytorch/vision) and the [LAION predictor](https://github.com/LAION-AI/aesthetic-predictor) supply benchmark prompts, the reference and independent evaluation models.
