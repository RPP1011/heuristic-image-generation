# Does a better scene plan improve the image?

**The planner recognized more annotated objects but did not improve caption retrieval.** The previous and new automatic pipelines each matched 88/192 draws. Providing a plan by hand gave 90. SANA-Sprint matched 184.

Experiment 32 separates the object list from placement and rendering. A nearest-neighbor model searches 116,394 training scenes using words and box coordinates. The image generator still uses the non-neural [binding renderer](../binding), including its existing background, poses, part colors and object appearance. The photographic people from [experiment 31](../actors) are off. The independent reference is one-step SANA-Sprint 1.6B.

![Fixed examples of each planner and the independent reference](scenes.jpg)

These are seed one of indices 0, 16, 32, 48 and 80, chosen by position. Each thumbnail is downsampled from a 1024 × 1024 render. Build the offline comparison and generator with Python's standard library.

```sh
cd scenes/frames
python build.py
```

Open **frame_study.html** for all 1,344 previews and program traces or **frame_studio.html** for just the generator. Try “A baseball pitcher who is in mid pitch.” with the previous and learned planners. The old object list has a sports ball. The new one adds a person. Inspect the vote weights, retrieved training IDs, chosen layout, boxes and sources in the JSON. The second row also shows why retrieval is only a proxy. The heuristic adds a person but the pose does not clearly show a pitch. The reference puts a bat in the pitcher's hands. A different example, “A panda made from folded newspaper on a dark wooden desk,” shows how a desk can trigger an unrelated keyboard and laptop. The renderer has no panda category.

For a manual intervention choose **Manual plan** and enter `person | ride | skateboard`. Switch to **Manual plan and learned layout** to allow box transfer. The CLI, Node bundle, reproducibility checks and optional blind comparison are in the [reproduction guide](reproduce.md).

## What the planner learns

1. [Index](fit.py) COCO train2017 captions and instance annotations. Keep up to seven of the largest non-crowd boxes with at least 0.3% of the image area. Pool the caption words and adjacent bigrams for each image, dropping common function words. Keep 11,231 terms observed in at least 24 training scenes. The index has 2,780,888 postings and contains no image pixels.
2. [Retrieve](frames.js) up to 96 scenes by inverse document frequency, a bigram bonus and agreement among captions. Weight each neighbor by its score relative to the best, raised to the fourth power. Count each category once per image with a small discount for tiny boxes.
3. **Roles** updates the existing parser's object list. It can reject weak implicit objects, add up to two categories and infer a few person–object links. Thresholds, the four-object cap and relation rules are hand-written. Votes and box priors come from data. They reflect common co-occurrences and can introduce unrequested objects.
4. **Layout** searches those neighbors for one-to-one assignments to the current objects. It rejects some explicit direction reversals, penalizes incompatible size, shape, position and unnecessary overlap, and samples with seeded noise. It blends the centers and sizes toward one selected configuration, preserving aspect ratios and moving joints with their objects. Registered interactions, seated subjects and active support constraints skip this step.
5. **Both** (`frames`) combines the two interventions. **Manual** (`supplied`) and **Manual + layout** (`guided`) replace the parser's output with a separate caption-only plan. All methods retain background and appearance cues from the text. Only the first four heuristic methods are text-only.

## What the plans get right

The [separate plan audit](inventory.py) uses 1,024 other COCO validation images, one randomly sampled caption per image and one seed. The planner receives only the caption and seed. We compare predicted categories and pre-render boxes to up to seven annotated boxes per image using the same area filter as training.

| Planner | Category F1 | Precision | Recall | Spatial recall | Empty plans |
|:--|--:|--:|--:|--:|--:|
| Previous | 72.00% | 87.11% | 66.70% | 15.41% | 29 |
| Roles | 74.16% | 87.39% | 69.91% | 15.57% | 17 |
| Layout | 72.00% | 87.11% | 66.70% | 15.33% | 29 |
| Both | 74.16% | 87.39% | 69.91% | 15.76% | 17 |

These are per-caption means over distinct category names. Spatial recall gives each true category the best same-class intersection over union, zero if absent, and averages over true categories. The paired 95% bootstrap interval for F1 gain was +1.52 to +2.85 percentage points. For spatial recall it was −0.17 to +0.86 points. There is evidence of better category prediction, little evidence of more accurate placement. A photograph may contain objects never mentioned in its caption, and multiple layouts can satisfy the same description. See [aggregates](inventory.json) and [per-image plans](inventory.json.gz).

## End-to-end comparison

The [prompt manifest](prompts.json) uses 48 unfiltered COCO validation captions, 32 captions selected for relation words and multiple annotated categories, then 16 authored challenges. The [sampler](prompts.py) excludes image IDs and normalized captions from listed earlier studies plus exact normalized training captions. Each system gets the same 96 texts, two fixed seeds per text and the same output resolution. Integer seeds are repetitions across different samplers. Reference pretraining overlap is unknown.

[Manual plans](plans.json) were written from the captions before looking at outputs. They are a single interpretation with at most four objects drawn from 80 categories. The unsupported field lists examples the vocabulary cannot express. Approximate mappings include “bird” for swan and “boat” for kayak. The manual arms are diagnostics with extra inputs, not automatic contenders or a guaranteed upper bound. Their planner scores against these same labels would be circular, so we report image-level scores separately.

OpenCLIP ViT-B/32 ranks the intended caption against all 96. Aesthetic is a LAION linear prediction on CLIP embeddings. Diversity is mean cosine distance between two seeds. Neither proxy establishes human preference. No human votes were collected. These results fall short of parity. All neural tools are outside the heuristic generator.

| Variant | Top 1 /192 | Random /96 | Relation /64 | Open /32 | Aesthetic | Diversity | Detected /282 | Screen /56 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Previous | 88 | 47 | 30 | 11 | 6.014 | 0.094 | 201 | 19 |
| Roles | 90 | 50 | 29 | 11 | 6.026 | 0.094 | 212 | 20 |
| Layout | 89 | 50 | 26 | 13 | 5.970 | 0.096 | 206 | 19 |
| Both | 88 | 50 | 25 | 13 | 5.994 | 0.098 | 218 | 20 |
| Manual | 90 | 50 | 27 | 13 | 6.072 | 0.080 | 225 | 28 |
| Manual + layout | 85 | 50 | 22 | 13 | 6.050 | 0.088 | 227 | 22 |
| SANA-Sprint | 184 | 93 | 59 | 32 | 6.772 | 0.085 | 259 | 40 |

Detected counts distinct requested categories visible to Mask R-CNN ResNet-50 FPN v2 at confidence 0.50 or higher, one hit at most per class and draw. Screen counts draws passing every eligible relation in the manual plan. It uses the top detection per class, checking overlap, relative centers or containment depending on the predicate. Only pairs of different supported classes with checkable relations are eligible. This loose test misses pose, ownership, counting and physical contact. The detector can favor photos. Unsupported nouns still count against the full-caption retrieval task.

The combined planner changed 144/192 outputs. It retrieved 50/96 random captions versus 47 for the old renderer. It lost five matches on the relation subset and gained two on the authored challenges. Overall the difference was zero, with a paired 95% bootstrap interval of −4.17 to +4.17 percentage points. Supplying a plan by hand changed retrieval by +1.04 points relative to the previous renderer (−5.21 to +7.29). Intervals use 10,000 resamples of whole prompts, keeping both seeds together. These are descriptive comparisons without multiplicity correction.

The combined planner included 264 of the 282 requested category occurrences, counting each class once per draw. The external detector found 218 of the 282 in the rendered images. Even a manual inventory cannot guarantee that a small or occluded object survives rendering. Of the 96 captions, 46 were flagged for a vocabulary limitation and eight had no supported foreground in the manual interpretation. For the 50 captions without a flag, the combined automatic model matched 62 of 100, manual plans 59 and SANA-Sprint 94. Vocabulary coverage is only part of the gap.

## What is the background contributing?

After inspecting the differences in the object lists, we ran a separate [layer test](layers.py) with 576 additional renders. The renderer kept the prompt, seed, object programs and placement fixed for the gray and swapped backgrounds. For background alone it used an empty foreground plan and checked that the background program matched. A single seeded cyclic permutation assigned each prompt another prompt's scenery at the same draw index. We checked that rescoring the reference produced identical ranks.

| Render | Top 1 /192 | Difference from both layers, percentage points (95% interval) | Aesthetic proxy |
|:--|--:|--:|--:|
| Both layers | 88 | — | 5.99 |
| Foreground on neutral gray | 72 | −8.33 (−15.63 to −1.04) | 4.27 |
| Background alone | 16 | −37.50 (−47.40 to −27.08) | 5.92 |
| Same foreground, different prompt's background | 55 | −17.19 (−23.96 to −10.94) | 5.94 |

Of the 88 successful draws, 24 matched with both layers while neither layer matched alone. The wrong background scored 8.85 points below neutral gray (paired interval −15.63 to −1.56). Intervals condition on this particular permutation. The aesthetic predictor barely moved after swapping the scene, even as caption retrieval dropped. Optimizing that score alone would hide this failure. The test measures sensitivity to a single permutation and to a neutral background. It does not isolate lighting, geometry and content individually. See [per-draw scores](layer_scores.json) and [paired estimates](layers.json).

**Next experiment.** Compare the same foreground on a background inferred independently and on a scene where the foreground and background share a ground plane, scale, light direction and occlusion order. Use new prompts, keep the same object inventory and measure both caption ranking and contact errors. The layer intervention supports testing that hypothesis. It does not establish how much a joint renderer could improve.

## Source reuse

The automatic combined model produced 192 distinct hashes across 192 draws, and SANA-Sprint produced 192. The full-image nearest-neighbor audit compares each image to 1,288 checksum-verified training photographs from the object and material banks. The median / 95th percentile / maximum cosine similarity was 0.718 / 0.789 / 0.825 for the combined model and 0.756 / 0.886 / 0.905 for the reference. On 12 draws, the nearest photograph was listed in the object program. This is a limited test of whole scenes. It can miss copied parts. The heuristic still uses deformed photographic material, and the reference training set is unknown.

Keep the source JSON with image exports. COCO source codes 4 and 5 indicate [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) and [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Photo adaptations use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The new layout index uses annotation geometry and words only.

## Runtime and resources

Sequential, batch-one replays on the same RunPod host with an AMD EPYC 7C13 and one RTX 3090 24 GiB. Each timed draw ends with PNG bytes in process memory. Chromium also returns the JSON program. Initial model loading, disk writes and evaluators are excluded. Each replay verified all 192 PNG hashes.

| Method | Mean ms | Median ms | p95 ms | Host GiB | CUDA GiB | Cost per 1,000 |
|:--|--:|--:|--:|--:|--:|--:|
| Both, Chromium CPU | 147.9 | 145.6 | 191.9 | 1.42 | No CUDA | $0.0090 |
| SANA-Sprint, CUDA | 466.6 | 464.5 | 473.2 | 6.18 | 10.17 | $0.0285 |

The rental rate was $0.22/hour. Costs extrapolate continuously busy time on that host, without setup, fitting, benchmarking or storage. The CPU method does not require a GPU rental. Host memory is sampled total process-tree RSS for the browser run (shared pages may be counted twice) and the process high-water mark for the reference. CUDA is peak PyTorch allocation, excluding non-PyTorch overhead.

## Verification

All 192 previous-renderer control PNGs matched the unmodified binding studio. Offline browser tests matched 72 sampled outputs and exercised the controls at mobile width. [Boundary checks](check.py) verified that the generation-only build omits manual labels and scores and that changing the manual plan leaves automatic renders identical. A clean rebuild reproduced the first combined PNG and all three analysis reports. The [full report](report.json) includes bootstrap intervals, threshold checks and timings. Use the [reproduction guide](reproduce.md) to inspect the per-image data and regenerate full-resolution outputs.
