# Can a better human figure fix human interactions?

Experiment 31 tests whether the missing piece is pose, relative size, or how the person is drawn. All seven non-neural variants use the same parser, object list and scene planner. The control is the [binding renderer](../binding). SANA-Sprint is an independent reference. No neural model participates in fitting our new operators, selecting a sample or rendering it.

**The combined change improved a detector-based overlap check from 43 to 63 of 128 draws but reduced caption retrieval from 62 to 52 of 192.** It also lowered the aesthetic proxy. Keep the previous model as the control for future work. SANA-Sprint remains far ahead on this sample.

![First seed of the first prompt in four interaction groups and the open group](scenes.jpg)

Each column uses the same text and seed. The sheet shows downsampled images at fixed indices 0, 16, 32, 48 and 80. Use the [reproduction guide](reproduce.md) to build the offline viewer with all 1,536 thumbnails, generation controls, source links and JSON export.

```sh
cd scenes/actors
python build.py
```

Open **actor_study.html** and choose **Comparisons**. In **Generate**, try “A man in a blue dress shirt and tie sitting in an office chair.” with seed 475736886. Compare **Previous renderer**, **Pose and scale** and **Pose, scale and appearance**. Move the pose blend, relative size and clothing color sliders. The exported program shows the chosen object, motion candidates, fixed point, pose, scale, source IDs and color shift where applicable. A prompt with no recognized subjects can still produce just a backdrop.

## What changes

- **Pose** uses the earlier [person and prop motion modes](../interact) derived from annotated training images. A rule chooses a plausible prop from recognized objects using links, posture words and existing contacts. Mode scores use frequency, word evidence, object aspect ratio, proximity and a seated knee/foot term, with seeded Gumbel noise. Blend 86% toward the selected torso-normalized joints, mirroring when shoulder order changes.
- **Scale** estimates torso size from prop box area and the mode's typical log dimensions. Clip the relative estimate to 0.60–1.56, shrink it toward one with exponent 0.78 and check the frame margins. **Coupled** applies both changes. Transform about the previous hip midpoint for seats and mounts, an ankle for boards or a wrist for held objects. A fixed point preserves existing errors too.
- **Material** keeps the original skeleton. [learn.py](learn.py) samples diverse segmented training figures with keypoints and usable attribution. [actors.js](actors.js) selects one by mirrored joint distance, interaction group and seeded jitter. A 32 by 32 inverse warp interpolates 13 capped joint displacements. A second nearby candidate can shift the mean torso color. This reuses recognizable cutouts. It cannot synthesize a new person from scratch or guarantee the depicted wrist lands on the planned wrist.
- **Actors** is the primary combined model. **Context** adds a capped word-match bonus using agreement across each source's training captions and inverse document frequency. This was added after seeing repeated winter clothing in the previews. Treat this last comparison as exploratory.

![The 94 retained training cutouts](atlas.jpg)

[Original source records](actor_credits.json) give URLs, authors, COCO IDs and hashes in checkpoint order. COCO license codes 4 and 5 mean [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) and [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). Photo adaptations here include masking, resizing, quantization, deformation, color adjustment and compositing. They are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Keep the attribution JSON with exports. [anchors.json](anchors.json) and [words.json](words.json) are the human-readable parameters.

## Evaluation

[96 prompts](prompts.json), two fixed seeds each, 1024 × 1024. The [sampler](prompts.py) excluded earlier listed evaluation image IDs and normalized captions, as well as exact normalized COCO training captions. It selected 16 fresh validation captions each for seating, riding, boards and handheld interactions, then 16 without a category constraint. Another 16 authored challenges test broader coverage, including lettering, reflection, style and unusual objects. This set deliberately emphasizes people. Pretraining overlap for the reference is unknown.

The [reference](../reference.sh) is SANA-Sprint 1.6B at one step in BF16. Every method receives the same text and integer seed. The seed pairs are repetitions, not shared latent states. The external scorers see completed images only. Top 1 means OpenCLIP ViT-B/32 ranks the intended caption first among all 96. Aesthetic is a LAION linear score on the same features. Diversity measures mean cosine distance between the two seeds. Higher distance can reflect mistakes. No human votes were collected. The [blind ballot](blind.py) is available for review.

| Variant | Top 1 /192 | Interaction /128 | Random /32 | Open /32 | Aesthetic | Diversity | Both /128 | Aligned /128 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Previous | 62 | 40 | 13 | 9 | 6.244 | 0.073 | 59 | 43 |
| Pose | 57 | 35 | 13 | 9 | 6.235 | 0.073 | 58 | 42 |
| Scale | 63 | 41 | 13 | 9 | 6.236 | 0.077 | 63 | 45 |
| Coupled | 59 | 37 | 13 | 9 | 6.229 | 0.074 | 70 | 50 |
| Material | 61 | 39 | 14 | 8 | 6.016 | 0.113 | 75 | 59 |
| Actors | 52 | 31 | 13 | 8 | 5.999 | 0.116 | 83 | 63 |
| Context (exploratory) | 54 | 32 | 13 | 9 | 5.983 | 0.111 | 77 | 55 |
| SANA-Sprint | 181 | 117 | 32 | 32 | 6.766 | 0.098 | 116 | 103 |

Both and Aligned refer to the 128 interaction draws. An external Mask R-CNN ResNet-50 FPN v2 must find the person and requested prop at confidence 0.50 or higher. Aligned adds box overlap and a higher person center except for handheld props, which need overlap alone. This is a loose screen for spatial plausibility. The detector may favor photographs and can select the wrong person.

| Change relative to previous | Top 1, percentage points (95% interval) | Aligned, percentage points (95% interval) |
|:--|--:|--:|
| Pose | -2.6 (-6.8 to 1.0) | -0.8 (-7.0 to 4.7) |
| Scale | 0.5 (-3.1 to 4.2) | 1.6 (-3.9 to 7.0) |
| Coupled | -1.6 (-5.7 to 2.6) | 5.5 (-0.8 to 11.7) |
| Material | -0.5 (-6.3 to 5.2) | 12.5 (3.9 to 21.9) |
| Actors | -5.2 (-10.4 to -0.5) | 15.6 (6.3 to 25.0) |

Paired bootstrap with 10,000 draws over prompts, retaining both seeds together. Intervals are descriptive, with no correction for multiple comparisons. [report.json](report.json) includes group splits, detector threshold checks and paired differences.

The previous plan included both requested categories on 122/128 interaction draws. The new operator targeted the intended category on 120/128. Aligned detections increased for seating (3 to 11), riding (16 to 19) and held objects (11 to 20), with no change on boards (13 to 13). Appearance alone reached 59/128. The combined arm raised person detection from 101/128 to 128/128. This helps explain the higher overlap score without establishing improved contact or better images. For instance, in the first row of the sheet the combined version places a winter jacket in an office chair scene, while the prompt calls for a blue dress shirt and tie.

## Where the errors start

[Audit the geometry](audit.py) using the archived plans. The median largest joint displacement per targeted person was 82 pixels for pose alone, 48 for scale alone and 100 for both. With pose and scale combined the maximum change at the chosen anchor was below 0.000001 pixels for all 148 targeted people. Yet 53 of those anchors were already more than 10 pixels outside the target box. This measures the skeleton and the plan's bounding rectangle. A point inside that rectangle can still miss the actual visible surface. [Raw counts](audit.json).

[Measure the finite candidate set](ceiling.py) by asking if **any** variant got the caption right for that exact prompt and seed. This gives each heuristic draw the benefit of hindsight. It is an evaluation bound, never used by the generator.

| Eligible candidates | Top 1 /192 | Prompts hit with either seed /96 | Both top 1 and aligned on the same draw /128 |
|:--|--:|--:|--:|
| Previous | 62 | 40 | 15 |
| Previous plus all geometry variants | 73 | 44 | 22 |
| First six heuristic variants | 81 | 48 | 27 |
| All seven | 81 | 48 | 28 |
| SANA-Sprint alone | 181 | 94 | 94 |

Even perfect selection from these seven results leaves 111 of 192 caption matches unsolved. On the authored challenges no variant adds a single new match over the previous renderer (9/32, compared with 32/32 for SANA-Sprint). [Full breakdown](ceiling.json). This conclusion only applies to these candidates on this set. It says nothing about an upper limit on non-neural generation.

Inspect the first seed for prompts 80, 82 and 93 (zero-based). The planner turns a bicycle courier into a bicycle alone, omits both the painter and the ladder, and represents pears in a bowl with only a bowl. Changing a person's pose cannot repair any of those plans. The next test should measure missing concepts and relations before rendering and compare the same renderer on automatically inferred and independently supplied plans. Keep held-out scenes and end-to-end generation scores separate from any diagnostic with supplied plans.

## Reuse and novelty

Actors and the reference each had 192 distinct PNG hashes. But Actors used just 30 of 94 figures across 184 instances. Three sources account for 100 instances. In 10 of 28 multi-person draws, at least two people used the same source photo. Caption cues spread selection over 37 figures but increased within-scene duplication to 17/28 and identical figure lists across both seeds from 22/77 to 41/77 prompts with figures in both draws. Greater seed distance does not establish novelty.

The [nearest-image audit](similarity.py) checked every full render against 1,381 verified training photos in the foreground and material banks. Median / p95 / maximum CLIP similarity was 0.706 / 0.768 / 0.783 for Actors and 0.749 / 0.852 / 0.878 for the reference. For Actors the closest match was a named source in its object program 17/192 times. The gallery cannot audit SANA-Sprint’s unknown training corpus and covers only part of our training material. A full-scene similarity test can miss copied fragments. The known local reuse is stronger evidence than those global scores.

## Runtime and resources

Sequential, batch-one replays on the same RunPod host with a Threadripper PRO 5955WX and one RTX A4500 20 GiB. Each timed draw ends with PNG bytes in process memory. Chromium also returns the JSON program. Initial model loading, disk writes and evaluators are excluded. Each replay verified all 192 PNG hashes.

| Method | Mean ms | Median ms | p95 ms | Host GiB | CUDA GiB | Cost per 1,000 |
|:--|--:|--:|--:|--:|--:|--:|
| Actors, Chromium CPU | 129.2 | 130.7 | 165.1 | 1.39 | No CUDA | $0.0068 |
| SANA-Sprint, CUDA | 544.8 | 543.2 | 556.5 | 6.17 | 10.17 | $0.0288 |

The rental rate was $0.19/hour. Costs extrapolate continuously busy time on that host, without setup, fitting, benchmarking or storage. The CPU method does not require a GPU rental. Host memory is sampled total process-tree RSS for the browser run (shared pages may be counted twice) and the process high-water mark for the reference. CUDA is peak PyTorch allocation, excluding non-PyTorch overhead.

## Checks

All 192 control PNGs reproduced the unmodified binding studio. Both primary timed replays matched all archived hashes, and 84 offline browser checks matched the sampled images across modes. A clean build reproduced the reports and the first Actors PNG. The viewer bundles downsampled comparisons, traces and controls. Regenerate full-resolution files with the [instructions](reproduce.md). The reference requires a separate environment. Neither it nor the neural evaluators are in the offline generator.
