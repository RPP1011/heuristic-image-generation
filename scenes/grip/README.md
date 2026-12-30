# 39 · Learning where people touch objects

**Keep the articulated figure and the contact operation.** On the same 96 targeted renders, moving a prop toward its learned joint improved geometric contact from 34 to 76. Recognition of the requested prop barely moved. Replacing the articulated person with a fitted silhouette reduced prop recognition by 11 images. Even the best heuristic here matched only 19 of 192 outputs to their own caption, against 162 for one-step SANA-Sprint.

![First seeds for prompts 0, 8, 16, 24 and 40, with six renderers per row](scenes.jpg)

[Build the offline editor and comparison gallery](reproduce.md) with `python build.py`. Open **grip_study.html** and choose **Contact**. Change contact strength and inspect the displacement and source IDs in the trace. The default fitted silhouette is the original experimental candidate, retained for reproducibility. The gallery shows all prompts and both seeds.

## Controlled comparison

The test uses 96 new COCO val2017 images and captions, two fixed seeds each, 1024 × 1024 PNGs, no reranking. There are eight captions for each of umbrellas, bats, rackets, skateboards, bicycles and benches, another 24 with a person cue and 24 unfiltered captions. Targeted captions require the words and the annotated categories. Some describe people near objects without touching them. This interaction-heavy sample cannot establish broad parity.

| Renderer | Contact /96 | Prop /96 | Both /96 | Caption /192 | CLIP cosine | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous pose | 14 | 47 | 14 | 18 | .214 | 4.43 | .086 |
| Box placement | 34 | 53 | 26 | 19 | .212 | 4.52 | .099 |
| Contact | 76 | 52 | 50 | 19 | .210 | 4.53 | .098 |
| Fitted silhouette | 76 | 41 | 39 | 14 | .201 | 4.30 | .099 |
| Same source diagnostic | 36 | 42 | 17 | 16 | .205 | 4.35 | .091 |
| SANA-Sprint 1.6B | — | 95 | — | 162 | .314 | 6.69 | .097 |

Box placement and Contact share the same pose, camera and donor prop. Only the translation changes. Fitted silhouette then replaces the actor's drawing while preserving the positioned prop. Same source uses both outlines from one training image in their original alignment. Its purpose is to expose problems that persist even without mixing donors.

**Contact** requires the requested object and a wrist within ten normalized units of its outline, using an ankle for skateboards and a hip for benches. Missing targets count as failures. Requiring all three groups on bicycles reduces Contact's total to 71. These checks use the internal geometry, so there is no corresponding measurement for SANA. They do not establish a physically credible interaction.

**Prop** measures OpenCLIP ViT-B/32 top choice among six “a person with a …” labels. **Caption** tests retrieval among all 96 captions using the same encoder. Contact retrieved 8/96 targeted images, 3/48 other people images and 8/48 unfiltered images, against 74, 46 and 42. The aesthetic score uses a LAION linear head. These scores reflect model preferences. The [blinded review tool](blind.py) has no human ballots yet.

**Paired effects.** Contact improved geometric success by 43.8 percentage points over box placement (95% interval +33.3 to +54.2). The change in prop recognition was −1.0 points (−7.3 to +4.2). Joint success and prop recognition together rose by 25.0 points (+17.7 to +32.3). Silhouettes then reduced prop recognition by 11.5 points (−20.8 to −3.1). The bootstrap uses 10,000 prompt resamples, keeping seeds together and preserving the six category strata. These are exploratory intervals.

## Diversity, reuse and cost

Seed distance is one minus cosine between the two CLIP image embeddings. Similar means hide differences. Median 32 × 32 RGB RMS distance between seeds was .136 for Contact and .229 for SANA. Nearest images from a different prompt had median distances .143 and .207. Contact produced 190 distinct PNG hashes against 192. The new path activated for 130 images with 119 distinct actor–donor pairs from 83 actors and 118 prop donors. Each pair crosses training images. Outlines themselves are reused. Neither unique hashes nor new pairings demonstrate novel anatomy or exclude similarity to the training corpus.

| Batch one after loading | Mean ms | Median ms | p95 ms | Estimated USD / 1,000 |
|---|---:|---:|---:|---:|
| [Contact](contact_ms.json), supplementary | 277 | 270 | 349 | .017 |
| [Fitted silhouette](export_ms.json) | 280 | 273 | 368 | .017 |
| [SANA-Sprint](reference_ms.json), one BF16 step | 481 | 479 | 489 | .029 |

All three timed replays reproduced their respective 192 original PNG hashes. The main two were timed sequentially on the same AMD EPYC 7402P and RTX 3090 host. The additional Contact run partially overlapped CPU pixel analysis. Chromium includes rendering, PNG export and transfer to Python. SANA uses CUDA synchronization and an in-memory PNG encode. The measured silhouette worker peaked at about 0.95 GiB summed process RSS including browser children, which can double count shared pages. Reference process peak RSS was 6.16 GiB with 10.17 GiB peak GPU allocation. The cost projection multiplies mean time by the entire host rate of $0.22/hour. It excludes setup, scoring, storage and idle time. This measures these implementations on one machine.

## What the engine learned

The fit reads COCO train2017 annotations, with no photos. It matches [2,400 existing poses](../clay/poses.json) to visible contours and recovers 3,634 nearby prop outlines. Each prop category learns three scores. For each example, compute the shortest distance from either wrist to the prop boundary in a frame where the person's longer box side spans 210 units. Repeat for ankles and hips. Average exp(−distance / 13) across examples for each group, then choose the group with the highest score. [Rules and sample sizes](rules.json) remain editable. The assumed joint families, kernel and projection onto the contour are human choices.

At inference a person cue and the first recognized prop activate this path. Caption tags weighted by inverse frequency rank the poses associated with that prop. A seed picks from at most 12 scoring at least 82% of the maximum. A second selection chooses a prop outline from a different image among up to four close aspect matches. Scale and translate it into the source pose's prop box, then move it toward the nearest point of the selected joint group. The trace exposes both source image IDs, the shortlist, learned scores, matched point and translation. Lighting, palette and clothes are procedural. Prompts outside this grammar fall back to the previous engine.

### Where the contact rule transfers

A [post hoc check](links.json) on 286 nearby person–prop pairs in 258 other COCO validation images excluded this study and both earlier COCO studies. It used the largest qualifying person and the largest nearby instance per class. The learned group was closest in **217/286**, against 164 for always selecting wrists and 215 for choosing by median distance. Only 117/286 were within ten units of the learned group. Every improvement over the wrist baseline came from skateboards. On benches, wrists won 19 times and hips 17 out of 48. Nearest visible boundary is a weak proxy for sitting.

### Visible failures

In the first umbrella example the fitted body has no visible head. Visible masks can omit obscured parts, so separating and recombining them leaves gaps. A hand can touch the canopy or the blade of a bat and earn full contact credit. In caption 16 the engine attaches a ball and drops the racket. In caption 46 it reads “orange pants” as a fruit. First-match routing picks another prop on six of 48 targeted prompts. Backgrounds, crowds, patterns, identity and actions remain poorly represented.

The next test should keep the articulated body, recover complete props with internal structure, and measure *which part* touches the hand or foot. A handle and a rim must earn different scores. Use fresh prompts for any updated renderer.

## Data and attribution

The [COCO](https://cocodataset.org/#termsofuse) annotations and [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) sketches are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Transformations include contour simplification, alignment, fitting and recoloring. See [prompt IDs and seeds](prompts.json), the [measurement report](report.json), [geometry](geometry.json) and [reproduction guide](reproduce.md). SANA-Sprint is a separate reference. The neural image and text encoders and aesthetic head run only after generation. No reference image, embedding or score enters the heuristic renderer.
