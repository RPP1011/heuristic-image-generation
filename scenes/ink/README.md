# 40 · What do the lines inside an object contribute?

**Keep the internal strokes.** With the same object, camera, palette and lighting, a 345-way classifier recognized 75 drawings with internal strokes, 48 with a heavier rim and 40 with a thin rim. This gain does not carry through reliably to caption matching. The scene model won 21 of 192 COCO retrieval queries against the prior model’s 15, then 16 of 96 on a broader test against 17. SANA-Sprint scored 169 and 89 respectively.

[Build the editor](reproduce.md) with `python build.py` and open **ink_study.html**. Compare **Solid drawing** and **Interior lines** with the same seed. The export records the original sketch index, paths, pose, orientation and contact displacement. The Compare tab includes both seeds and all 96 COCO prompts.

![Fixed COCO examples at indices 0, 16, 24, 32 and 72](scenes.jpg)

## The operation

The [fit](fit.py) processes 192 Google Quick, Draw! records per class. For each suitable drawing it constructs a low-resolution density map, counts connected components and enclosed regions, and scores similarity to nearby drawings of the same class. It penalizes similarity to other class averages and excessive fragmentation. A diversity penalty selects four examples per class. The stored 1,380 programs contain normalized pen paths. They retain the source drawings' geometry, including their mistakes.

The [renderer](ink.js) reuses the [contact engine](../grip/) for the pose, first object match and joint. For supported categories it replaces the visible object mask with a complete pen drawing from another dataset. It places the drawing at the pose's object box and moves the nearest segment to the selected joint. The seed picks a drawing. The renderer fills enclosed areas and can reveal the internal lines. The rotation variant aligns the principal axes of elongated drawings and masks, favoring the end with less pen mass near the hand. Scene also adds up to three other matched objects, using nearby training boxes when available and fixed margins otherwise. Outside the interaction grammar it substitutes detailed drawings for eligible sketch programs. Aliases, geometry thresholds and margins are hand-designed. No neural components run in this pipeline.

## Isolated objects

![Fixed examples by category with six interaction classes and six regularly spaced indices](parts.jpg)

One exemplar per category was chosen by hashing the category name. OpenCLIP ranked the 345 category labels for each 1024 × 1024 image. This is a controlled test with known object identity and no parser. The initial flat variant also thins the outer ink. A [post hoc rim control](border.py) preserves ink within approximately one pen width of the exterior to reduce that confound.

| Enclosed regions at fitting resolution | Classes | Thin rim | Heavier rim | Full strokes |
|---|---:|---:|---:|---:|
| None | 20 | 3 | 2 | 2 |
| One | 62 | 13 | 15 | 16 |
| Two or more | 263 | 24 | 31 | 57 |
| All | 345 | 40 | 48 | 75 |

Full strokes won 29 and lost two compared with the heavier rim, a gain of 7.8 percentage points (95% paired category bootstrap +4.9 to +11.0). Nearly all the net gain came from multi-region drawings. The bicycle moved from rank 39 to 1 against the thin rim. The racket improved from 298 to 186, still a failure. These estimates describe this particular exemplar sample. [Isolated records](isolated.json) · [Rim records](border.json) · [Recompute](paired.py)

## Caption benchmarks

All generators received identical prompts and numeric seeds, two per prompt, with no reranking. Each output is 1024 × 1024. Caption retrieval ranks the true caption against all captions in that suite using OpenCLIP ViT-B/32. Alignment is mean matched cosine. The aesthetic proxy is a LAION linear head, and seed distance is one minus the cosine between the two images' embeddings. The scorers run separately after generation. No human judgments are claimed.

### COCO val2017

The [manifest](prompts.json) excludes the previous 160 COCO test images. It contains eight captions for each of six interaction categories, 24 more mentioning people and 24 unfiltered. The prop test chooses among six labels on the first 96 images. Contact uses joint proximity in the heuristic trace and cannot be applied to SANA. It checks wrists except for ankles on skateboards and hips on benches. A pass means within ten units on a 210-unit person scale, using the raw pen segments or prior mask boundary. Caption mentions do not guarantee physical touch. The metric misses occlusion and gripping the wrong end.

| Method | Prop /96 | Contact /96 | Caption /192 | Alignment | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|
| Previous contact | 43 | 78 | 15 | .216 | 4.42 | .093 |
| Solid drawing | 43 | 79 | 14 | .219 | 4.45 | .094 |
| Interior lines | 50 | 79 | 16 | .223 | 4.48 | .093 |
| Aligned drawing | 47 | 79 | 15 | .222 | 4.48 | .093 |
| Scene | 53 | 81 | 21 | .226 | 4.54 | .094 |
| SANA-Sprint 1.6B, one step | 89 | — | 169 | .318 | 6.70 | .103 |

Revealing internal lines improved prop recognition by 7.3 points (95% interval +2.1 to +12.5). Rotation lost three correct labels. Scene included the target in all 96 programs, up from 84, but only 48 passed both contact and prop recognition. On tennis images all 16 contained the racket, one had a vertex cropped, and only one was recognized. The second example above shows the person in front of the racket head. The new model’s caption retrieval gain against the prior model was +3.1 points (−1.6 to +7.8). On the 48 unfiltered renders both models retrieved eight captions. [Scores and intervals](report.json) · [Contact audit](geometry.json) · [Cropping check](framing.py)

### Independent PartiPrompts sample

Four prompts in each of 12 categories, sampled after implementing the engine, test a wider range of requests. There are 48 captions here, so the retrieval problem differs from the COCO test. The [saved rows](broad.json) identify the public [source prompts](https://github.com/google-research/parti) by zero-based data row and include image hashes.

| Method | Caption /96 | Alignment | Aesthetic | Seed distance | Unique PNGs |
|---|---:|---:|---:|---:|---:|
| Previous contact | 17 | .209 | 3.83 | .069 | 91 |
| Scene | 16 | .209 | 3.92 | .080 | 88 |
| SANA-Sprint | 89 | .325 | 6.52 | .102 | 96 |

![First prompt and first seed per category](broad.jpg)

The change in caption retrieval was −1.0 points (−8.3 to +5.2). A [post hoc object audit](coverage.py) lists required nouns and accepted synonyms for 38 concrete prompts. In both models 22 of 76 renders contained none of the checked nouns, 20 contained some, and 34 contained all. Scene retrieved only eight captions even among those 34. This audit uses labels only. The tree and ladder example shows why object presence is insufficient. The ladder stands beside the tree and does not lean against it. Six renders had empty object lists on the full subset. These results favor learning joint layouts and action relationships before adding additional surface styles.

All caption intervals use 10,000 paired bootstrap replicates, resampling prompts within strata while keeping seeds together. They are exploratory. Encoder scores cannot replace blinded inspection, and the reference may have encountered public benchmarks during training.

## Reuse and cost

The scene model produced 187 distinct COCO PNGs against 192 for SANA. Median 32 × 32 RGB RMS distances were .154 versus .226 between seeds and .164 versus .202 to the closest other prompt. Four Scene outputs had another prompt within .01, including empty scenes. Distinct images are not evidence of novel shapes. The engine explicitly reuses sketches and annotated poses.

| Warm batch-one COCO replay | Mean ms | Median ms | p95 ms | USD per 1,000 |
|---|---:|---:|---:|---:|
| [Scene](export_ms.json) | 233 | 217 | 336 | .0175 |
| [SANA-Sprint](reference_ms.json) | 443 | 441 | 449 | .0332 |

Sequential replays on one AMD EPYC 7663 host with an RTX 3090 Ti matched all 192 PNG hashes per system. Chromium includes CPU rendering, PNG export and transfer to Python. The reference uses BF16, CUDA synchronization and an in-memory PNG encode. Summed worker and browser RSS peaked at about 1.05 GiB, with possible shared-page double counting. The reference peaked at 6.32 GiB process RSS and 10.17 GiB allocated GPU memory. Cost is projected from mean warm latency and the whole host rate of $0.27/hour, excluding setup, evaluations, storage and idle time. The two original reference exports overlapped. Only the separate main replays are used for timing.

The [COCO annotations](https://cocodataset.org/#termsofuse) and [Google Quick, Draw! sketches](https://github.com/googlecreativelab/quickdraw-dataset) are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) through normalization, selection, fitting, alignment and recoloring. [Reproduction instructions](reproduce.md) include all three evaluations and the optional blinded review.
