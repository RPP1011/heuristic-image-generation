# 41 · Learning relative placement from captions and boxes

**The inverse rule repairs a missing direction. Object identity is still weak.** On 48 same-seed reversal trials, sharing evidence between inverse phrases raised successful two-way placement from 24 to 48 when the evaluator knew the two possible nouns. The previous renderer also scored 48. When the evaluator had to recognize each object among all 48 nouns, the composed model passed nine trials, behind the previous renderer's 13 and SANA-Sprint's 19. No general parity claim is supported.

[Download the offline editor](syntax_studio.zip) and open the HTML inside. The default prompt connects three objects. Change *above* to *below* or drag the layout slider. Inspect the trace for the chosen drawing, matched words, sample counts, displacement and final position. [Reproduce the tests](reproduce.md) for the complete 96-prompt gallery and programmatic rendering.

![First two matched direction pairs and the first COCO relation caption](scenes.jpg)

## Learning the constraints

[fit.py](fit.py) uses only COCO train2017 captions and instance annotations. It finds consecutive named categories linked by a phrase, selects the largest eligible box of each category and deduplicates repeated image, phrase and category triples. There were **115,907 observations from 60,864 images**. Each observation records horizontal and vertical center displacement relative to the mean box extent along that axis, plus the log ratio of the longest sides. The [checkpoint](layout.json) stores medians, median absolute offsets and sign frequencies. It includes 725 ordered category pairs with at least ten observations.

The vocabulary, aliases, four inverse phrase pairs, minimum support and collision rules are hand-designed. Training determines the offsets, signs and size estimates. For example, 216 instances of *above* had a median vertical offset of −1.01, versus +0.97 for 119 instances of *below*. There were six observations of *left of* and three of *right of*. The direct estimator needs five examples, so it dropped *right of*. After seeing these training counts, I added an inverse estimator. It exchanges the two noun roles and negates the measured offsets and log ratio. Pooling gave *right of* nine observations and a median horizontal offset of +0.72. The small sample limits confidence.

[syntax.js](syntax.js) matches up to five nouns, connects adjacent mentions and can reuse the earlier subject for a coordinated predicate. It chooses fixed source drawings from [the previous library](../ink/), solves for positions and packs the result into the frame. A seeded sign sample handles relationships that occur in either direction. Pair sizes are damped and bounded, then the solver alternates between restoring offsets and separating overlapping objects. The solver is poorly suited to containment, depth and deliberate overlap. It falls back to the previous renderer on people, single objects and missing links.

| Mode | Information used |
|---|---|
| Previous scene | Prior engine, including its existing spatial rules and drawing selection |
| Fixed order | New noun spans and colors in a horizontal row |
| Object prior | Category geometry, ignoring the phrase |
| Direct fit | Phrase geometry when sufficiently supported, otherwise the object prior |
| Composed | Same solver, pooling evidence from declared inverse phrases |

The last four modes use identical paths, source IDs and colors for active layouts. The analysis checks this equality, verifies that opposite prompts keep the same drawings, and verifies byte-identical outputs under direction swaps for the two phrase-blind controls. All neural models run separately as reference or evaluation only.

## What actually moved?

The controlled set has 24 object pairs, 12 per axis. Each pair is rendered in opposite directions at each of two shared seeds. Red and blue assignments are counterbalanced. Both directions must pass for a trial to count. These prompts deliberately use supported nouns and simple phrasing. They are diagnostic, with a separate natural-language evaluation below.

| Both directions, out of 48 | Choose between two nouns | Identify both among 48 | Two nouns + color | Among 48 + color |
|---|---:|---:|---:|---:|
| Previous scene | 48 | 13 | 16 | 3 |
| Fixed order | 0 | 0 | 0 | 0 |
| Object prior | 0 | 0 | 0 | 0 |
| Direct fit | 24 | 2 | 18 | 2 |
| Composed | 48 | 9 | 37 | 7 |
| SANA-Sprint | 33 | 19 | 3 | 3 |

The [scorer](score.py) splits the actual pixels at the midpoint along the requested axis and pads the two halves to square. OpenCLIP ViT-B/32 compares the two possible noun assignments, or independently ranks all 48 noun labels on each half. The former can succeed by recognizing only one object. The latter penalizes small objects and subjects that cross the midpoint. The previous engine already handled the simple direction words. Improved color scores versus that baseline cannot be attributed to layout alone, since the underlying drawing and color selection changed.

**Color is a fragile proxy.** The original check requires both colors to be strong enough and in the right order, with a centroid separation exceeding 12% of the canvas. The composed model gained 19 horizontal successes over the direct fit, with vertical successes unchanged at 18. The combined gain was 39.6 percentage points (paired 95% bootstrap interval +29.2 to +47.9). This threshold favors saturated, flat colors. It rejected many reference images where people can still see the color.

| Post hoc color sensitivity, both objects identified among 48 | Composed | SANA-Sprint |
|---|---:|---:|
| Looser test | 9 | 16 |
| Original test | 7 | 3 |
| Tighter test | 0 | 0 |

The screen changes the channel dominance cutoff, minimum image-averaged excess and spatial separation together. The values are (.05, .0005, .06), (.15, .0015, .12) and (.25, .003, .18). [Threshold results](sensitivity.json) cover every method. **The ranking changes under plausible thresholds**, so the relative color result should not be used as a quality win.

## Broader evaluation

All methods use identical text, numeric seeds and 1024 × 1024 output resolution. There is no reranking. Caption retrieval ranks the true caption among 96 for the main suite and among 48 for the separate PartiPrompts sample. The main suite includes the controlled opposites, 24 relation-bearing COCO validation captions with two supported categories and 24 unfiltered validation captions. Selection excluded every validation image used in the preceding COCO studies in this series. The [manifest](prompts.json) gives the exact split. The independent sample draws four new prompts from each of 12 [PartiPrompts](https://github.com/google-research/parti) categories and excludes the prior study's rows.

| Method | Controlled /96 | COCO relations /48 | Unfiltered /48 | PartiPrompts /96 |
|---|---:|---:|---:|---:|
| Previous scene | 33 | 5 | 5 | 23 |
| Fixed order | 28 | 4 | 4 | — |
| Object prior | 28 | 4 | 4 | — |
| Direct fit | 31 | 4 | 4 | — |
| Composed | 29 | 4 | 4 | 25 |
| SANA-Sprint 1.6B, one step | 43 | 46 | 47 | 91 |

The new layout path activated on 96 controlled, 40 relation and eight unfiltered images. Only 18 of 96 PartiPrompts images changed, and eight were empty in both heuristic runs. On the main suite the change in retrieval versus the previous engine was −3.1 points (95% interval −8.3 to +2.1). Intervals use 10,000 paired bootstrap resamples within strata, keeping both seeds and each direction pair together. Whole-image CLIP often missed direction changes even when the two halves clearly exchanged places. No human ballots have been collected.

![First example per category on a separate PartiPrompts sample](broad.jpg)

A frog and a banana switch sides, but the frog in the first example looks like a bird. In the last COCO row a cat sits over a laptop and a keyboard, missing the requested contact. The next development priority is to improve identity and visible appearance while preserving the ability to move a fixed subject. The solver cannot create objects absent from its sketch vocabulary.

## Quality, diversity, novelty and cost

| Main suite | CLIP cosine | Aesthetic proxy | Seed distance | Unique PNGs /192 |
|---|---:|---:|---:|---:|
| Previous scene | .251 | 4.08 | .091 | 179 |
| Composed | .252 | 4.32 | .101 | 188 |
| SANA-Sprint | .346 | 6.49 | .084 | 192 |

Aesthetic scores use the LAION linear head. Seed distance is one minus cosine similarity between image embeddings. Median 32 × 32 RGB RMS distance between seeds was .149 for Composed and .225 for SANA. Median distance to the nearest other prompt was .163 and .211. No cross-prompt neighbor was closer than .01 for either. Reused sketch geometry and duplicated prompts with direction changes limit interpretation. Diversity and distinct file hashes do not establish novel shapes or rule out training-set memorization.

| Sequential warm replay | Mean ms | Median ms | p95 ms | Estimated USD per 1,000 |
|---|---:|---:|---:|---:|
| [Composed](export_ms.json) | 300 | 294 | 361 | .023 |
| [SANA-Sprint](reference_ms.json) | 577 | 578 | 591 | .045 |

Both replays reproduced all 192 PNG hashes on the same AMD EPYC 7702 host with an RTX 4000 Ada GPU at $0.28/hour. Chromium uses CPU rendering with PNG export and transfer to Python. The BF16 reference synchronizes CUDA and encodes PNG in memory. Peak heuristic worker and browser RSS was .73 GiB summed across processes, which can double-count pages. Reference process peak RSS was 5.99 GiB with 10.17 GiB peak GPU allocation. Cost assumes continuous batch-one inference on this host and excludes setup, evaluation, storage and idle time. The separate PartiPrompts run is excluded from timing.

[Full report](report.json) · [PartiPrompts records](broad.json) · [Pixel distances](pixels.json) · [Reproduction instructions](reproduce.md)

[COCO annotations](https://cocodataset.org/#termsofuse) and [Google Quick, Draw! sketches](https://github.com/googlecreativelab/quickdraw-dataset) are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) through normalization, fitting, selection, layout, alignment and recoloring.
