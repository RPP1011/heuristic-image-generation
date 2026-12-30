# What does the planner learn from captions?

The previous parser gave up on 533 of 4,998 captions. A sparse word model reduced that to 141. Inferring likely objects raised agreement with the source photos, but the extra objects sometimes obscured the request. For example, the model put a sink and an oven in a scene about a cup to the left of a bottle.

**The planner already got the requested direction right in all 64 controlled scene plans.** An external detector confirmed both subjects in the correct order in only 24 original images, 26 with the new evidence and layout, and 44 with one-step SANA-Sprint. The main measured failure was a missing detection. A blurry object, an occluded object and a detector error can all give that result.

![First-seed reversals and one natural caption. The new layout grounds both animals, but their shapes are still difficult to recognize.](composition.jpg)

## Try it

From the repository root, using Python 3.10 or later, run

```sh
cd scenes/grounding
python build.py
```

Open `ground_studio.html` offline. Try **A cup to the left of a bottle on a kitchen counter.** Switch between **All evidence + layout** and **Selective additions**. Look at the class scores and inferred nouns. Toggle **Compare object boxes** to see the original and adjusted bounds without changing the exported PNG. The JSON program records source credits, feature contributions, relations, layout and shape choices. The comparison edition `ground_study.html` includes all 768 previews.

For command-line use after building, run

```sh
python -m pip install playwright==1.66.1
python -m playwright install chromium
python sample.py 'A cat to the left of a dog on a grassy lawn.' --seed 957867265 --out cat.png
```

The studio and CLI default to selective additions to keep inferred objects from displacing explicitly requested pairs. All modes are available. [Full reproduction guide](reproduce.md) · [Frozen prompts](prompts.json) · [Render scores](report.json) · [Validation](validation_report.json) · [Additional checks](checks.json)

## Two separate interventions

**Caption evidence.** We [fit](fit.py) 80 independent logistic regressions on 327,234 COCO training captions using binary word and adjacent word-pair indicators. A separate 27,627 training captions from different image IDs set a global score cutoff by micro-F1. The [model](evidence.json) retains the 480 largest absolute weights per class, quantized to hundredths. The score for a class is its intercept plus the matching weights. It predicts the presence of a category in the associated image. The author may have omitted that category from the text.

The [planner](ground.js) keeps the explicit parse, filters some adjacent aliases and weak compound modifiers, and proposes up to two additional categories. The [relation parser](../relations/planner.js) can prefer the connector ending nearest the next noun, breaking ties by length. This resolves “standing in line beside a food truck” to “beside”. Selective mode allows at most one inferred class, requires stronger evidence when one subject is explicit, and prevents additions once two subjects are present. This stricter mode was introduced after inspecting the broader variant. It is exploratory.

**Layout.** The previous solver placed boxes before fitting foreground aspect ratios. The new pass uses the actual fitted sizes, moderates size disparities, aligns horizontal groups on a common baseline and arranges vertical groups in a column. A pair sharing a support can sit on the same object. Existing contacts, containers and complex constraints stay with the previous solver. Position and scale changes propagate to figure joints. This is a heuristic layout pass. The learned parts are the word scores and the inherited models.

The five variants use the same [texture assembly](../quilt), procedural settings and articulated figures. Matched objects share their view, donor IDs, deformation coefficients and reflection. Each foreground still depends on registered pixels from training photos. No neural model runs in generation.

## Object selection on 4,998 validation images

For each validation image we chose the lowest-ID caption left after excluding exact normalized training-caption matches. Two images had no eligible caption. [Validation](validate.js) compares the unique proposed classes with all non-crowd annotated categories in the photo. Counts and positions do not enter this metric.

| Selection method | Precision | Recall | Micro-F1 | Empty predictions |
|---|---:|---:|---:|---:|
| Previous parser | 91.4% | 42.6% | 58.1% | 533 |
| Linear scores alone | 83.2% | 57.6% | 68.1% | 150 |
| Parser with broad additions | 84.6% | 54.7% | 66.5% | 141 |
| Parser with selective additions | 90.5% | 47.4% | 62.2% | 141 |

Broad additions gained 8.38 percentage points of F1 over the previous parser (95% paired bootstrap interval 7.86 to 8.91). Selective additions gained 4.12 points (3.78 to 4.47). The bootstrap resamples 4,998 image IDs 5,000 times. The linear-only diagnostic predicts labels without roles or multiplicity. It cannot directly replace the scene parser. [Individual predictions and labels](objects.json.gz) are included.

## What appeared in rendered images?

The rendering study pairs 16 descriptions with their opposite directions, eight horizontal and eight vertical. It adds 32 random COCO validation captions from distinct images. The 64 prompts have no exact normalized matches in the COCO training captions or the preceding eight prompt sets. The validation analyses can share images. We cannot establish the reference model's training overlap. Both directions of each pair use the same two seeds. Every method renders once per text and seed at 1024 × 1024 without candidate selection.

| Method | Correct /64 | Reversed | Missing | Both directions /32 | Natural caption /64 | All captions /128 | Aesthetic | Seed distance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous | 24 | 1 | 39 | 10 | 28 | 53 | 5.63 | .092 |
| Broad evidence only | 23 | 1 | 40 | 9 | 25 | 48 | 5.57 | .092 |
| Layout only | 25 | 2 | 37 | 10 | 28 | 58 | 5.66 | .093 |
| Broad evidence + layout | 26 | 2 | 36 | 10 | 28 | 54 | 5.62 | .089 |
| Selective + layout | 25 | 2 | 37 | 10 | 25 | 55 | 5.63 | .096 |
| SANA-Sprint | 44 | 7 | 13 | 17 | 60 | 94 | 6.68 | .081 |

- [Object detection](../forms/detect.py) uses Faster R-CNN ResNet-50 FPN v2. We check the centers of the highest-confidence boxes for the two requested categories at confidence ≥ .5. “Both directions” requires success on both reversals for the same seed. Missing means at least one class fell below threshold. At thresholds .3, .5 and .7 the selective variant scored 32, 25 and 19. SANA scored 47, 44 and 40.
- The combined planner's gain in correct ordering over the original was 3.1 percentage points (95% interval −4.7 to +12.5). This is inconclusive. The [analysis](analyze.py) resamples noun pairs with both directions and both seeds together 10,000 times. Natural-caption intervals resample prompts with both seeds together.
- [Caption retrieval](../relations/score.py) ranks all 64 texts using CLIP ViT-B/32. A correct order may still receive the wrong caption rank. The aesthetic proxy is a LAION linear predictor. Seed distance averages one minus CLIP cosine between each prompt's two draws. All methods produced 128 distinct hashes. Selection with the scale blend still used just 246 unique donor annotations over 576 donor uses. This does not establish originality or human preference.
- On natural prompts, agreement between detected categories and original photo annotations rose from .430 micro-F1 for the previous parser to .509 with broad evidence and layout. SANA scored .563. This can reward plausible guesses about unmentioned objects. Natural caption retrieval stayed at 28/64 with broad evidence and layout. The bathroom example shows the selective planner adding a sink where the text asked for a tub. Neither measurement alone captures that mistake.

## Time and resources

Sequential replays on one AMD EPYC 7443 host with an RTX 2000 Ada 16 GB measured prompt and seed through PNG bytes in Python. Every replay matched all 128 archived hashes for its method. The browser also returns a scene program via Playwright. SANA uses one bfloat16 step and PIL compression level one. Both timings exclude setup, disk writes and evaluation.

| Method | Median | p95 | Host memory | CUDA allocation |
|---|---:|---:|---:|---:|
| Selective + layout | 137.7 ms | 172.5 ms | 1,287 MB | No CUDA requests |
| SANA-Sprint 1.6B | 928.7 ms | 941.6 ms | 6,738 MB | 10,920 MB |

Memory comes from the benchmark batch. The browser figure sums sampled process-tree RSS and can count shared pages twice. SANA reports process high-water RSS and peak allocated CUDA memory. The rental at $0.24/hour cost about $0.09 before fees, including fitting and scoring.

[COCO](https://cocodataset.org/#download) supplied captions, annotations and licensed foregrounds. [Visual Genome](https://visualgenome.org/) supplied inherited layout data. Original photos have CC BY 2.0 or CC BY-SA 2.0 licenses. Retain the program credits with exported images. Foreground adaptations are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
