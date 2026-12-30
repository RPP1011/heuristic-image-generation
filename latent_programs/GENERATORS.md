# Can a short program generate a rule it has never seen?

**Yes, for a narrow class of visual rules.** Combining rules reduced prediction error on unseen neighborhoods. The biggest benefit was the probability assigned to the correct answer. The change in first-choice accuracy was small. The experiment keeps the visual vocabulary fixed and learns which operations to compose.

## Try a missing rule

Run `python build.py` in this directory with NumPy and Pillow, then open `rule_explorer.html`. Change the three input tiles. Select any branch of the expression to see its vote. Export a concrete rule as JSON. The page embeds the fitted parameters, and the separate validation outcomes are only used for comparison.

The four cells are arranged as follows. Each is a family of 4 × 4 patterns.

| Left | Right |
|---|---|
| A | B |
| C | D to predict |

For example, the training search never saw the row for **A = F6, B = F6, C = F9**. Averaging the AB, AC and BC rules favored F2. The generated rule favored F9. Among 1,233 matching groups on validation photos, F9 occurred 508 times and F2 occurred 86 times. Its 22.6% probability for F9 was still too low compared with the observed 41.2%.

For **F0, F2, F1**, the generated rule favored F2, which occurred 233 times in 1,314 groups. The pair average favored F0, which occurred 294 times. These two examples were chosen after evaluation to illustrate successes and failures.

## What was discovered

The initial language has seven leaves. One represents the family frequencies without input. Three use one neighbor each and three use pairs. Each leaf produces a distribution over 16 possible families. No leaf can use all three inputs.

The search keeps the eight best distinct candidates from each round. It pairs these candidates with previous expressions, including other learned generators, and reuses the survivors as building blocks. It ranks each expression by development log loss plus 0.00035 bits per operator. There are at most nine operators in any expression. The language provides four operations, applied to vectors and normalized where necessary.

| Operation | Effect |
|---|---|
| average(P, Q) | Arithmetic mean of two votes |
| consensus(P, Q) | Geometric mean, favoring agreement |
| join(P, Q) | Multiply votes and divide by the common input distribution, or the prior if there is no available common leaf |
| contrast(P, Q) | Multiply P by the square root of P divided by Q |

The search selected BC alone through round one. Round two discovered a reusable expression, **R**. Round three used R as an input to a larger generator. Round four retained that program.

```text
R = consensus(join(AB, C), BC)
S = consensus(contrast(BC, C), join(AC, B))
generator = average(S, R)
```

The expression works on arbitrary bindings. Fix A to generate 256 rules, then bind B to narrow the set to 16. Binding C produces a single executable conditional distribution. This is bounded recursive program synthesis. The operators, coordinate ordering and family vocabulary are supplied. The system discovers a composition of these operations. It does not invent the operators or infer a unique physical cause.

```python
from rule_program import Generator

g = Generator(radius=1)
rules_for_6 = dict(g.emit(A=6))
rules_for_66 = dict(g.emit(A=6, B=6))
print(g.explain(6, 6, 9))
```

```sh
python rule_program.py --A 6 --B 6 --C 9 --trace
python rule_program.py --A 6 --B 6 --radius 2 > rules.jsonl
```

`g.complete(code, row, col)` returns a new image program and a trace. The coordinates specify an aligned upper-left corner in the 32 × 32 grid. A, B and C must have nonzero gain. Only D's pattern ID changes, to a representative of the predicted family. If D's gain is zero the change is invisible. The original single-ID repair and text sampler are unchanged.

## Primary experiment

Use the [previous COCO training counts](run/groups.npz). Shuffle the 4,096 ordered input triples with seed 1047. Reserve the same 1,024 triples at every scale, including all 16 possible answers for each. Fit simple tables on 2,304 other triples, smoothing each row with 32 prior observations. Rank expressions on the remaining 768. Refit the selected program's leaves on the 3,072 non-reserved triples. Learn the expression at spacing one and reuse it at spacings two and four with scale-specific leaf counts.

The frozen vocabulary was learned on COCO training images before masking. The rule search never sees the hidden rows. It can see other arrangements and individual families. This tests missing conditional rules, not new visual categories. The test changes all hidden counts and checks the same tree and weights are recovered.

The validation images are the 4,952 photos in the separate validation split of [detection-datasets/coco](https://huggingface.co/datasets/detection-datasets/coco) at revision `cf0b22332314a937e9dc8a1957b21725430bb41d`. Only RGB and image IDs are loaded. Use the same aligned groups as the [composition experiment](COMPOSITIONS.md), keeping four active cells. The test is now 16-way bottom-right family prediction. The prior 256-way ID results are on a different task.

| Adjacent groups, 235,294 observations | Top choice correct | Bits per answer ↓ |
|---|---:|---:|
| Prior | 15.84% | 3.610 |
| Pair average | 29.53% | 3.307 |
| Hand-written product of pair votes with overlap correction | 28.89% | 3.296 |
| BC alone | 29.46% | 3.295 |
| Round two, R | **29.98%** | **3.275** |
| Development winner, average(S, R) | 29.81% | 3.279 |
| Reference with access to the withheld training counts | 30.58% | 3.244 |

The deeper program won on the development rows but lost to R on these validation photos. The checkpoint preserves the development winner. The 95% interval for its change in bits versus the pair average was −0.031 to −0.026, using 2,000 bootstrap draws of whole photos. This interval covers image sampling only. At spacing two the deeper program improved bits but slightly reduced top-choice accuracy relative to the pair average (24.64% versus 24.66%).

## Follow-up across all input triples

To check sensitivity to the initial mask, rotate it by 1,024 rows and repeat the same search four times, including the original run. Each context contributes only under the program that did not see its row. This exploratory follow-up reuses the validation photos and the different folds may select different expressions. Frequent triples contribute more to the pooled score than rare ones.

| Spacing | Groups | Pair average | Recursive | Pair bits | Recursive bits |
|---|---:|---:|---:|---:|---:|
| 1 | 1,169,479 | 34.71% | 34.78% | 3.195 | 3.130 |
| 2 | 1,156,629 | 27.32% | 27.42% | 3.400 | 3.379 |
| 4 | 1,141,078 | 22.67% | 22.75% | 3.489 | 3.481 |

All four adjacent folds improved log loss over averaging pairs. A stronger comparison is the selected leaf alone at 3.148 bits, which narrows the gain to 0.017 bits. Wider spacing weakens the benefit. This result establishes modest reuse within a fixed representation. It provides no evidence yet for semantic concepts or better image quality.

## Reproduce

Use the [training environment](README.md#reproduce-the-training-run) with the released group and pattern checkpoints. Run training on Runpod. Use a fresh working copy if preserving the archived results. The validation download is about 808 MB and the training tables are already in the repository.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python validation_grids.py
python discover_programs.py
python check_folds.py
python build.py
python -m unittest -v
```

For the optional browser replay, install Playwright and Chromium and run `python check_rules_view.py`. The [program](run/generator.json), [leaf tables](run/generator.npz), [aggregate validation counts](run/generator_validation.npz) and [fold results](run/folds.json) are separate. The A40 ran for about 3 minutes 23 seconds at $0.59 per hour with a 22 GB temporary disk, an estimated $0.034 including disk. The worker was stopped after checkpoint verification.
