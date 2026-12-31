# Where the scene loses detail

[Offline geometry editor](../run/harmonics/studio.html) ·
[Generate and edit](STUDIO.md) ·
[First six frozen trials](../run/harmonics/native.png) ·
[Detailed prompts](../run/harmonics/examples.png) ·
[Protocol](PROTOCOL.md) · [Run log](../run/harmonics/ledger.json)

**More information about the surroundings helps the surroundings.
The same missing shapes persist.** The predicted fine contrasts improve
reconstruction on photographs. Choosing neighboring tokens together
makes block edges less conspicuous but sacrifices some fine detail.
The single-grid decoder, sampled poses and their geometry are unchanged.

## What happened to the 520 scenes?

Every row below uses exactly the original [challenge](../discovery/PROTOCOL.md)
prompts, seeds, subject observations, poses and spatial constraints.
Four versions cover 256 original single-word scenes, 64 lesson scenes
and 100 unseen noun pairs in both directions. Links show all the trials.

| Variant | Original | Lessons | Pairs | Full PNG archive |
|---|---|---|---|---|
| 1 · Prior field | [256](../run/confluence/base.jpg) | [64](../run/confluence/novel.jpg) | [200](../run/confluence/pair.jpg) | [520](../run/confluence/images.zip) |
| 2 · Signed contrasts | [256](../run/harmonics/detail/base.jpg) | [64](../run/harmonics/detail/novel.jpg) | [200](../run/harmonics/detail/pair.jpg) | [520](../run/harmonics/detail/images.zip) |
| 3 · Richer setting | [256](../run/harmonics/context/base.jpg) | [64](../run/harmonics/context/novel.jpg) | [200](../run/harmonics/context/pair.jpg) | [520](../run/harmonics/context/images.zip) |
| 4 · Coupled tokens | [256](../run/harmonics/base.jpg) | [64](../run/harmonics/novel.jpg) | [200](../run/harmonics/pair.jpg) | [520](../run/harmonics/images.zip) |

| Original single words | Low-detail area | Fine contrast | Coarse contrast | Grid discontinuity |
|---|---:|---:|---:|---:|
| Prior field | 15.5% | 2.82 | 6.68 | 3.83 |
| Signed contrasts | 15.2% | 2.69 | 7.02 | 2.35 |
| Richer setting | 7.9% | 2.79 | 7.89 | 2.04 |
| Coupled tokens | 7.6% | 2.63 | 7.85 | 1.74 |
| 400 validation photos for scale | 6.0% | 10.20 | 21.64 | 1.01 |

These are the [prior diagnostic definitions](../quality/PROTOCOL.md).
For original single words, the last method reduced low-detail area by
7.9 points (95% interval 6.7 to 9.2), reduced discontinuity by 2.09
(2.04 to 2.14) and **lost** 0.19 fine contrast (0.17 to 0.21).
The same directions hold on lessons and pairs. See the
[paired estimates](../run/harmonics/quality.json) and [incremental
differences](../run/harmonics/incremental.json). All use 4,000 paired
resamples of terms or unordered pairs with seed 734721.

In the [exploratory follow-up](LOCAL.md), the switch from signed
contrasts to richer setting moved RGB by an average of 7.49 levels
outside the subjects and 0.16 in their interiors on pairs. The final
interior fine contrast was lower by 0.58 (0.52 to 0.62) than in the
prior. Interior means a token whose four subcells all have measurements.
This is a control on estimated coverage. Some of that area actually
belongs to other objects. [All groups](../run/harmonics/local.json)
were present in every image.

### Visual failures

The first six trial IDs include a hat fragment against a person-like
shape, a clipped tree crown, a partial bus and a mouse prompt with a
laptop-shaped subject. A train and laptop float in separate parts of
their scene. The cake resembles packaging. The airplane and clock
demonstration retains recognizable silhouettes under color changes.
The bicycle and tree do not become complete. The new setting often
adds scene structure and can also reveal distracting forms. Uniform
framing, similar poses, inconsistent scale and missing shadows persist.
The old finite library still risks resembling the contributing examples.

Compared with DreamLite2 Figures 1 and 3, subjects, material, lighting
and relationships to supporting surfaces remain far behind. All
[32 reference attempts](../run/harmonics/references.json) were
unsupported, including the excerpts with incomplete captions. No simpler
prompts replaced them. The visual gate remains open. We did not request
human judgments or infer semantic, view-transfer or recognition success
from these diagnostics.

## How it works

* The [earlier graph](../confluence/README.md) assigns four color
  averages per 4 × 4 token. Each average collapses a 2 × 2 square.
  Three signed Haar coefficients per square restore the other 12
  luminance degrees of freedom. For every site, use the [previous
  directional predictor](../backdrops/README.md) learned from 6,060
  original RGB training photos. At sites with measurements in all four
  quadrants, use three parts transformed motif evidence to one part
  prediction. This ratio is programmed. On average 2,396 of 16,384
  sites had complete local coverage. [Field implementation](field.py).
* [Retain 32 × 32 statistics](measure.py) before the final reduction
  of the registered estimates from three observations. Each statistic
  uses the existing inpainted estimates exterior to inferred subjects.
  All 475 downsample exactly to the prior estimates. No source images
  are needed for generation. Derive two levels of zero-mean offsets
  from the frozen directional weights. Connect each site with its
  coarse environmental variable and its neighbors. Both scales update
  in the same 32-step solve. This intervention changes the coarse
  geometry of the graph and the estimates together.
* [Project](choice.py) the inferred coefficients onto 256 atoms.
  Each cell currently has a quantized RGB5 mean, a signed pattern and
  one of 16 strengths. In the last method penalize discrepancies
  between adjacent edge means and half the predicted difference of
  adjacent subcell means. The penalty has weight 0.24 divided by
  1 plus squared contrast in units of 24. Hold the colors fixed.
  For each pattern minimize its quadratic over the legal strengths,
  then choose the least costly pattern. Two checkerboard sweeps
  decrease the objective on all 520 trials. No trial image or reader
  selects a solution. This is a programmed spatial consistency rule.
* [Decode](../confluence/code.py) the finished integer grid exactly
  once. No alpha, layers, compositing, sharpening, noise or finishing
  pass. Inference uses the same 80-word vocabulary and hand edits,
  including the direct grid path. All 64 earlier words matched with
  lessons disabled. [Shared weights](../run/harmonics/retention.json)
  remained fixed for the 16 additions, each with its eight permitted
  observations. This reused existing concepts and learned weights.

## Can the missing coefficients actually be predicted?

[Evaluation](assess.py) on 400 COCO validation photographs outside
training, lessons and the first two reconstruction cohorts supplied
only true RGB means at 128 square. No finer evidence was provided to
the predictor. This is an isolated reconstruction check. It has much
more information than generation from text.

| Method | Signed contrast MSE | Decoded RGB MSE | Boundary difference error |
|---|---:|---:|---:|
| All fine coefficients zero | 49.04 | 182.47 | 9.24 |
| Reverse predicted signs | 97.57 | 298.67 | 11.77 |
| Conditional prediction | 32.23 | 149.94 | 8.53 |
| Coupled choices | 32.23 | 151.07 | 8.30 |
| True coefficients supplied | 0 | 96.60 | 7.78 |

The conditional mean saved 32.54 RGB MSE units versus zero (paired
95% interval 30.58 to 34.58) and 148.73 versus reversed signs
(140.47 to 157.44). Coupling reduced boundary error by 0.231
(0.224 to 0.238) and increased overall RGB MSE by 1.133
(1.050 to 1.218). It failed the combined criterion. With all true
coefficients, the mathematical projection agrees with direct projection
before rounding. The floating-point implementations differed in
56, 44, 39, 78 and 2 entries in the five respective channels across
1,638,400 cells. [Scores and uncertainty](../run/harmonics/hidden.json)
and [photo rows](../run/harmonics/hidden.npz) include the full results.

## Editing and checks

The [solver](trials.py) verified the prior per-image hashes and order
invariance of both sets of measurement statistics. Reversing subjects
and local points gave exactly the same final tokens. Reversals of the
spatial instruction kept the same subject measurements and setting.

Moving the largest linked region of the last subject 12 local pixels
right changed every image. In 27 of 200 paired scenes a block with
another subject's measurements changed. This affected 1,355 of
1,666,304 such pixels. The estimates can share blocks near edges.
This is neither a held-out-view test nor proof that learned regions
are semantic parts. [Changed images](../run/harmonics/edits.zip) and
[per-image changes and objective traces](../run/harmonics/edits.json)
are available. Single token edits stay within one 4 × 4 cell.

Use the [standalone instructions](STUDIO.md) to generate, compare and
edit. For reproducibility from existing claims, confluence and COCO
caches, run from `latent_programs/` with the earlier research dependencies.

```bash
python3 -m harmonics.measure
python3 -m harmonics.assess
python3 -m harmonics.trials
python3 -m harmonics.gallery
python3 -m harmonics.local
python3 -m harmonics.studio --out run/harmonics/studio.html
python3 -m harmonics.check_browser
python3 -m unittest harmonics.test_harmonics confluence.test_confluence echoes.test_ring
python3 -m harmonics.bundle scene-detail.zip
```
