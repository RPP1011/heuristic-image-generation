# When the wrong object gets the weight

**Wrong material survives all the way into the stored pose.** In 51 of
256 original single-object draws, one other labeled category supplied more
coarse weight than the requested one. With all three source masks available
this still happened in 38 of 207 draws. An alternative matcher changed the
leading observation in about two thirds of poses and failed to improve
this result. The original fit remains the comparison point. All of these
are development diagnostics.

[Inspect weights and matches offline](../run/paths/explore.html) ·
[Try the geometry editor](../run/paths/try.html) ·
[Generate and edit](STUDIO.md) · [Previous audit](../consensus/DIAGNOSIS.md)

![Six consecutive original single subjects with measured sources and the largest competitor](../run/paths/rivals.png)

The skateboard at seed 3943 illustrates the problem. Only 6.9% of the
first observation's occupied sites sample the board, yet that observation
gets 54% of the coarse weight. Overall 17.8% lands on the board and 35.2%
on a person. Even choosing the best permutation of those three weights
separately at every location reaches just 29.7%. The bus at seed 2671
gets 90.3% on the target. It still lacks clear windows and fine structure.
Correct category coverage is only one condition for a good drawing.

## Read the evidence

Run the [inspector](explore.py) to see all 379 poses of both fits for
the 64 original words. The small page above has four words. Choose
**skateboard**, pose 4, **Previous**, **Low** in the full version. Click
a site to read all three inputs, the corresponding assessment bits and
the actual coefficients in the low, middle and fine bands. Choose the
mean, equal weights or a permutation to see how coverage changes. This
changes the diagnostic map only. Use the [editor](STUDIO.md) to change
the actual geometry and export the result. **Missing regions** displays
stored displacement predictions with no training photographs. Click a
patch to compare the predicted endpoints under the different rules.

The [rival audit](RIVALS.md) assigns every occupied sample to the named
category, some other annotated category, an unassigned site or a source
without a usable target mask. We used the earlier 32 × 32 COCO
[assessment maps](../knowledge/grounding.py) only after sealing the
poses. Target hits have priority, and other overlaps split weight equally.
Unassigned sites can include poorly annotated objects, background and
samples outside the photo. The same category can contain the wrong
instance and a correct instance can supply the wrong part. No map decides
the chosen image, geometry or fitted weight.

| Fit and masks | Target | Other labeled | Unassigned | Unknown | One rival larger, poses | One rival larger, draws |
|---|---:|---:|---:|---:|---:|---:|
| Previous, all | 54.45% | 14.30% | 21.68% | 9.57% | 65/379 | 51/256 |
| Previous, complete | 58.84% | 16.27% | 24.89% | 0% | 42/291 | 38/207 |
| Path, all | 53.25% | 14.94% | 22.33% | 9.48% | 68/379 | 52/256 |
| Path, complete | 57.74% | 16.78% | 25.48% | 0% | 44/291 | 38/207 |

Shares average poses within a word, then words equally. Counts are raw.
Person was the biggest competing category at 6.41% of the earlier coarse
weight, followed by bowl at 1.21% and dining table at 1.14%. Competing
mass counts only when the target mask is available. The complete group
covers 57 words. The 16 lesson words have no such evaluation here.
[Every draw and summary](../run/paths/rivals.json) ·
[Every pose and competing label](../run/paths/rival-rows.json)

## Can changing the mixture rescue the subject?

The [coarse bound](BOUNDS.md) holds all sites, sources and registrations
of the previous fit fixed. Give missing masks zero credit and repeat
on complete cases. The last two rows grant perfect knowledge of the
assessment bits to calculate a limit. They are unavailable to the model.

| Weight assignment | All 379 poses | Complete 291 | Original draws at or below half, all | Complete |
|---|---:|---:|---:|---:|
| As fitted | 54.45% | 58.84% | 106/256 | 67/207 |
| Equal | 54.36% | 58.79% | 101/256 | 64/207 |
| Best order per pose | 61.89% | 65.62% | 74/256 | 44/207 |
| Best order per site | 63.90% | 67.93% | 67/256 | 39/207 |

On complete cases 15.50% of sites [9.77%, 21.90%] have no target in
any of the three observations. Even unrestricted nonnegative mixing
of those same samples cannot supply the target there. The 67.93% limit
applies only to permuting the fixed weights. Neither limit applies to
changing the underlying observations, registration or support.
[Values by pose and uncertainty](../run/paths/bounds.json)

The [band audit](BANDS.md) shows that the first input wins **at every
occupied site in every band**. The [fusion code](../consensus/fusion.py)
guarantees this ordering. The first input receives 54.00% on the coarse
band and about 61.4% on the fine band. The local adjustment is based
on edge agreement with that input. Compare the actual middle and fine
coefficients to their means over the same pose, the expected result of
randomly permuting the triplets among occupied sites. The table gives
changes in percentage points with paired 95% intervals.

| Fit | Middle | Fine | Interior coarse target | Rim coarse target |
|---|---:|---:|---:|---:|
| Previous | +0.069 [0.023, 0.116] | −0.029 [−0.085, 0.026] | 57.53% | 41.17% |
| Path | +0.036 [−0.029, 0.103] | −0.028 [−0.091, 0.033] | 56.29% | 40.01% |

With complete masks, the previous fit's interior exceeds the four-pixel
rim by 18.12 [15.85, 20.37] points. It still reaches only 62.30% inside.
Local adaptation barely changes category coverage. The coefficients
measure mixing, not final RGB energy. Filtering, gain, clipping,
quantization and placement intervene. [All comparisons](../run/paths/bands.json)
· [Individual rows](../run/paths/band-rows.json)

## Test matching as a possible repair

The [protocol](PROTOCOL.md) keeps the earlier three distinct observations
and reflections in each pose. Previous uses the
[regrouped fit](../consensus/README.md). **No votes** changes only motif
IDs and their three gains by disabling the neighbor table. **Path match**
also changes the reference and alignment. It uses the same layout,
background, renderer and prompt seeds. No new shared weights were trained.
The geometric matching rules, penalties and mixture priors were supplied.
The earlier RGB descriptor weights came from [video](../transport/README.md).
Inferred support comes from RGB, speech and pointing. Each subject still
has its own learned appearance, opacity, mesh, regions and pose parameters.

The [matcher](matcher.py) scores 361 displacements at each of 16 × 16
sites. It passes evidence along each row and column in both directions,
penalizing small changes less than abrupt ones and capping the penalty.
[Alignment](align.py) compares all six ordered pairs of inputs, using
35% inferred silhouette overlap and 65% round-trip and feature consistency.
The winning reference anchors an editable projected mesh. Material still
uses all three inputs. Reordering changed the first observation in
66.8% of poses by word. Target mass changed by −1.20 [−2.52, 0.08]
points and rival mass by +0.64 [−0.32, 1.69]. The share of sites with
at least two target hits decreased by 1.09 [0.40, 1.80] points. Across
all 475 poses, signed residual agreement fell at all three scales,
from .00293, .01788 and .06796 to .00122, .00609 and .05227.
[Attribution and detail](../run/paths/attribution.json)

### Missing observations

The primary [SPair-71k](../constellations/HIDDEN.md) experiment erased
one quarter of each source with the mean of the visible pixels. No
stripe coordinates or labels went into the matcher. There were 3,440
hidden points in 1,201 of 2,048 pairs and 10,791 visible points. The
tolerance was 10% of the longer side of the target box. Means average
pairs within the 18 categories and then categories. Average video trials
within each of 32 earlier OVIS clips. All intervals here use 4,000
paired resamples at seed 734721 over the corresponding categories,
clips or words. Intervals are pointwise. These development panels have
been examined before.

| Method | Hidden correct | Visible correct | OVIS RGB error / gradient cosine | SPair RGB error / gradient cosine |
|---|---:|---:|---:|---:|
| Same coordinates | 4.35% | 5.50% | 26.36 / .168 | 74.60 / .0018 |
| Earlier uniform fill | 6.67% | 11.07% | 24.28 / .164 | 72.64 / .0029 |
| Earlier robust fill | 6.55% | 11.05% | 23.61 / .188 | 73.05 / .0033 |
| Path match | 5.27% | 11.24% | 25.14 / .157 | 73.63 / .0021 |
| Follow-up average | 7.06% | 11.36% | 24.39 / .166 | 72.78 / .0047 |
| Follow-up robust, free | 7.09% | 11.32% | 23.88 / .184 | 73.46 / .0035 |

Path matching passed visible retention and failed recovery. Under the
inferred reflection, hidden rows moved 4.29 pixels on average versus
18.28 for visible ones. Even an empty patch paid the displacement
penalty. A [follow-up](GAPS.md) fixed the visible textured sites and
interpolated blank ones without a zero-motion preference. Free robust
interpolation beat the original path by 1.81 [0.85, 2.90] points and
the same interpolation with a zero-motion prior by 0.33 [0.05, 0.58].
It did not establish an advantage over simple averaging, +0.03
[−0.50, 0.55]. Its sampled coordinates fell outside in 6.24% of the
video stripe and 8.99% of the photo stripe, counted with nearest-edge
extension. Neither rule passed both appearance comparisons. Different
photo instances may have different colors. An erased stripe does not
test actual occlusion. No persistent part claim follows.

[All 14 landmark comparisons](../run/paths/gap-landmarks.json) ·
[Video appearance](../run/paths/clip-gap-rgb.json) ·
[Photo appearance](../run/paths/spair-gap-rgb.json) ·
[Motion magnitudes](../run/paths/magnitude.json)

## Decode, inspect and edit

![First six full scenes in trial order](../run/paths/native.png)

Both new fits fall well below [DreamLite2 Figures 1 and 3](https://huggingface.co/papers/2612.12225).
The hat resembles a van, the tree includes a person, and the mouse
draw is dominated by a hand. Repeated poses across seeds, clutter,
incomplete parts, coarse lighting and broken material transitions persist.
In pairs the objects often look detached from the same ground plane.
The [32 attempts](../run/paths/reference-results.json) per fit with
the eight Figure 3 descriptions all failed at parsing. Three captions
are complete and five use [visible text](../quality/reference.json).
There is no aligned generation to score. No human annotation was requested.

The [100 reversals](../run/paths/geometry.json) preserve the same subject
programs under translation. All 200 pair layouts have ordered centroids
and no clipping. Path matching has one severe overlap. The
[520 edits](../run/paths/edits.json) change pixels within the designated
decoder blocks with zero changes outside. These tests establish local
control and program integrity. They cannot establish naming, natural
scene integration or a persistent physical part. The
[closest registered input](../run/paths/resemblance.json) differs by
26.71 RGB units on average by word, minimum 9.37, across 720 subject
occurrences in Path match. No votes gives 27.81 and 9.53. This check
cannot rule out fragments resembling training observations.

| Images | No votes | Path match |
|---|---|---|
| All 520 PNGs | [Archive](../run/paths/local/images.zip) | [Archive](../run/paths/images.zip) |
| Original and lesson singles | [1049](../run/paths/local/singles-0.png) · [2671](../run/paths/local/singles-1.png) · [3943](../run/paths/local/singles-2.png) · [5821](../run/paths/local/singles-3.png) | [1049](../run/paths/singles-0.png) · [2671](../run/paths/singles-1.png) · [3943](../run/paths/singles-2.png) · [5821](../run/paths/singles-3.png) |
| Pair reversals | [1–25](../run/paths/local/pairs-0.png) · [26–50](../run/paths/local/pairs-1.png) · [51–75](../run/paths/local/pairs-2.png) · [76–100](../run/paths/local/pairs-3.png) | [1–25](../run/paths/pairs-0.png) · [26–50](../run/paths/pairs-1.png) · [51–75](../run/paths/pairs-2.png) · [76–100](../run/paths/pairs-3.png) |
| Reference attempts | [Failures](../run/paths/local/reference-results.json) | [Failures](../run/paths/reference-results.json) |

Compare all three fits at seed 1049 for the original words
[1–16](../run/paths/subjects-0.png), [17–32](../run/paths/subjects-1.png),
[33–48](../run/paths/subjects-2.png), [49–64](../run/paths/subjects-3.png)
and [16 lesson words](../run/paths/subjects-4.png).
[Reversals](../run/paths/reversals.png) · [Edits](../run/paths/edits.png)
· [All edited PNGs](../run/paths/edited.zip) · [Image measurements](../run/paths/report.json)

## Reproduce

Run from the repository's latent_programs directory. See [STUDIO.md](STUDIO.md)
for the offline commands. The generator and offline test suite read the
committed data. The tests include a [hand-written two-region program](../seams/test_seams.py)
that bypasses image fitting. Translating one region leaves the sibling
parameters unchanged. The color and mesh tests deform either noun while
preserving the rest of its program. A JSON round trip must reproduce
every output byte.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest paths.test_paths
python3 -m paths.bundle paths-generator.zip
python3 -m paths.bounds
python3 -m paths.diagram
```

For full replay, first reproduce the cached training views, video
descriptors, support and sampling traces in [consensus](../consensus/README.md),
the [OVIS clips](../affinity/README.md) and the
[masked SPair study](../constellations/README.md). Use the same splits
and downloads. These steps need the local data. The first two commands
below estimate fields and pose parameters without consulting evaluation
masks. The separate scoring commands require the annotation archives.
Run in a working copy to preserve the original sealed outputs.

```bash
python3 -m paths.predict
python3 -m paths.fit
python3 -m paths.score
python3 -m paths.ownership
python3 -m paths.gaps
python3 -m paths.gap_score
python3 -m paths.bands
python3 -m paths.rivals
python3 -m paths.diagram
python3 -m paths.explore
python3 -m paths.render
python3 -m paths.edits
python3 -m paths.report
python3 -m paths.audit
```

Open `cache/paths/explore.html` and `cache/paths/scenes.html` locally.
With Playwright and Chromium installed, run `python3 -m paths.check_explore`
and `python3 -m paths.check_browser`. The full inspector contains
assessment bits. The separate generation bundle excludes them.

The next useful change is earlier in learning. Separate what the gesture
identifies from the other things moving or appearing with it. For a
proposal supported by one mention, predict where evidence for a different
spoken noun would move in a fresh scene. Exchange the nouns and gestures
and hold the image fixed. Compare against pointing alone and co-occurrence
alone before using the result to decide which regions become part of a
pose. Keep the same broad panel to catch costs to other words.

[Procedure and costs](../run/paths/ledger.json) ·
[Artifact hashes](../run/paths/hashes.json)
