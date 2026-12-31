# Pair framing

The [sizing check](DIAGNOSIS.md) found a large compression of relative
sizes. The [current paired planner](../contours/generate.py) scales
each subject so that its longest high-opacity side is about 106 pixels
before jitter, subject to a lower bound on source extent. Thin shapes
can have less area, but a change in the indicated extent in the original
photo has little direct influence. The same subjects appear in the
[background comparison](../backdrops/README.md).

We measured projected area in programs and visible area in the previous
[shard 10 evaluation](../run/referents/matches.json). The two differ.
One counts high-opacity sites before occlusion. The other counts the
union of visible annotated instances of the named category. This is
a post hoc development comparison. No sizes from annotations enter
generation.

| Measure | Observed | Program on same terms | Program minus observed, 95% interval |
|---|---:|---:|---:|
| Smaller area, % of image | 4.87 | 7.01 | +2.14 [1.50, 2.71] |
| Larger area, % of image | 18.42 | 10.10 | −8.32 [−9.86, −6.83] |
| Absolute log₂ area ratio | 2.18 | 0.54 | −1.64 [−1.76, −1.51] |
| Area ratio ≥ 4, % | 49.70 | 0.16 | −49.55 [−53.71, −45.43] |

The larger term agreed 44.73% [42.23, 47.04] of the time with ties
worth half. These are photo-weighted averages over 760 pairs from 481
photos with 1,085 eligible mentions of 59 original terms. We used all
four seeds. The 275 unique combinations overlapped the challenge in
only two cases. None of the 100 challenge pairs at its assigned seed
reached a fourfold area difference. The challenge images are a separate
sample and were never matched to real photos.

Run `python3 -m framing.diagnosis` and
`python3 -m unittest framing.test_diagnosis` in `latent_programs/`.
The [program measurements](../run/framing/projected.json),
[evaluation areas](../run/framing/observations.json) and
[results](../run/framing/diagnosis.json) use the existing Cloud CPU.
There was no fitting or Runpod charge for this check.

## Let the pointing evidence set relative size

[First six pairs in both directions](../run/framing/native.png) ·
[Build an editable page from your own words](STUDIO.md) ·
[Protocol](PROTOCOL.md) · [All held-out results](../run/framing/results.json)

The previous fit already measures the spread of the cursor while the
speaker names a term. The [exporter](predict.py) recovers its typical
RMS radius from [training](../run/referents/fit-evidence.npz) or
[lesson](../run/referents/lessons-evidence.npz) moments and records it
in units of 1/4096 of the shorter image side. It inverts the same
offset geometric mean used by the [earlier fit](../referents/memory.py).
Each lesson still uses eight photos. There is no refit of shared
weights, new use of Runpod or access to evaluation sizes.

The [pair planner](scale.py) sets a target ratio between the two
square roots of projected area from the two radii. It limits changes
in the relative linear scale to a factor of 2.5 and keeps the sum of
the two scale multipliers at two. Width and height use integer
percentages. Both objects shift together to keep the pair centered,
subject to the image edges. Opposite swaps the multipliers. The
conversion, limit and recentering are programmed. The word-specific
radii are learned from the training observations. The ratio measures
how much of a picture people point across when naming a word. It
doesn't measure physical size or infer camera depth.

### Test on other photos

We froze [all 24,192 predictions](../run/framing/predictions.npz) for
2,016 unordered pairs of original words, four seeds and three methods
in commit `10e967e` before matching held-out annotations. The earlier
backdrop test had used the RGB from shard 11 to measure luminance
prediction. None of the 2,932 photographs was used to learn the radii.
There were 674 photos with at least two distinct eligible timed terms.
Of those, [524 had two or more exact mask matches](../run/framing/test.json),
yielding 925 pair observations across 313 combinations and 62 terms.
All eligible pairs were scored. No input from an evaluation photo
changes the generated size for a given prompt and seed.

| Method | Which occupies more area, % | Absolute error in signed log₂ area ratio | Area ratio ≥ 4, % |
|---|---:|---:|---:|
| Earlier | 44.8 [42.4, 47.1] | 2.356 [2.235, 2.479] | 0.03 |
| Opposite | 42.0 [39.3, 44.7] | 2.771 [2.638, 2.908] | 15.63 |
| Gesture size | 66.0 [62.2, 69.7] | 2.085 [1.978, 2.199] | 0.00 |
| Observed | — | — | 50.20 |

The ordering gain was 21.2 percentage points [16.7, 25.6] versus the
earlier rule and 24.0 [18.6, 29.2] versus the opposite correction.
The error reductions were 0.271 [0.221, 0.322] and 0.687 [0.596, 0.777]
respectively. Both measures cleared the specified limits. We averaged
seeds and comparisons within each photo and used 4,000 paired bootstrap
draws over photos for pointwise 95% intervals, seed 734721. These
comparisons concern the area ordering of words, with half credit for
ties. They cannot establish object naming or spatial prompt accuracy.

**The range of scales is still wrong.** Mean absolute log₂ ratio was
2.23 in photos, 0.53 in earlier programs and 0.48 after the change.
The correction makes ordering more predictable but compresses already
small differences. The remaining mean absolute error of 2.085 in
log₂ units corresponds to roughly a factor of 4.24 in the ratio.
Opposite produces more large differences and gets their sign wrong
more often.

### Full images and editable programs

Every archive has 520 PNGs. The [baseline](../run/backdrops/mean/images.zip),
[opposite correction](../run/framing/opposite/images.zip) and
[gesture version](../run/framing/images.zip) use identical background
and part parameters for each prompt. The 320 single subjects have
identical PNG hashes. See [all four single-subject sheets](../run/backdrops/mean),
[all gesture pairs](../run/framing) and [opposite pairs](../run/framing/opposite).
All 600 paired images were decoded again from the shared subject and
background states with just the parent changes. Each matched the
corresponding archive.

For each method, all 100 reversals preserved every parameter other
than translation, including subject size. The [geometry checks](../run/framing/geometry.json)
found all 200 center directions correct and no high-opacity cell
centers outside the canvas. The projected high-opacity regions never
intersected. Real scenes often involve contact and occlusion. None of
these checks establishes that people can tell what either subject is.
The [gesture version](../run/framing/report.json) increased average grid
discontinuity from 3.152 to 3.185. The [opposite version](../run/framing/opposite/report.json)
reduced it to 3.101. Fine contrast declined slightly in both.

Across the complete galleries, changing relative size sometimes gives
a subject more space. The bus beside the toilet and the bird beside
the toothbrush become larger. The toothbrush is still a fragment.
The book above the horse looks like a stack of food, and the skis
show a person. Most pairs remain visibly detached. The tree, animal
anatomy and background failures from the [earlier assessment](../backdrops/README.md)
remain. Neither condition gives the integrated light, materials,
anatomy and scene detail visible in DreamLite2
[Figure 1](https://arxiv.org/pdf/2612.12225#page=2) and
[Figure 3](https://arxiv.org/pdf/2612.12225#page=7). Both rejected
all 32 attempts at the [reference descriptions](../quality/reference.json)
each. The [quality requirement](../quality/PROTOCOL.md) still fails.
No human judgments requested.

Use `python3 -m framing.studio` in the repository to rebuild the
interactive comparison at `cache/framing/scenes.html`. It contains all
200 paired programs. The [browser test](check_browser.py) also tries a
fresh pair. All five checks matched Python in state, including after
moving a region, switching size rules and undoing the switch. The
maximum mean absolute pixel difference was below 0.035 on the 0–255 scale.

### Reproduce

The CLI and offline page use the published weights. [Instructions for
generation](STUDIO.md) include a fresh prompt and a replay command.
Use the [previous environment](../referents/README.md#reproduce-the-fits)
with the four Localized Narratives files and the COCO evaluation
annotations for scoring. The shard 11 split is published. Reproduction
overwrites results. Keep the original archives in another checkout.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m framing.diagnosis
python3 -m framing.predict
python3 -m framing.score
python3 -m framing.render
python3 -m framing.report
python3 -m framing.studio
python3 -m framing.check_browser
python3 -m unittest framing.test_diagnosis framing.test_framing
python3 -m framing.bundle generators.zip
```

[Costs and commits](../run/framing/ledger.json) ·
[Result hashes](../run/framing/hashes.json)
