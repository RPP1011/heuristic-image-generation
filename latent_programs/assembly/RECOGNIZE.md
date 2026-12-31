# Matching independently observed shapes

[Matcher](recognize.py) · [Synthetic tests](test_recognize.py) · [Rotation protocol](ROTATION_PROTOCOL.md)

The question is whether another observation of a rigid object can be linked to its earlier identity among many candidates. The matcher receives two equally sized lists of point clouds in shared units. It uses only coordinates. Each observation may have its own sampling, point count, translation and rotation. It receives no pose, category, point correspondence, training examples or fitted weights.

## Descriptors

Compute each descriptor separately for each cloud. Compare using the sum of absolute feature differences.

| Method | Quantities retained |
|---|---|
| `radius` | Root mean square distance from the centroid. |
| `eigenvalues` | Three sorted eigenvalues of the population covariance. |
| `geometry` | Three principal spreads, radius distribution, point-distance distributions and spans. |

For geometry, treat every observed point as an anchor. Sort its distances to all other points, excluding one self-distance. Read the nearest order statistics at 2%, 5%, 10%, 20%, 35%, 50%, 65%, 80%, 90% and 98%. For a given anchor, subtract the 2%, 10% and 50% values separately from its 98% value. These spans capture how the distance to the far side relates to the spacing around that same anchor.

Summarize each of these ten distances and three spans across anchors by 21 quantiles evenly spaced from 2.5% through 97.5%. Summarize centroid distances with the same quantiles. Take the square roots of the covariance eigenvalues for the three principal spreads. All four blocks now have length units. The geometry score adds mean absolute differences of the four blocks with fixed weights of 1 for spreads, 1 for centroid distances, 2 for point-distance distributions and 1 for spans. Lower distance ranks first.

## Ranking and interpretation

`assembly.recognize.evaluate(sources, targets)` permutes the gallery once with seed 39051 before extracting descriptors. Each target independently ranks all sources. Ties follow the same shuffled gallery order for every query. Repeated winners are allowed. Aligned list indices identify the correct answer only during scoring.

Each entry under `methods` reports top-1 and top-5 accuracy, mean reciprocal rank (`mrr`), mean and median rank, the one-based correct rank for each target, and the first ten zero-based source indices and distances per target (`top10` and `distances`). For fewer than ten candidates all are returned. The top-level `chance` values assume a uniformly random ordering. The matcher does not rerank candidates using registration.

The descriptors are unchanged by a rigid transform of the same samples, including reflection. Consequently they cannot resolve mirror images. Different shapes can also share the same distance distributions. Separately sampled views may differ in visibility, density or quantization, so a perfect match is not guaranteed. Known scale can help identity recognition. Correct retrieval alone says little about orientation or which parts correspond.

For synthetic checks from `latent_programs` run `python -m unittest assembly.test_recognize`. Tests cover rotation, translation, sample order, independent shell sampling, ties, repeated queries, invalid inputs and point sets with equal covariance but different distance profiles.
