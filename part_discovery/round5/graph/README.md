# Cross-photo exemplar graph

The model discovers 448 recurring grayscale configurations from training windows. The miner sees grayscale pixels and the opaque source index used for deduplication. It ignores box position and scale, photo labels and held-out annotations. Candidate IDs have no assigned meaning.

## Representation

Every 40 × 40 window is split into a 10 × 10 grid of 4 × 4 cells. Three spatial maps retain the order of those cells.

- Signed mean contrast compares each cell mean with the window average, scaled by the standard deviation of cell means plus eight.
- Local signed contrast compares it with the average of a reflected 5 × 5 cell neighborhood, dividing by the square root of local variance plus 64.
- Texture measures the logarithm of the within-cell RMS deviation with variance floor term four, centered over the window.

The first two maps pass through tanh to limit sensitivity to extreme contrasts. Each map receives unit L2 normalization with a zero safeguard. Their relative weights are 0.60, 1.00 and 0.73. A final normalization makes dot products cosine scores. This keeps polarity and relative locations of details. It also makes the method sensitive to rotation, deformation and misalignment.

## Discovery and assignment

1. Shuffle train windows with seed 50819. Form a bipartite graph between the first 12,288 anchors and the next 65,536 reference windows. Each anchor ranks references by cosine and excludes its own source. Keep the best reference per source among its 96 nearest neighbors, then select the 32 strongest. Each seed consequently spans 33 photographs.
2. Form a normalized prototype from 20% anchor and 80% neighbor mean. Score agreement by average anchor-to-neighbor cosine. Reward local contrast variations that survive averaging in both spatial directions. The quality score is agreement times (0.12 + geometric mean of horizontal and vertical squared-difference sums) raised to 0.45, with the exponent applied only to the parenthesized term.
3. Greedily select 448 seeds, penalizing quality by (1 − maximum positive cosine to any chosen prototype) raised to 0.8. This promotes distinct recurring patterns.
4. Refine twice over the full train set. Each prototype retains up to 48 best assignments from distinct sources. If at least 12 exist, blend 34% prior prototype with 66% member mean and renormalize. Freeze before scoring other splits.
5. Each window receives the ID and cosine of the best final prototype. These similarities rank matches. They are uncalibrated and winners can be weak. Perfectly uniform windows can have roundoff-sized residuals amplified by normalization, so their winning ID is unreliable. Assignment uses no metadata.

The highest-scoring members of a family should represent its recurring detail most clearly. Repeated texture, generic backgrounds and proposal artifacts can also survive. Separate evaluation is necessary before interpreting any candidate as an object part.

## Replay

From relations after the shared window arrays have been built, run

```sh
export PYTHONPATH=.:round2/inverse OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round5/graph/run.py
python round5/graph/test_graph.py
```

weights.npz contains the final 448 × 300 prototype bank. support.npz contains training indices for the seed anchors and neighbors plus consensus and detail values before refinement. train_stats.json reports assigned counts and distinct training photos for each prototype. train.npz, name.npz, cars.npz and bikes.npz each store row-aligned ids and scores. Tests check the source constraints, replay seed consensus and dispersed assignments, verify cache shapes and exercise blank and empty inputs.

```python
from round5.graph.run import load, assign
from round5.shared import data
images, _ = data('train')
ids, scores = assign(load(), images[:256])
```

## Training alignment diagnostic

All 448 prototypes attracted assignments, with a median 538 windows from 377 photos. The smallest distinct-source count was 84. A post-fit check in alignment.py takes the top 24 members per prototype from distinct training photos and measures all ordered cross-photo pairs. It computes the mean zero-centered normalized pixel correlation on the inner 32 × 32 crop, first at corresponding coordinates and then with one crop shifted by four pixels in each cardinal direction and averaged. All 448 prototypes scored higher at their original alignment. Across prototypes the median original correlation was 0.603 and the median shifted correlation was 0.455. This describes the selected training exemplars only. Selecting members by position-sensitive appearance already favors alignment, so this test cannot establish semantic discovery or out-of-sample accuracy. Reproduce alignment.json with `python round5/graph/alignment.py` after fitting.
