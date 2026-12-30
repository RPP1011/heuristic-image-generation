# Anonymous gradient layouts

The frozen model maps a 40 × 40 grayscale window to one of 320 directions and its cosine similarity. A high score indicates a close match to the learned direction. Scores are most useful for ranking exemplars within a cluster. They are not probabilities. Every window is assigned, so low-scoring matches can be unrelated.

## Discovery

The fit used 285,815 unlabeled training windows from 1,600 photographs. The only box field used was the opaque photograph ID for limiting duplicate votes. No original coordinates, window sizes, labels, source photographs, annotations or non-training windows entered the fit. The supplied windows were already selected by a proposal algorithm, so their induced biases remain.

1. Compute centered grayscale differences, replicating border pixels. Split each gradient magnitude between two adjoining unsigned orientation bins and vote bilinearly into a 5 × 5 lattice. Each spatial tent has unit total weight, including at the borders. This gives eight directional histogram values per cell.
2. Normalize each histogram by the square root of its squared norm plus 12% of the mean squared norm across cells plus four. Cap each entry at 0.64. Append the 25 cell brightness means after centering within the window, dividing by the square root of cell variance plus 64 and scaling by 0.22. These retain some contrast polarity.
3. From 49,152 random training windows sampled without replacement with seed 51931, fit a centered principal-component basis. Keep 124 directions, scaling each by (eigenvalue + 0.025 × largest eigenvalue + 1e−7) raised to −0.22. Normalize each projected vector to unit length. Starting with the first 320 sampled vectors, run nine spherical k-means iterations on this subset.
4. Refine twice using all training windows. For each cluster, rank its winning windows by best score plus 0.2 times the gap to the runner-up. Rank windows where it was runner-up by its own score as confusing negatives. Keep at most one window per photograph in each ranking and take the first 176 in round one, then 96 in round two. Normalize the direction 0.8 × positive mean + 0.1 × previous direction − 0.1 × negative mean.
5. Freeze the bank. For new windows return the highest cosine similarity and corresponding zero-based direction index. The model needs no photo IDs at inference. To inspect coefficients in descriptor space, use `state['proj'] @ state['bank'][j]`. Reshape its first 200 values to 5 × 5 × 8 and its last 25 to 5 × 5. These give the linear numerator after descriptor centering. All directions share the same projected norm denominator.

## Training recurrence

| Per cluster | Min | Median | Max |
|---|---:|---:|---:|
| Assigned windows | 524 | 874 | 2,018 |
| Unique photos | 301 | 448.5 | 635 |
| Unique photos in strongest 64 assignments | 16 | 47 | 60 |
| Mean score of strongest 64 distinct-photo matches | 0.546 | 0.695 | 0.890 |

`recurrence.json` records all 320 rows. These are in-sample recurrence counts. Common edges, textures, highlights and cropping artifacts can also recur. Establishing semantic coherence requires independent evaluation. The method does not group different viewpoints of a physical part explicitly.

## Reproduction and tests

Run from `relations` after preparing the shared arrays. `load()` returns the frozen model from `weights.npz`. `assign(state, imgs)` returns parallel integer IDs and floating-point scores. The four membership archives use keys `ids` and `scores` in the order of their supplied input arrays.

```sh
export PYTHONPATH=.:round2/inverse OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m round5.context.tests

# Optional accelerator used for fitting and producing the supplied caches
g++ -O3 -std=c++17 -shared -fPIC round5/context/votes.cpp -o round5/context/votes.so
# The next command replaces the model and all four membership caches
python -m round5.context.run --fit --predict name cars bikes
python -m round5.context.tests
```

Without the shared object, the NumPy path computes the same histogram with a different summation order. For a refit, use the accelerator and the same BLAS implementation to reduce numerical changes near assignment ties. Reuse the supplied weights whenever cluster identity must stay fixed. An independent repeat of clustering from the extracted training descriptors reproduced all learned arrays exactly in this environment. All training assignments also agreed under 512-window versus 4,096-window score batching. Tests passed with both histogram implementations and check orientation polarity, de-duplication, batch order, sampled training memberships, score ranges and cache lengths. The other splits participate only in cache integrity checks and inference.
