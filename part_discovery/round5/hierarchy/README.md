# A vocabulary of spatial compositions

This branch discovers 384 anonymous window types from the train images alone. The model receives a 40 × 40 grayscale array. It cannot see a photograph ID, a crop location, a scale, a mask, a class name or a target template. All coordinates below are relative to the window. Its orientation is preserved.

## What is learned

1. **Local words.** Central differences vote into eight signed gradient bins with angular interpolation. A triangular filter pools the votes into a 12 × 12 grid. Each overlapping 4 × 4 block at stride two gets the square-root normalization of the existing ImageNet pipeline. This produces 25 blocks per window. The frozen 128-to-62 gradient projection from `encoder.npz` supplies the basis. We undo its column gains to emphasize coarse directions and mix each orientation with 25% of its opposite to reduce sensitivity to contrast reversal. This adapts the gradient branch to grayscale. We learn a new 160-word spherical codebook from 6,144 random train windows. Each block gets one integer word.
2. **Subparts.** Each word has a unit 16-vector from a principal component projection of the word centroids. Concatenating nine such vectors in row-major order represents an arrangement in 144 dimensions. All nine overlapping 3 × 3 arrangements in a 5 × 5 word grid share the same vocabulary of 256 subparts, fit from 12,288 random train windows. A subpart prototype can therefore recur in different portions of a window.
3. **Whole parts.** Each arrangement activates its two nearest subpart prototypes. Their unit 24-dimensional projections are combined with weights proportional to the exponential of 14 times cosine similarity and normalized. Retaining the runner-up limits instability near subpart boundaries. The ordered 3 × 3 array of those codes gives a 216-vector. We learn 384 part centroids from 81,920 random train windows. The largest cosine similarity selects the part ID. The score is that cosine plus half its margin over the next best cosine. It measures strength of fit, without calibration as a probability.

All three fits use spherical Lloyd iterations with random minibatches and a final three iterations over their full training subsample. Their seed is 58012. The state includes all fitted projections and dictionaries needed to run inference with NumPy. The earlier classification head, RGB channels and earlier composite codebook are unused.

## Reading the model

The rows of `state['parts'][k].reshape(9,24)` describe the nine ordered subpart slots in cluster `k`. Match them by cosine to `state['code2']` to see which subpart IDs each slot favors. For a subpart `j`, repeat the process with `state['subparts'][j].reshape(9,16)` and `state['code1']` to reach local word IDs. This traces prototype preferences. A mean prototype may mix multiple realizations. For a particular crop, `words(state, imgs)` returns the actual 25-word sequence, and `arrangements(state, ids) @ state['subparts'].T` supplies all subpart match scores.

The output is a vocabulary of recurring appearances. Distinct views of a part can split across IDs and unrelated objects can share an arrangement. Uniform sampling over windows also gives photos with more proposals more weight. Neither a high assignment score nor repeated appearance establishes semantic meaning.

## Reproduction

Run from `relations` with the shared round-five arrays available.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:round2/inverse
python round5/hierarchy/run.py train name cars bikes
python round5/hierarchy/tests.py
python round5/hierarchy/diagnostic.py
```

The train action fits and replaces `weights.npz`. All other splits reload those frozen weights. Each prediction archive has one `ids` and one `scores` vector in input order. The train pass reuses its local word array to avoid redoing the gradient extraction. Tests replay training windows through the public assignment function and check spatial layout, unit norms, invariance to additive brightness changes without clipping, and the cosine margin formula. The standalone API is `state = load()` followed by `ids, scores = assign(state, imgs)`.

## Train-only checks

All 384 clusters occurred among the 285,815 proposals. A cluster contained 111 to 2,661 windows from 97 to 960 distinct photographs. The median support was 638.5 windows and 431.5 photos. Photograph IDs entered only this support count after the model had been frozen.

To test whether spatial order affected the assignments, we sampled 8,192 training windows with seed 76301 and shuffled the 25 low-level integer IDs independently in each window. We verified that all word histograms were unchanged. The assigned cluster changed for 92.42% of windows. The mean confidence dropped from 0.8102 to 0.7487, with lower scores on 61.35% of windows. This tests the hierarchy's sensitivity to layout. It cannot distinguish useful object structure from incidental texture or background correlations. See `diagnostic.json` for the full results.
