# Do neighboring cues agree?

For each frame the model selects the largest score on the same 4,100 full-frame candidate sites as the earlier wheel experiment. The score is a weighted sum of explicit visual terms. It gives a point, with no calibrated confidence or rejection threshold.

## What was tested

The 320-image discovery fit already supplied the mean-centered L0 and L1 embeddings in `learned.npz`. Each candidate has a center and up to 24 neighbors in the same view, at eight directions and three lattice radii. Missing neighbors contribute zero. Angular offsets include diagonals with longer Euclidean distance. The model receives no absolute coordinate, vehicle crop, handcrafted circle or wheel geometry. Image boundaries can still be inferred indirectly from missing context.

- **additive** gives each of the 25 positions its own linear weights on 24 L0 and 32 L1 coordinates, for 1,400 coefficients. This baseline retains direction. It differs from the earlier additive model which averaged predicted center embeddings within rings.
- **primary** adds the dot product between the centered embeddings of each unordered pair of sites in a nine-site ring, including its center. There are 36 pairs per ring, three rings, and two embedding levels. All 216 terms have distinct learned weights. For example, a positive coefficient on an L1 pair rewards compatible features at those two offsets. There are no cross-level or cross-ring products.
- **tied** uses the same interaction terms but constrains their weights to two groups per ring and level. All eight center-to-neighbor coefficients coincide, as do all 28 neighbor-to-neighbor coefficients. This is a 12-dimensional orthonormal subspace of the interaction coefficients. The regularization cost for any given tied weight vector stays the same as in primary.

Primary versus additive asks whether interactions help. Primary versus tied asks whether their specific geometry matters. Explicit interaction features add degrees of freedom. With only 58 annotated frames, apparent gains or losses may reflect sample variation or overfitting.

## Calibration and verification

All arms use exactly the same sites from 58 car calibration frames. Include all 1,021 positive sites and a fixed sample of 29,719 negatives (independently sampled with probability 1/8, seed 618). Give negatives weight eight and positives weight one. Center the design and response by their weighted means, and leave the intercept unpenalized. Every arm uses the same ridge penalty of 1,746.389, one quarter of the additive design's mean Gram diagonal. Fitting a label readout requires wheel masks. No other labeled data trained this branch.

The inference code precomputes lookup tables for the additive weights and pair similarities. In each cohort it compares a sample of optimized scores against a dense feature calculation. `trace_pairs.py` independently computes each contribution in double precision at a saved peak and asserts agreement within 0.000001.

## Run

From the extracted wheel relations directory with the prior Python dependencies, `learned.npz`, `groups.json`, calibration `targets.json`, and the corresponding original and blind caches present, run

```bash
PYTHONPATH=. python round2/context/context.py
PYTHONPATH=. python round2/context/trace_pairs.py 7713
```

The training command generates `weights.npz` and `predictions.json` inside this folder. If `round2/blind.json` is absent, the program writes the original 743 cases and exits. With the file present, the `--resume` flag appends missing blind IDs to saved predictions without retraining. The predictions are indexed by image ID and method with normalized x, normalized y, view width, and raw score. `trace_pairs.py` only requires the ID's cached grid, frozen embeddings, predictions and weights. Use `--method tied` or `--method additive` to inspect a control. The offset convention in the trace is (dy, dx) in lattice steps. Results and evaluation belong to the common round-two comparison.

For the complete 1,043-frame run, `PYTHONPATH=. python round2/context/verify.py` checks the full list of IDs, candidate geometry, calibration scope and tied-weight constraints, and reconstructs twelve saved peaks across the four evaluation groups. The recorded largest absolute discrepancy was 2.18 × 10⁻¹⁰ or less. The included `trace7713.json` illustrates the primary score breakdown without requiring local caches.
