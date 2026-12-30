# Scale transfer

**Question.** Does it help to know whether a neighboring feature came from a finer or a coarser view?

The four views, 4,100 candidate sites, original within-view context and labels stay fixed. For each candidate, look at its center and eight offsets at each of two radii (2 and 4 target-grid steps). Project each location to each of the three other views using normalized image coordinates. Round to the nearest grid site, dropping invalid sites. Repeated source sites at distinct displacements retain separate votes.

**Primary model.** In the 320 discovery images, a neighboring ID votes for the mean centered feature vector observed at the target, independently for L0 and L1. Each table is indexed by displacement, source ID and whether its view is coarser or finer. Divide summed embeddings by count plus 32. Average available transfers on each ring, counting the aligned center as its own ring. Standardize each block with the mean and root-mean-square vector length from 100 sampled sites on each discovery image. Append 3 × 56 coordinates to the earlier 224. Fit the same ridge rule on all sites of 58 calibration cars.

**Controls.** `tied` pools the two transfer directions with 64 pseudocounts and the same 392-dimensional readout design. It retains multiscale information from geometry and source appearances. `reversed` swaps which transfer table is applied and freezes the primary weights. `baseline` replays the earlier 224-D ridge. None of the methods infers a continuous object scale or pose.

**Independent diagnostic.** Mean squared Euclidean error predicting the target embedding from other views only, across 80 held-out discovery images. Lower is better.

| Radius | Primary | Tied |
|---|---:|---:|
| Aligned | 1.232 | 1.277 |
| 2 | 1.326 | 1.374 |
| 4 | 1.595 | 1.632 |

The views share pixels. This diagnostic tests consistency across views. Wheel performance needs the separate mask evaluation.

## Replay

Use the wheel_relations working directory with the original models, masks for calibration, populated ID caches, and round2/blind.json. Run the following from the directory containing relations.py.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round2/scale/scale.py fit
python round2/scale/scale.py validate
python round2/scale/scale.py predict
python round2/scale/trace.py
python round2/scale/trace.py 7713
```

Skip fit to use the supplied `transfer.npz`. The final command traces the primary peak from each source ID through a signed scalar contribution. Positions use normalized x, y and source view width. Displacements use target lattice steps in y, x order. The prediction code checks projected scores against full vectors. The trace audit compares baseline coordinates with the archived predictions and checks all primary scores individually.
