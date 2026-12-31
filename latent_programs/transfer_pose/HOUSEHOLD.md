# Does the pose reader work off the robot bench?

Reuse the unmodified [robot RGB estimator](color.py) on ten [PARIS/SAPIEN objects](../joints/README.md) from ArtGS. Each object supplies its existing four-view depth calibration, represented as a single moving set with one rigid-motion code. No robot geometry, mask or control value is copied to a household object.

## Fixed test

For each of the two known endpoints per object, keep the three camera partitions disjoint.

- Reconstruct the frozen calibration from depth views 0–3 and verify the point-order digest against the original fit.
- Read the unknown fraction from RGB in views 4–9, using the supplied camera matrices and focal length. Adapt only the pixel coordinates and resolution to the robot convention. Neither alpha nor depth enters this read. The reader accepts an eleven-frame array and solves each frame independently. Broadcast the same six images into those slots and require identical answers. Count this as one estimate.
- Score absolute error relative to the endpoint (0 or 1) and classification at the half-range threshold. Also project the predicted pose into views 10–11 and compare its point silhouette to the image alpha at 128 × 128. Use the same rasterizer for every method. Reference alpha is restricted to evaluation.

Compare the robot's continuous fit with its unrefined grid, fixed rest, fixed middle byte 128, and a two-choice lookup that evaluates the same silhouette cost only at 0 and 1. This last control is explicitly told only endpoints occur. Include all failures. Average endpoints equally per object, then average objects equally. Report the historical eight-object evaluation group separately from the laptop and drawer that originally informed depth calibration. Do not tune on any object here.

## Results

The frozen reader picked the correct side of halfway for all 20 observations. So did the four-level grid and the simple binary comparison. **There is evidence for recognizing which calibrated state an object is in, and no evidence here that continuous refinement helped.** Both poses were already represented in calibration. Only the viewpoints changed.

| Method | Fraction MAE, all ten | Held-camera silhouette IoU, all ten | Fraction MAE, historical eight | Held-camera IoU, historical eight |
|---|---:|---:|---:|---:|
| Fixed rest | .500 | .754 | .500 | .737 |
| Fixed midpoint | .500 | .722 | .500 | .701 |
| Binary lookup | .000 | .819 | .000 | .803 |
| Four-level grid | .033 | .821 | .042 | .805 |
| Frozen continuous reader | .040 | .821 | .047 | .805 |

| Object | Read at start (target 0) | Read at end (target 1) | Held-camera IoU |
|---|---:|---:|---:|
| Laptop | .000 | 1.000 | .864 |
| Drawer | .000 | .961 | .905 |
| USB | .000 | .992 | .865 |
| Utility knife | .314 | .635 | .688 |
| Folding chair | .000 | 1.000 | .734 |
| Refrigerator | .000 | 1.000 | .900 |
| Oven | .004 | 1.000 | .877 |
| Scissors | .000 | .988 | .739 |
| Stapler | .000 | .992 | .795 |
| Washer | .000 | .953 | .841 |

The utility knife illustrates why classification alone is insufficient. The readout covered only .322 of the expected unit range. Even perfect endpoint selection would leave errors in the underlying geometry and motion calibration. The silhouette metric also rewards the stationary body. Each point covers a 3 × 3 pixel neighborhood at evaluation resolution.

The transferable component is a way to read fractions of previously calibrated movements from six registered, clean-background images. It requires a separate moving mask and motion code for each object. A single control has no parent relationship to test. This experiment cannot demonstrate transfer of robot poses themselves, discovery from scratch, performance on real backgrounds, or recovery of intermediate household states.

## Replay

From `latent_programs` with the existing [four-view fits and depth cache](../joints/README.md) and [RGB cache](../joints/PHOTO.md), run locally.

```bash
python -m unittest transfer_pose.test_household
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m transfer_pose.household
```

[Source](household.py) · [Per-view scores and solver traces](../run/pose_household.json)
