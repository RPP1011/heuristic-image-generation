# Reading a calibrated control tree from silhouettes

Once a robot has been calibrated, can six ordinary color images tell us how much each learned control is engaged? This is pose estimation on known robots. The depth-based calibration is specific to each robot.

## Protocol fixed on the original KUKA and A1 clips

Use the previously calibrated [reference model](../tree/probe.py) for each robot, including the earlier ordering probe. That calibration used depth. For each observed frame 0–10 read only RGB images and the camera poses and focal length. Never read the passive depth array, future images, simulator actions or link segmentations for inference. The reference model stays fixed. No temporal propagation or smoothing.

1. Estimate the background as the median border color per image. If any channel differs by more than two levels, count the pixel as foreground. Construct an image of distance to that foreground.
2. Draw a deterministic sample of up to 1,536 active surface points. Project the first 512 under each combination of four fractions per control (0, ⅓, ⅔, 1). Choose the combination with lowest mean robust distance. There are 64 combinations for a three-control arm and 256 for a four-control quadruped.
3. Refine fractions independently in each frame with at most 25 bounded L-BFGS-B iterations. Minimize the mean of √(d² + 9) − 3 over sampled points and cameras, using bilinear distance d in pixels. Differentiate through the projection and [frozen motion chain](read.py). A point already inside the silhouette incurs zero cost. Store each estimated fraction as one byte by rounding 255 times its value.
4. Score mean absolute error against reference fractions after quantization, averaged over controls and eleven observed frames per robot, then equally over six robots. Compare with fixed midpoint code 128, holding the estimated first frame, and the coarse grid without refinement. Report paired bootstrap intervals over robots with 10,000 resamples. The main test uses [fresh trajectories and shifted cameras](fresh.py). Report the original passive clips separately. Neither cohort contributes updates to the model.

On the original development clips, control errors were .0072 for KUKA and .0448 for A1. The two corresponding midpoint errors were .2693 and .2571.

## Results on new movements and shifted cameras

The hierarchy recovered control values to **.0181 mean absolute error** on a 0–1 scale, versus .0981 for the coarse search, .2894 for the midpoint and .4117 for holding the first estimated pose. Refinement improved all six robots. The paired 95% interval for its gain over the coarse grid was .0684–.0909.

After observing these results, we ran an additional matched control. Switch the same decoder to `mode="add"` so each part moves from its rest coordinates and the displacements sum. Independently infer every amplitude from scratch with the same sample, grid, silhouette loss, derivatives for that decoder, iteration budget and quantization. **The hierarchy reduced control error by 78.9%** versus this additive model. All six improved. The paired interval on the absolute reduction was .0433–.0983 using seed 191. Both solvers reported convergence on all 66 frames. A local optimum can still give the wrong pose.

| Robot | Hierarchy | Additive | Hierarchy, coarse only |
|---|---:|---:|---:|
| Panda | .0046 | .0964 | .0979 |
| xArm | .0038 | .1346 | .1015 |
| Aliengo | .0101 | .0547 | .0910 |
| Laikago | .0347 | .0670 | .1013 |
| Mini Cheetah | .0374 | .0826 | .0942 |
| Vision 60 | .0177 | .0783 | .1030 |
| **Mean** | **.0181** | **.0856** | **.0981** |

For example, xArm frame 8 yielded three bytes `[196, 85, 242]`. They decode to [.769, .333, .949] versus reference [.766, .346, .947]. The largest individual error came from Mini Cheetah frame 7. The fourth control read .925 instead of .728. A projected part that stays within another part's outline can receive little corrective signal. The one-sided loss also does not penalize uncovered foreground.

The original passive clips gave .0179 for the hierarchy versus .0999 for coarse search and .2692 for midpoint. These are the same six calibrated robots, each with one trajectory per cohort. Treat the intervals as descriptive. The test assumes a uniform studio background, known cameras, a fixed base, and a previously learned geometry and control range. It does not establish monocular tracking, discovery from RGB alone, transfer of one robot's controls to another, or forecast accuracy.

## Reproduce

Run from `latent_programs` with the cached [calibration](../tree/README.md), [passive clips](../passive/capture.py) and [fresh clips](FRESH.md).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest transfer_pose.test_color
python -m transfer_pose.color --dev
python -m transfer_pose.color --fresh
python -m transfer_pose.color --add
python -m transfer_pose.color
```

The [reader](color.py) emits frame codes, coarse codes, solver traces and errors in [fresh hierarchy](../run/pose_color_fresh.json), [fresh additive](../run/pose_color_add.json) and [original hierarchy](../run/pose_color.json) reports. The `--add` option selects the fresh clips and writes a separate file. To replay a frame, use `robots[name]["codes"][t]` divided by 255 in calibrated control order. The three or four bytes require that robot's frozen reference model.
