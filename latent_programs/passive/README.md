# Can we learn an editable part by watching it move?

**Longer tracks helped distinguish parts compared with the last frame pair. Simply grouping nearby points was stronger on average.** The passive method failed both [prespecified tests](PROTOCOL.md). Keep the improved renderer and hold off on scaling the grouping algorithm.

[Motion and edit results](../run/passive_results.json) · [RGB-only experiment](RGB.md) · [Track audit](../run/passive_audit.json) · [Occlusion forecasts](../run/passive_visibility.json) · [Interactive inspector source](viewer.py)

![Motion error and part overlap for each robot](results.png)

The [transfer study](../transfer_pose/README.md) reuses the earlier calibration to read simultaneous motion and test physical edits on new trajectories.

## What the model sees

The [isolated motion study](../tree/README.md) provided an independent movement for each joint. Here three or four joints move together. Each follows a different smooth curve. The model gets 11 RGB and depth frames from each of six calibrated cameras. It predicts two future frames in three other cameras. No joint commands, names, part labels, meshes, simulator poses of links or future pixels enter discovery. A separate [RGB-only rule](RGB.md) works without depth or camera calibration.

[PyBullet](capture.py) supplies new clips of existing robot designs. Each clip has its own fitted parameters. Development used KUKA and A1. The six other designs had previously appeared in separate experiments. We held out these six clips during method development. This is a small simulation test with clean depth, a fixed base, static cameras and a plain background. It does not establish transfer to real video or zero-shot control on new identities.

1. [Track](track.py) 2,048 anchors backward from frame 10. DIS optical flow proposes pixel correspondences. Discard large forward/backward discrepancies and jumps, lift correspondences using depth, then pool nearby displacement vectors across cameras with smaller weights for outliers. Store the observed positions and updates at millimeter resolution.
2. [Fit](learn.py) 96 surface patches by farthest-point sampling. Join nearby patches by the extra residual when fitting them with one proper rigid motion per past frame instead of two. Normalize by multiplying the increase in squared error by the sum of the inverse patch sizes and taking the square root. Stop above 12 mm. The six robots yielded 6–28 groups. This binary merge tree records the formation of groups. It does not infer causal parent joints.
3. [Forecast](program.py) each surviving group with the rigid step from frame 9 to 10, repeating it for the second future frame. Store one rotation vector in tenths of a degree and one translation in millimeters, six signed 16-bit integers. Each 12-byte step needs the anchor map, point geometry and appearance. The fitted files in `run/passive_<robot>.npz` include the competing assignments, their commands and the merge trace. Log columns contain the two children, merged node, anchor count and discrepancy in meters.
4. [Score](evaluate.py) on the remaining untracked samples of frame 10. Assign them to the closest anchor. This holds points out of group fitting, while the flow preprocessing uses all images. The generator projects one predicted point cloud from three cameras with the same [six-byte point decoder](../motion/FRONT.md) and no copied image layers. All methods have the same source colors, target cameras and rendering budget.

## Test results

| Method | Moving error, mm ↓ | All points, mm ↓ | Part IoU ↑ | Edit IoU ↑ | RGB error ↓ |
|---|---:|---:|---:|---:|---:|
| Still | 35.36 | 12.44 | — | — | 16.73 |
| Nearest raw displacement | 19.54 | 5.66 | — | — | 13.02 |
| All 96 patches | 19.01 | 5.39 | .162 | .109 | 12.91 |
| Spatial groups | **18.52** | 5.37 | **.344** | **.260** | 12.88 |
| Rigid groups from last pair | 19.31 | 5.46 | .165 | .134 | 12.94 |
| Shared translation across history | 19.36 | 5.47 | .204 | .167 | 12.98 |
| Rigid groups across history | 18.86 | **5.29** | .305 | .220 | **12.77** |

The last four rows share the same group count on each robot. Only the merge criterion changes. The 3D error on samples moving at least 10 mm pools both forecast horizons within each robot, then averages robots equally. The first Mini Cheetah horizon had only one qualifying untracked sample. Mini Cheetah also did worse than staying still. The 36 generated images are correlated within robots. RGB error averages absolute channel differences on reference foreground.

Full history reduced moving error by 0.45 mm versus the last pair, with a paired 95% interval of 0.07–0.80 mm across robots. Against spatial grouping the difference was −0.34 mm (−1.97 to +1.37). The RGB advantage over spatial grouping was also uncertain at 0.10 intensity levels (−0.41 to +0.62). The 10% forecast improvement target was missed.

For each moving link group with at least 30 evaluation samples, choose a point near its centroid and ask which other points belong with it. This is a favorable click location chosen by the evaluator. Only the point enters selection. Link groups share the same reference transform sequence within numerical tolerance. Measure 3D IoU on untracked samples. Recolor the selected points pink, then measure overlap of visibly changed pixels with that group's visible target pixels. A change must reach 32 intensity levels in at least one channel. Empty unions are omitted. The 22 clicks cover all six robots. The full history improved 3D IoU by .140 over the last pair but lost .039 to spatial groups. It won on three of six against spatial grouping, missing the required four wins and .05 gain.

**RGB alone** reduced 2D motion error from 3.33 px for stillness to 2.11 px with DIS. Farnebäck scored 2.17 px. The advantage of DIS over Farnebäck was uncertain. These are image-plane endpoints, not estimates of 3D structure.

## Diagnostic checks after the main test

- [Drift and fragmentation](audit.py). Mean tracking error on anchors attached to movable links rose from 3.5 mm at one frame to 21.1 mm at ten. Error on stationary links stayed under 0.1 mm. A moving part intersected 4.86 inferred groups on average. An arbitrary uniform click within each part gave expected IoU .255. Even the best individual group selected using ground truth would score only .341. Permitting an oracle to combine groups raises the upper bound to .585, or .843 using the 96 original patches. Those bounds are diagnostics only.
- [Query-dependent grouping](query.py). Keep the same motion forecast for all four selectors. Check whether distances to nine anchors near the selected point remain stable. [Join](select.py) nearby consistent points with an 18 mm tolerance. This yielded .361 part IoU, but the same number of nearest points yielded .413. [Scores](../run/passive_queries.json) average views within each request, so visible overlap can differ slightly from the primary view-first average. The inspector uses these fixed forecasts.
- [New occlusions](visibility.py). Score only points initially visible in a withheld camera, on the correct link and within 15 mm of its depth. For each future view, keep clearly visible points or those now over 30 mm behind a different link. Rank by distance behind the predicted front sample in the same pixel. Mean AUROC was .906 versus .906 for raw motion, .913 for 96 patches, .849 for spatial grouping and .789 for stillness. With a 30 mm alert threshold only 787 of 7,473 alerts were correct, out of 948 occlusions across 106,116 correlated observations. A high ranking score still leaves many false alarms. The [extra reference depths](reference.py) are used only for this check.

The separate [renderer comparison](../motion/FRONT.md) kept the original isolated-motion trees unchanged. Local depth weighting increased silhouette IoU from .631 to .838 and visible edit IoU from .401 to .533 across 54 held-out images. Excess edit pixels fell 66%. Narrower support also lost some valid foreground on all six robots. Both `passive.replay` and `tree.replay --renderer front` can use this decoder.

## Replay

From `latent_programs`, use Python 3.12 for the experiment and the Python 3.11 simulator environment from the [nested control study](../tree/README.md#reproduce). Use DejaVu Sans for the plot.

```bash
python -m pip install -r joints/requirements.txt
uv venv --python 3.11 cache/rigvenv
uv pip install --python cache/rigvenv/bin/python pybullet==3.2.7 numpy==1.26.4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
robots="kuka a1 panda xarm aliengo laikago cheetah vision"
cache/rigvenv/bin/python -m passive.capture
cache/rigvenv/bin/python -m passive.reference
python -m unittest passive.test_passive passive.test_rgb motion.test_front
python -m passive.track $robots
# Optional refit to replace the included parameters
# python -m passive.learn $robots
python -m passive.evaluate
python -m passive.rgb
python -m passive.audit
python -m passive.query
python -m passive.visibility
python -m passive.plot
python -m passive.viewer
python -m passive.replay '{"model":"xarm","group":6,"steps":2,"rgb":[255,0,125],"yaw":110}'
```

Open `cache/passive/viewer.html` offline. All three columns show the same forecast time from different cameras. The last row is the withheld reference. Switch among 22 test points, four selection rules and two forecast times. Only the display is cropped. All scores use full 128 × 128 frames. No arbitrary editing is performed inside the inspector. The [JSON replay](replay.py) supports a new tint, camera yaw, step count and an optional six-integer `code` replacing the specified motion. It writes `cache/passive/replay.png` and a decision trace in `cache/passive/replay.json`. For xArm group 6 the fitted step is `[9,-3,24,-3,9,0]`. Giving six zeros holds that group still. Other groups continue to move.

One bounded eight-vCPU Runpod job fit all eight models, using only the quantized anchor tracks. The archive checks passed and the worker stopped after about 69 seconds at $0.28/hour, approximately **$0.0054** at list price. This is an estimate. Capture, fixed flow, evaluation, renderer work and inspection ran locally on CPU. No GPU was needed. Simulation assets, cached clips and generated viewer files stay local.
