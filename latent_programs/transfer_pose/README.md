# Reading and editing a learned part hierarchy

**Three well-chosen RGB views of a calibrated robot preserved almost all of the current edit accuracy of six.** The overlap of predicted and actual changes was 67.3% with three views and 67.4% with six. Independent movements achieved 45.3% with six. Predicting the same edit two frames into the future was substantially harder.

[Motion protocol](PROTOCOL.md) · [Edit follow-up](INTERVENTION.md) · [Camera counts](SUBSETS.md) · [All edit scores](../run/pose_interventions.json) · [Viewer source](viewer.py)

![Current and predicted edit overlap for each of six robots](results.png)

Follow-ups cover [MP4 output from a latent program](VIDEO.md), [mapping poses between robots](RETARGET.md) and [testing the reader on household objects](HOUSEHOLD.md).

## What can be programmed directly?

The general rule is simple enough to write down. Rotate or translate a child in its parent's coordinates. Carry the result with every ancestor. Keep each surface sample attached to its controls and project the transformed surface into each camera with visibility testing. The same [decoder](read.py) and [renderer](../motion/FRONT.md) run for all subjects. The flat control adds each displacement from the rest pose. Both methods have the same individual motions, memberships, quantization and rendering budget.

The missing information is specific to each instance. Which surfaces follow which controls? Where are the axes? Which movement carries the other? Two different mechanisms can produce the same rest image. The [previous calibration](../tree/README.md) supplied movement evidence for these decisions. Each fitted movement uses six signed 16-bit integers. The model also stores membership masks, parent pointers, surface points and appearance. No semantic names or hand-coded link geometry are needed by the decoder.

For xArm at frame 10, the RGB reader returned **[238, 183, 181]**. Set A to 38. The program becomes **[38, 183, 181]**. It applies B, then A, then C. Moving A carries B even though B's value is unchanged. The visible change overlap for this command was 70.1%, versus 24.3% under independent addition. The same three bytes drive every view. A different robot needs its own reference model.

### Which observations did this take?

- **Learn the reference once.** Eight calibrated depth views at rest and after each isolated motion, plus one depth image of a combined motion to resolve uncertain ordering. That is 33 depth maps for a three-control arm or 41 for a four-control quadruped. Eight rest RGB views supply color. These are sufficient counts for this method. We have not established a minimum for learning the reference.
- **Read a new pose.** [RGB inference](COLOR.md) uses silhouettes on a plain background, known camera poses and no depth from the new clip. Each frame is solved independently. Six cameras gave .0181 mean absolute control error on the normalized 0–1 range, versus .0856 for the independently solved flat model. A separate [depth solver](read.py) gave .0198 versus .0790.
- **Reduce the observation budget.** Across all subsets, one, two and three RGB views gave .0956, .0429 and .0237 average error respectively. Three first met the [working tolerances](SUBSETS.md). A bad triple still gave .2513 on Vision 60. A follow-up chose complementary directions from camera rotations alone. Its selected triple gave .0194 and the change overlap reported above. The selected pair gave .0486 and 61.2% overlap.
- **Render or intervene.** Given model ID and a complete pose, the renderer needs zero new images. A partial edit starts with the bytes inferred for that frame. Forecasts use the last three observed codes, extrapolate velocity with half of the discrete acceleration correction, clip to range and requantize.

## Two separate tests

Development used KUKA and A1. The six test robots had appeared in earlier studies. Each received a [new motion sequence and shifted cameras](FRESH.md). All controls moved simultaneously and reversed at least once in frames 0–10. Frames 11 and 12 were withheld. Three query cameras were separate from the observation and calibration cameras. Some azimuths were close. The tests use a fixed base, known cameras and one trajectory per robot. Reference commands, link assignments and simulator transforms are reserved for evaluation, including constructing the reference clicks and counterfactuals.

### 1. Can the program transport a new surface observation?

[Bind](transport.py) frame-10 RGB and depth samples to the nearest surface of the posed reference. Undo the nested transformations, then pose the same samples at a different time. The original [flow tracker](../passive/track.py) also gets RGB and depth. All methods in this test, including the RGB pose diagnostic, use frame-10 depth and color to render. The primary hierarchy and addition rows use depth to read the pose.

| Equal-weight robot mean | Hierarchy | Independent | Flow | Flow with acceleration |
|---|---:|---:|---:|---:|
| Ten steps back, moving links, mm ↓ | 6.79 | 31.59 | 21.82 | — |
| One and two steps ahead, moving samples, mm ↓ | 19.92 | 36.22 | 32.76 | 28.14 |
| Future foreground RGB error ↓ | 14.60 | 17.53 | 15.16 | 15.16 |
| Future silhouette IoU ↑ | .846 | .802 | .816 | .823 |
| New occlusion AUROC ↑ | .910 | .868 | .851 | .884 |
| New occlusion F1 ↑ | .370 | .307 | .311 | .330 |

**Tracking and motion passed.** The hierarchy beat both primary controls on all six robots at lag ten. Mean reductions were 15.03 mm over flow and 24.80 mm over addition. Forecast scoring excludes the 2,048 tracking anchors and pools samples moving at least 10 mm across both horizons. The hierarchy won on five robots against flow and four against addition. Its own velocity-only and stationary controls scored 25.05 and 52.57 mm. Half acceleration beat velocity on only two robots despite the better mean.

**Occlusion remains uncertain.** Intervals for both differences versus flow included zero. F1 is low. The test predicts surface points newly hidden by another link. It does not establish recovery after a whole part disappears.

**Recoloring failed.** A reference click named a moving group. Recoloring samples with the same control membership gave .369 visible IoU, versus .322 for addition and .342 for an equal-size spatial neighborhood. Neither difference cleared the required .05. Starting from a calibration click gave .368. Mean foreground RGB error beat addition on four robots and flow on three.

[Depth choices and costs](../run/pose_fresh.json) · [Measurement code](evaluate.py) · [All motion, visibility and click measurements](../run/pose_results.json)

### 2. Can a byte change produce the correct physical movement?

This separate follow-up uses only the earlier reference surface and colors for rendering. Six RGB views per frame provide the pose. For each control, request byte 217 if its frame-10 estimate is below 128 and 38 otherwise. Reuse that request in the forecast. The [simulator](intervene.py) sets the same control and preserves all other true values. Each model preserves its own other inferred values. The [scorer](compare.py) compares the before and after images of each method with the simulator's change region.

| Method | Current change IoU ↑ | Current RGB ↓ | Future change IoU ↑ | Future RGB ↓ |
|---|---:|---:|---:|---:|
| Leave hierarchy unedited | .000 | 27.39 | .000 | 23.96 |
| Independent, own estimates | .453 | 16.10 | .287 | 18.58 |
| Independent, hierarchy's estimates | .449 | 14.59 | .295 | 17.32 |
| Hierarchy | **.674** | **10.06** | **.357** | **16.23** |

Change means foreground coverage switched or any visible channel changed by at least 32. IoU is the intersection divided by the union of the two change regions. RGB error averages absolute channel differences on the union of the true foreground before and after. All comparisons use a common background of 232. The three cameras, 22 controls and two instants yield 132 comparisons on six robots. Average cameras within each command, commands within a robot and robots equally. Paired 95% intervals resample the six robots 10,000 times. They are descriptive given the small, related sample.

The follow-up cleared its thresholds at both times. The current overlap gain over independent estimates was .221 with interval [.135, .320], winning on all six robots. Holding the inferred codes fixed and changing composition alone also lost accuracy. Mean affected-point error was 6.96 versus 40.32 mm. Excess changed pixels dropped from 92.9 to 48.2 per view. The forecast gain was .070 with interval [−.012, .169]. AlienGo and Mini Cheetah lost overlap. Mini Cheetah dropped from .382 for independent movement to .301 for the hierarchy. The future advantage needs replication.

**Decision.** Keep nested composition and the three-view candidate for new tests. Hold off on scaling. The next test should freeze the camera rule on unfamiliar mechanisms and reduce the isolated motion evidence. This experiment measures reuse across poses and views of familiar objects. It does not show discovery from uncalibrated video, reliable cross-identity control transfer, or generation of new identities.

## Reproduce

Run in `latent_programs` on Linux x86-64 with Python 3.12 for inference, DejaVu Sans for the chart and a separate Python 3.11 environment for the simulator. The checked-in `run/tree_*_fit.npz` weights are reused. The [calibration instructions](../tree/README.md) also describe how to refit them.

```bash
python -m pip install -r joints/requirements.txt
uv venv --python 3.11 cache/rigvenv
uv pip install --python cache/rigvenv/bin/python pybullet==3.2.7 numpy==1.26.4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
robots="kuka a1 panda xarm aliengo laikago cheetah vision"
cache/rigvenv/bin/python -m tree.capture $robots
python -c 'from tree.program import compile_model; from tree.fit import DEV, HELD; [compile_model(n) for n in DEV + HELD]'
python -m tree.probe request
cache/rigvenv/bin/python -m tree.capture --probe $robots
python -m transfer_pose.commands '{"model":"xarm","frame":10,"set":{"A":38}}'

cache/rigvenv/bin/python -m passive.capture
cache/rigvenv/bin/python -m transfer_pose.fresh
cache/rigvenv/bin/python -m unittest transfer_pose.test_fresh
python -m unittest transfer_pose.test_color transfer_pose.test_transfer
python -m transfer_pose.read --fresh --all
python -m transfer_pose.flow
python -m transfer_pose.color
python -m transfer_pose.color --fresh
python -m transfer_pose.color --add
python -m transfer_pose.evaluate --color
cache/rigvenv/bin/python -m transfer_pose.intervene
python -m transfer_pose.compare
python -m transfer_pose.subsets
python -m transfer_pose.directions
python -m transfer_pose.plot
python -m transfer_pose.viewer
```

Open `cache/transfer_pose/viewer.html` offline. Select a robot and joint to compare three scored views. Switch to **Edit in 3D** for an interactive point preview and copy the JSON into [commands.py](commands.py) as above. It writes `cache/transfer_pose/edit.png` and `edit.json` with before and after bytes, parents, quantized transforms and execution order. The CLI uses the scored renderer with an orbit camera. An optional `python -m transfer_pose.check_viewer` test requires Playwright and Chromium. Captures and compiled assets stay local.

**Cost.** The earlier eight-robot fit used about $0.011 at Runpod list price. This study used those frozen weights, local CPU inference and simulation. Additional Runpod spend was $0. No GPU was provisioned.
