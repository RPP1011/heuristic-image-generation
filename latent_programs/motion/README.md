# Which parts of motion need training?

[Following one edit across eight observations](THREAD.md) found no clear improvement over chaining adjacent flows on 16 new MOVi-E scenes. The visibility gate failed all six new occlusion returns.

[One byte of motion per point](CROSSING.md) reduced RGB image error by 10.9% across 16 new MOVi-E scenes. The decoder replays compact scene files and exposes point velocities. Grouped edits still drift off target.

[When an edit goes out of view](CLEARANCE.md) follows the same 64 points through a camera turn. More photo edits disappeared and returned correctly, but visible hits fell and moving blockers remain unresolved.

[Short camera tracks](INTERVAL.md) improved geometry and local edits across 144 held-out photo views at fixed scene size. The [frame inspector](../transfer_pose/VIDEO.md#inspect-one-frame) shows how the video demos reuse one surface.

[Moving samples or hiding them](SHIELD.md) compares visibility rules and position corrections. On 15 new MOVi-E scenes, tracking reduced image error by 1.2% without adding codes. Sparse photo views yielded too few usable tracks.

[When should an edit disappear?](RETURN.md) Adding two bytes of surface direction and testing depth improved successful hide-and-return edits from 7 to 59 of 181 on eight new subjects. Most failures still involve a visible tint on a hidden surface.

[**Use short tracks for a single click**](ORBIT.md) compares the same renderer on 12 more subjects. Pooling 29 local tracks reduced error by 31% versus the stereo rule and 13% versus tracking one point. The second-view recommendation failed to beat simpler choices.

[**One click or two?**](ANCHOR.md) On eight new uCO3D subjects a simulated second correspondence reduced tint error from 10.37 to 3.52 pixels. An automatic patch matcher failed. The same quantized codes support [direct replay](anchor_replay.py) of an address in four new views.

**Use a fixed tracker and store the measured displacement.** On 16 fresh MOVi-E clips a two-frame, zero-training rule reduced moving-object prediction error by 27.8%. A separate learned switch among six simpler forecasts gave a negligible gain on the development set. The most useful next experiment is to group reliable tracks into parts and carry the same edit through a disappearance and return.

## Follow-up experiments

- [Still image generation](../stills/README.md) compares six renderers on fixed part programs and tests an RGB stereo revision on uCO3D.

- [Passive motion](../passive/README.md) compares temporal and spatial grouping while multiple joints move together. [Depth weighting](FRONT.md) measures edit spill and missing foreground on quantized articulated points.

- [Articulated object study](../joints/README.md) uses two positions of each object to discover its moving component and transfer a motion command to new views.
- [Depth ordering](VISIBILITY.md) checks whether a surface will be hidden next frame. [Same-category matching](INSTANCES.md) controls the reference scene and restricts the choice to objects in the same category.
- [Revised point renderer](RESOLVE.md) compares local depth and color weighting on fixed point clouds.

- [One 3D edit across camera views](TRANSFER.md) includes the command format, per-scene comparisons and replication on eight fresh identities. [The 3D renderer](VIEW3D.md) synthesizes withheld viewpoints using one quantized cloud per scene.
- [Temporal groups](PERSISTENCE.md) test whether learned neighborhoods improve four-step tracking. [Occlusion prediction](OCCLUDE.md) compares motion with a simpler image-edge control.
- [Isolating identity](ISOLATE.md) shows how the background can change the result of a color-based retrieval test.

## What can be written directly?

For a point with known depth and camera pose, unproject the pixel, apply a rigid transformation, then project into the new camera. [These equations](geometry.py) need no training. Under constant velocity the weights on the current and previous positions are simply +2 and −1. Two matched observations determine displacement. A third can measure the change in velocity. A fourth can test that forecast.

Three non-collinear 3D points matched perfectly across two instants determine a proper rigid transform. [The solver](support.py) uses a 3×3 singular value decomposition. This assumes a common rigid part and a metric coordinate system. Two ordinary photographs alone do not provide either guarantee. Two calibrated views with parallax and reliable matching allow triangulation of shared visible points. Extra observations are necessary for unseen surfaces. The orientation of a hidden hinge may require motion that excites the joint.

A useful small capture set would vary one factor at a time. Include an orbit of a stationary subject, independent subject motion against a fixed background, two parts moving together and then separating, and an occlusion followed by a return. Repeat the same identity in another setting and use lookalikes in the same setting. This is a coverage proposal. The pilot establishes no universal training-set minimum.

## Two RGB frames and two bytes per cell

[OpenCV Dense Inverse Search](match.py) estimates where a current pixel was in the preceding frame. Negate that backward displacement and continue it one frame. The original Lucas–Kanade (LK) tracker uses up to three frames, a robust affine camera estimate, neighborhood smoothing and damped acceleration. Neither tracker fits weights on MOVi-E.

| Dynamic-object endpoint error, pixels ↓ | Original fixed rule | LK velocity | Dense velocity | Dense cell average |
|---|---:|---:|---:|---:|
| Development, 31 clips | 2.788 | 2.922 | 2.347 | 2.348 |
| Fresh, 16 clips | 3.045 | 3.219 | **2.198** | 2.207 |

Dense velocity beat the original fixed rule on 14 of 16 fresh clips. The mean paired reduction was 0.847 px with a 95% bootstrap interval of 0.387–1.472 px. On the 142 points with likely occlusion, error fell from 2.802 to 1.999 px. This measures displacement of points that become hidden. The tracker does not forecast visibility. [Per-clip results](../run/motion_match.json)

[Store](edit.py) the horizontal and vertical offsets in signed 8-bit integers at quarter-pixel precision, clipped to −32 through +31.75 px. The 32×32 grid costs 2,048 bytes. The offsets are per-frame state. An edit can be routed to a cell before seeing the next image. Applying it uses the next image's existing codec grid. It changes only the three 5-bit color components and records their previous values.

| Location of the next 4×4 cell | Exact hits ↑ |
|---|---:|
| Keep the current cell | 32.6% |
| Original tracker | 49.5% |
| Dense velocity | 56.2% |
| Two-byte dense velocity | **56.7%** |

This exploratory reuse of the 16 clips scored 3,641 in-bounds, apparently visible moving points. The paired gain over the original was 7.15 percentage points (95% interval 2.79–11.27). The small difference between float and quantized versions can arise at cell boundaries. Tracking still misses about 43% of edits. [Edit evaluation](../run/motion_edit.json) · [Four example traces](../run/motion_examples.json)

For example, on clip 139 at frame 2 the fixed baseline kept the edit at (15, 5). The compressed motion was (−2.50, +7.75) pixels, which moved the edit to (14, 7), the correct target. On clip 350 it missed by one cell. These are single-step edits on observed frames. The project still needs persistent identity, multi-frame edits and generation of new views.

## What did fitting buy?

The [protocol](PROTOCOL.md) set a 5% threshold before the first fit. The RGB-only switch used the first 1, 3 or 10 training clips, in order, with six disjoint four-frame windows each. Each 4×4 patch contributes an error for each forecast, measured by mean absolute RGB difference at the predicted next location using bilinear sampling and replicated borders. There are 61,440 correlated patch observations at ten clips.

[The switch](forecast.py) indexes 54 contexts by the number of reliable links, speed relative to the estimated camera, disagreement with the neighborhood median and change in velocity. It chooses the least cumulative cost after adding 32 to each alternative to the robust rule. The [artifact](../run/motion_policy.npz) stores counts, six loss sums and a one-byte choice per context at each training size. Unseen contexts use the robust rule.

| RGB-only method | Dynamic error ↓ | Likely occluded ↓ |
|---|---:|---:|
| Robust fixed forecast, best of six | 2.788 | 2.802 |
| One training clip | 3.651 | 3.351 |
| Three training clips | 2.851 | 2.845 |
| Ten training clips | 2.785 | 2.821 |

The 0.12% reduction at ten clips missed the threshold. The 95% paired interval spanned −0.005 to +0.012 px. No scale-up. Photometric matching can reward similar-looking surfaces even when the original point becomes hidden. Also, the training objective covers the entire image and the primary evaluation focuses on moving objects. [Results and all six controls](../run/motion_pilot.json)

## Separating observation from mechanics

The following diagnostics use simulator measurements on the same 31 development clips. No annotations went into fitting. The first two rows use past and present depth and camera pose, with camera motion extrapolated. The remaining rows are post-hoc probes of privileged information. Each uses the same dynamic endpoint metric.

| Information supplied | Error ↓ |
|---|---:|
| Known camera history and depth, stationary world | 4.334 |
| Add RGB residual motion | 2.928 |
| True object membership for median pooling of valid LK tracks | 2.214 |
| One central simulator match per instance | 1.768 |
| Median of three simulator matches | 1.709 |
| Three matches, depth, camera and rigid transform | 1.574 |
| True past displacement at every query | 1.375 |

The sparse probes use instance masks at both times and dense simulator backward flow to find eligible supports. They exclude the evaluation lattice, select a central sample, a distant second sample and a third that maximizes triangle area. They use the original forecast where a triangle is unavailable (13 of 7,706 points). They consume far more information than three arbitrary clicks. Only the rigid version additionally needs depth and poses. Invalid surface matches, spinning bodies and collisions can all break extrapolation. [Diagnostics](../run/motion_support.json)

A separate check used the known next camera pose only for calibration. Even that projected stationary-world model produced 0.312 px mean error on objects tagged initially static. Objects tagged static at setup can subsequently move.

**Grouping remains open.** On 8,019 equal-distance choices of which neighbor shares a dynamic anchor's instance, quantized color scored 71.3%, LK residual motion 55.1%, their fixed combination 68.9% and adding spatially shifted motion 70.7%. Labels defined the choices and checked answers. The motion cue in this particular combination did not help.

## A real-video shortcut

[Eight uCO3D sequences](real.py) contributed 12 time-spaced frames each. Every sequence shows a different category. At an offset of six samples, median camera-axis separation was 63.9°. Query each view against all eight sequences at the target index, with ties scored fractionally. A full-frame color histogram identified the sequence 99.0% of the time. Using only a 16-pixel outer rim still scored 95.8%. Spatial detail scored 50.0% and SIFT on decoded frames scored 15.2%, against 12.5% chance. The rim can include the subject. These scores cannot establish viewpoint-invariant object identity. [Query traces](../run/motion_identity.json)

## Reproduction

Run from `latent_programs` in a separate Python 3.11 environment. The fit used Runpod with [these versions](requirements.txt). Additional local diagnostics used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and the same OpenCV 4.11. The contact sheet needs DejaVu Sans. Public inputs remain in the ignored cache.

```bash
python -m pip install -r motion/requirements.txt
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s motion -t .
python -m motion.source
python -m motion.pilot
python -m motion.support
python -m motion.match
python -m motion.edit
python -m motion.examples
python -m motion.real
python -m motion.identity
```

The first fit required a single Runpod CPU worker at $0.28/hour. From creation to confirmed stop was approximately 92 seconds, about $0.0072 at list price. No itemized billing record was available when checked. A temporary download path collision was fixed before fitting. The worker exited. Other comparisons used local CPU inference with fixed rules.

Use [Kubric MOVi-E](https://github.com/google-research/kubric/tree/main/challenges/movi) 128×128 v1.0.0, train shard 0 and test shards 0–2. Shard hashes are pinned. The third shard first enters in `motion.match`. The contact sheet in `cache/motion/edits.png` takes one moving example per hit/miss combination from distinct clips in dataset order. The [uCO3D preview](https://huggingface.co/datasets/facebook/uco3d/tree/56f6662a6aada86f8da7a6087330ba46e7e48dd3) uses range reads of the smallest video per sorted stratum. This favors smaller videos. Frames are resized to squares. See [upstream terms](https://github.com/facebookresearch/uco3d).

All MOVi-E metrics average within scene before averaging scenes. Intervals resample whole scenes 10,000 times. The grid uses pixel (4x+2, 4y+2) for evaluation. LK tracks half a pixel up and left of this point. DIS uses the exact sample, and the cell-average control checks sensitivity. A change of instance ID at the rounded true destination flags likely occlusion. This misses self-occlusions and can misclassify boundaries. Exits are excluded from visibility comparisons. Ground truth is used for scoring and the explicitly separated simulator probes.
