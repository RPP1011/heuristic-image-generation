# Fresh passive clips

[Capture script](fresh.py) · [Metadata checks](test_fresh.py)

The eight clips reuse the same robots, URDFs, joint selections and anonymized control order as [tree.capture.setup](../tree/capture.py). They exercise transfer to different motion and camera angles on known assets. They do not measure transfer to unfamiliar robot designs.

## Motion

Each robot gets one deterministic 13-frame clip. The random seed is 84721 plus its position in `tree.capture.NAMES`. For each control draw speed uniformly from 0.39 to 0.52 and two independent phases uniformly from −π to π. Sample at integer times from 0 through 12 using

```text
theta(t) = phase + speed × (t + 0.5 × sin(0.72 × t + timing))
q(t)     = 0.5 + 0.45 × sin(theta(t))
```

Every control stays in [0.05, 0.95]. Reject a clip if any control changes by less than 0.001 on any step or fails to reverse at least once in the observed segment. All controls move together. The simulator records reference transforms at all-zero action without rendering an image at that pose.

## Cameras and files

TinyRenderer uses the previous focus, distance, pitch, 45° field of view and clipping planes. Both camera sets rotate by +30° in azimuth. The six observation yaws are 35°, 170°, 305°, 80°, 215° and 350°. The three query yaws are 56°, 177° and 294°. No azimuth repeats between these sets or matches any of the eight earlier calibration or three earlier query azimuths. Some angles are close, so view changes alone should not be interpreted as large extrapolations.

Each robot has three local files in `cache/transfer_pose`.

- `<name>_sensor.npz` contains six 192 × 192 depth views per observed frame 0–10, camera-to-world poses and scalar focal length in pixels. Depth is optical-axis distance in millimeters with zero background.
- `<name>_rgb.npz` contains matching uint8 RGB views, ordered by frame then camera.
- `<name>_eval.npz` is for scoring only. It retains [the passive evaluation schema](../passive/capture.py). The nine 128 × 128 views are arranged by frame 10, 11 and 12, then by query camera. Frame 10 checks a new view of the last observation. Frames 11 and 12 are future views. The additional `query_z` gives aligned uint16 millimeter depths with zero background. `transforms[t,l]` maps a world point on link `l` at frame 10 to frame `t`. The additional `rest_to_frame[t,l]` maps the same link from zero action to frame `t`. Both are 4 × 4 matrices applied to homogeneous column vectors and include the fixed base at index zero.

## Reproduce

From `latent_programs`, use PyBullet 3.2.7 and NumPy 1.26.4 on CPU. The cached schema comparison also requires the earlier passive clips.

```sh
OPENBLAS_NUM_THREADS=1 cache/rigvenv/bin/python -m transfer_pose.fresh
OPENBLAS_NUM_THREADS=1 cache/rigvenv/bin/python -m unittest transfer_pose.test_fresh -v
```

All 24 files passed schema checks. All 528 observed depth maps were nonempty. Checks covered camera separation, reproducibility, action ranges, reversals and consistency of the two transform conventions. No prediction metrics were computed during capture checks.
