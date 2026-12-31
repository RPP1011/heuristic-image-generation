# One command across camera views

The [scene program](program.py) controls persistent groups of quantized 3D samples. A click in view 0 resolves once to a set of point IDs. One tint, rotation or translation affects those same IDs in every new rendering. The [shared renderer](VIEW3D.md) receives the changed codes, camera geometry and no input photos. This is calibrated novel-view synthesis for an observed scene. It still requires source views of that scene and cannot invent a new object.

## Measured behavior

![Per-sequence error, including cases where flat depth wins](transfer.png)

On eight fresh objects, the 64 samples nearest the selected 3D anchor localized the edit better than an equal-size binary subtree on every object. This improved the mean error by **1.55 px** (95% paired bootstrap 0.94–2.24). A constant-depth version remained competitive. The stereo advantage over that control was 2.36 px with an interval from −0.82 to +5.43. The [scale-up criterion](PROTOCOL.md#fresh-3d-follow-up) failed.

| Fresh evaluation, 128 × 128 | Anchor error ↓ | Rendered edit error ↓ | Change within 8 px ↑ |
|---|---:|---:|---:|
| Keep the source coordinates | 26.49 | — | — |
| Flat depth and nearest points | 15.61 | 15.74 | 27.9% |
| Stereo and binary tree | 10.67 | 14.93 | 26.0% |
| Stereo and nearest points | 10.67 | **13.38** | **33.7%** |

The fire extinguisher improved from 13.5 px to 6.1 px relative to flat depth. Perfume worsened from 19.7 to 22.2 px. One motor edit became too faint to detect in both stereo variants. Two thirds of the absolute change still fell outside the 8 px radius on average. Choosing the same point IDs across views is a weaker property than finding independent semantic parts.

**Image quality on the fresh subjects.** Each of the eight new objects had eight source views and four withheld query images. The confidence-weighted stereo renderer improved luminance SSIM on all eight, from .448 to .534 on average (paired gain .059–.120 at 95%). Error in the central square fell from 27.25 to 23.88. Full-frame mean absolute RGB error changed little, from 26.14 to 25.99. Uniform-confidence stereo scored 25.87 and .462 SSIM. Coverage, texture and previously hidden geometry remain weak. These are new sequences from the same preview collection. Camera estimates may use the entire video.

## How to interpret the measurement

- [Initial eight sequences](../run/motion_transfer.json) supplied 48 clicks with 130 eligible projections. The initial stereo tree's 6.26 px anchor error grew to 12.47 px after rendering. Uniform flat depth scored 15.08 px and confidence-weighted flat depth 16.48 px. The interval versus uniform flat included zero. This motivated testing more compact selections.
- [Eight fresh sequences](../run/motion_transfer_fresh.json) supplied 48 clicks and 125 eligible projections. Select the smallest eight remaining videos by compressed size, which favors simpler scenes. The additional video ranges totaled 255,945,936 bytes. The fire extinguisher annotations had duplicate timestamps. Nearest-time selection keeps the first entry in a tie and requires 12 strictly increasing selected times.
- [Evaluation probes](probes.py) use separate segmented point clouds from the pinned uCO3D preview. A z-buffer approximation filters points near the front surface in view 0 and at least two target views. Pick a central click and up to five spatially spread clicks. The editor sees only a source pixel coordinate. Neither the cloud used for scoring nor its target positions enter reconstruction or editing. The supplied points and camera poses are estimates, so visibility and projected target locations are approximate.
- For each target, measure the centroid of absolute change across all RGB channels. Penalize an invisible edit with 128 px when peak summed change is below 8. Use fixed RGB5 deltas (+20, −18, +6). Average projections within each sequence and weight sequences equally. Intervals use 10,000 paired resamples of whole sequences. The run files include source clicks, sequence IDs, view indices, per-edit errors and group paths.

## Write or replay a program

[Example JSON](../run/motion_program.json) applies a conspicuous cyan tint to a cap using 256 samples. This demonstration was chosen after evaluation and is separate from the 64-point measurement. The binary tree splits the coordinate or scaled color channel of largest variance at its median. Its paths contain zeros and ones. A selection such as `@4515/256` names the 256 closest 3D codes to point 4515. For this example, the click at (58, 42) resolves to that selection.

Each command can specify `click` and `budget` in source view 0 or an explicit `path`. Add `"tree": true` for binary selection by click. The optional triples `tint`, `shift` and `degrees` control RGB5 increments, displacement in lattice units and XYZ rotation around the selected centroid. Commands execute in order. IDs remain tied to the original scene. Replaying an empty list restores the base exactly. The rotation and translation interface has synthetic tests. Held-out measurements cover tint only.

From `latent_programs` with the [motion dependencies](requirements.txt) and DejaVu Sans installed, run the following. The last command reads the saved 3D codes and camera metadata without decoding the videos or loading the RGB array.

```bash
export OPENBLAS_NUM_THREADS=1
python -m motion.real
python -m motion.transfer
python -m motion.fresh
python -m motion.transfer --fresh
python -m motion.plot
python -m motion.replay run/motion_program.json
```

The comparison sheets, `replay.png`, `replay.json` and per-scene codes stay in `cache/motion` under the [upstream data terms](https://github.com/facebookresearch/uco3d). The replay trace lists each edited point. No training or rented compute was used for these 3D experiments.
