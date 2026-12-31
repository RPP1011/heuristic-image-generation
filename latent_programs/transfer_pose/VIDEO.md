# Rendering a latent program to video

The [video command](video.py) writes a silent H.264 MP4 and a JSON trace. It renders every frame independently from one fixed calibrated surface, one control vector and a camera angle. It needs no per-frame reference images or simulator. FFmpeg encodes the rendered frames. A timeline supplies the motion. The system does not learn dynamics from these videos.

| Example | What drives the motion | Frames at 24 fps |
|---|---|---:|
| [Panda arm](arm.json) | Three hand-programmed bytes, then a moving camera | 217 |
| [Folding chair](chair.json) | One byte and a camera move during the hold | 193 |
| [KUKA to xArm](RETARGET.md) | Eleven observed poses read from KUKA RGB, reordered for xArm | 121 |

Each key is an array containing the frame number, camera yaw in degrees and one byte per control in model order. Between keys, interpolate control values linearly and round to bytes before decoding. For the transfer clip, successive measurements are spaced twelve frames apart. Intermediate poses are interpolated in control space. Their speed and timing are for viewing. These clips are demonstrations of programmability. They do not measure forecasting or establish physically correct motion between observations.

For each frame, apply the learned rigid motions from the deepest part to its ancestors. Use one projection scale and offset computed over the entire shot to avoid frame-by-frame zoom. Draw using the [shared point renderer](../motion/front.py) at 128 × 128 and enlarge by 5× with nearest neighbors for playback. Thin parts shimmer and gaps appear in the chair seat. Surfaces hidden during calibration can remain missing. The camera changes expose those errors.

## Replay

Install FFmpeg with libx264. Run from `latent_programs` with the [robot calibration](README.md#reproduce) through the probe capture. The [household cache](../joints/README.md#replay-and-inspect) supplies the four rest RGB and depth views needed for the chair. Saved motion parameters and the eleven source readings are in `run/`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest transfer_pose.test_video
python -m transfer_pose.video cache/transfer_pose/program.mp4 --program transfer_pose/arm.json
python -m transfer_pose.video cache/transfer_pose/chair.mp4 --program transfer_pose/chair.json
python -m transfer_pose.video cache/transfer_pose/retarget.mp4 --transfer kuka xarm
```

Each adjacent JSON file records the input program, control order, parent indices, transforms, camera parameters and each frame's yaw and bytes. The three clips decoded successfully with 531 nonempty frames in total. The scripts and quantized parameters are published. Rendered clips and source assets stay local.

## Inspect one frame

The decoder can render frame 108 first. The timeline looks up two neighboring keys to compute the pose bytes and yaw. Once the shot framing is fixed, every frame can run independently. The current video writer loops over frames. A batch dimension would simply parallelize those calls. Point IDs, rest positions, colors, masks, joint transforms and parent order persist across the entire clip. No point carries a separate value for each time step. Motion prediction would require an additional mechanism to produce the next controls.

After generating the three traces above, run the following commands. Node.js is needed for the optional comparison with Python.

```bash
python -m transfer_pose.video_counts
python -m transfer_pose.inspect_frame --check
```

Open `cache/transfer_pose/inspect.html` locally. The file contains the calibrated models, keys and a [JavaScript renderer](frame.js). It includes no pre-rendered frames. Select a model, seek, change a joint or camera yaw, then reset the pose. The original framing stays fixed, so an extreme manual pose can leave the frame. The JavaScript and Python renderers produced identical RGB bytes at five positions per timeline on this machine. A browser check also reproduced frame zero after jumping to frame 62 and back in all three models.

| Model | Points processed per frame | Pose bytes plus separate yaw | Direct contributors | Strongest needed for 90% |
|---|---:|---:|---:|---:|
| Panda | 9,280 | 3 | 20 | 3 |
| Folding chair | 16,384 | 1 | 16 | 4 |
| xArm | 6,612 | 3 | 9 | 2 |

The last columns give medians over foreground pixels at the first frame, quartiles and last frame at native resolution. They measure positive color weights and exclude indirect effects through visibility. The [counts](../run/video_counts.json) distinguish points processed from points contributing to a given pixel. The byte counts describe the current pose alone. The rest geometry, calibration, motion parameters and part masks also take space. The [photo decoder](../motion/INTERVAL.md#how-many-points-influence-a-pixel) uses a wider interpolation filter.
