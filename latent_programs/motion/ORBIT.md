# Resolving a photo edit by following nearby points

[Protocol and frozen hashes](ORBIT_PROTOCOL.md) · [Per-click decisions and scores](../run/motion_orbit.json) · [One-click replay](orbit_replay.py) · [Previous two-click result](ANCHOR.md)

**Use the nearby tracks when calibrated video is available.** On 12 new uCO3D subjects, automatically placing one tint by tracking a neighborhood reduced rendered error from 19.25 to 13.28 pixels. A single track with identical video access scored 15.26. This passed the two primary comparisons. Fewer vanishing edits account for much of the improvement. An independent attempt to select a better second camera for a manual correspondence failed.

![Edit error on every new object for stereo and two temporal methods](orbit.png)

## What is learned from the video?

The input is a pixel in source frame 00 and a short calibrated recording of a static scene with a moving camera. In the example below, the existing stereo rule places a pot edit at `!756a83/64`. Sixteen local tracks contribute evidence. One track ending at interval index 13 supplies the selected depth. The new address is `!756791/64`. The same 64 closest point IDs to that center receive the tint in every camera. These addresses refer to different sets in the same scene. They contain three coordinate bytes plus a sample count. The scene, camera, edit operation and optional decision log are separate.

1. [Build the shared scene](VIEW3D.md) from the same eight calibrated 128² RGB views as before. The representation holds at most 16,384 six-byte codes. For the initial estimate, take the [near-depth vote](anchor.py) from codes around the click. This is also the fallback for uninformative motion.
2. [Decode](arc_data.py) the annotated frames from 00 through 01, inclusive. The new subjects supplied 20 or 21 frames each. All precede the first withheld view. Check that the endpoint video indices and downsampled grayscale images agree with the existing sources. Track on 512² grayscale frames while expressing coordinates in the original 128² system. No extra video is needed to render a saved address.
3. [Track](arc_track.py) the 29 integer offsets within three pixels of the click with pyramidal Lucas–Kanade flow. Stop each track at a bad forward or backward step. For each prefix of at least three steps, estimate one distance along its starting camera ray. In another camera, the coordinates of a point on that ray are linear in this distance. Multiplying the measured image coordinates by predicted axial depth gives two linear constraints per frame. Solve their scalar least-squares system by cumulative sums. This uses camera calibration and measured RGB motion, without reference depths.
4. Prefer tracks whose image positions respond strongly to a change in depth and whose ray fits have low residuals. Use the best valid prefix per track. Weight by fit quality and a Gaussian of image distance, then apply the weighted 30th percentile depth to the **original click ray**. This biases against background leakage. If total weight is below one, keep the stereo estimate. Quantize the result on the same 256³ lattice and pass it to the [existing generator](locked.py). The code records the support count, chosen offset index, last tracked frame index, fit residual, parallax score and decision. This is local geometric inference with fixed rules. No shared weights were updated.

## Did tracking improve the resulting images?

We developed the rule on the 24 earlier preview videos, then [selected](unseen.py) the next 12 smallest remaining RGB videos from the pinned example archive. Source video hashes and sequence IDs are disjoint. Small videos may favor easier scenes. For each of 72 evaluation clicks the same edit is projected into two to four eligible cameras among 02, 05, 08 and 11. This gives 177 projections. Camera annotations may depend on the entire video. The [annotated clouds](probes.py) define evaluation clicks, target positions and approximate visibility only. They do not enter the automated matching methods.

Anchor error measures the projected 3D address. Edit error measures the centroid of absolute RGB change in the final image. Local share is the fraction of change within eight pixels of the target. Peak summed RGB change below eight counts as a missing edit, with 128 px error and zero local share. Average eligible projections within an identity, then give all 12 identities equal weight. Intervals use 10,000 resamples of whole identities with seed 412 and no adjustment for multiple comparisons. Missing counts are totals.

| Automatic address | Anchor px ↓ | Edit px ↓ | Local share ↑ | Missing ↓ |
|---|---:|---:|---:|---:|
| Eight-view stereo, near depth | 10.75 | 19.25 | 43.1% | 9 |
| Reciprocal texture matching | 10.50 | 19.66 | 44.4% | 10 |
| Nearby tracks at 128², 11 px window | 9.21 | 15.93 | 44.7% | 6 |
| One center track at 512² | 10.01 | 15.26 | 45.5% | 4 |
| Nearby tracks at 512², median depth | 8.85 | 14.03 | 47.8% | 3 |
| Nearby tracks at 512², 30th percentile | **8.08** | **13.28** | **48.7%** | **3** |

The primary method improved mean edit error by 5.97 px [95% interval 1.58, 11.05] over stereo and 1.98 [.08, 4.84] over a single track. That is 31% and 13% respectively. Local share increased by 5.63 [.4, 11.9] and 3.19 [.7, 5.6] percentage points. Error improved on eight of twelve subjects in each comparison. Neighborhoods fell back to stereo for 16/72 clicks compared with 29/72 for individual tracks. The benefit over the lower-resolution variant was uncertain at 2.65 px [−.26, 6.29]. That variant also uses a different window size. The [reciprocal matcher](texture_match.py) used matches for 36 clicks and failed to beat stereo.

**Check the penalty.** On the 167 projections where both stereo and pooled tracking produced visible edits, error fell from 12.90 to 11.04 px with an uncertain difference of 1.85 [−.10, 3.98]. Capping all errors at 32 px instead gave 12.08 and 9.92 px, a reduction of 2.16 [.32, 4.28]. These [post hoc checks](../run/motion_orbit_checks.json) also verified that resolving each of the 72 clicks individually reproduced the same addresses as the batched analysis. Large gains on the pot, thread and teddy bear coexist with worse mean results on the fireplug, chair, towel and ashtray. On the pillow, the projected address missed by just half a pixel in view 02 and the tint still disappeared.

## Can the editor suggest a better second view?

The [camera selector](support_view.py) scores parallax, view direction, patch costs around the estimated depth and evidence of other surfaces in front. It chooses once from seven other source cameras before the simulated user provides any response. We count a view as useful if the annotated point appears visible and the sine of the angle between its two rays is at least .10. A stricter column uses .25. When visible, round both pixel positions and use [two-ray triangulation](pair_click.py). Otherwise keep the original near-depth selection. In this sample every visible pair passed the triangulation checks. This is an assisted test with simulated correct correspondences, separate from the automatic comparisons.

| Second camera | Useful / 72 | Stricter / 72 | Anchor px ↓ | Edit px ↓ | Local share ↑ |
|---|---:|---:|---:|---:|---:|
| Next source frame | 56 | 48 | 2.96 | 14.58 | 54.0% |
| Closest eligible direction | 57 | 48 | 3.67 | 15.24 | 53.9% |
| Largest estimated sine | 27 | 27 | 4.85 | 13.92 | 52.8% |
| Scored choice | 55 | 53 | 4.58 | 13.91 | 53.8% |

Scored guidance beat unassisted stereo by 5.34 px [1.70, 9.59] and 10.7 percentage points of local share [6.5, 15.0]. It failed to improve useful fraction or reliably reduce rendered error against the next or closest eligible view. Keep the simpler choices available. The [earlier 3.52 px result](ANCHOR.md) used different identities and the evaluation cloud to choose among known visible views. This test gives the selector no such knowledge.

## Why can even an accurate edit vanish?

[Known-position audit](../run/motion_orbit_probe.json) · [Camera weighting intervention](orbit_visibility.py) · [All projections](../run/motion_orbit_visibility.json)

After scoring, we supplied exact evaluation positions as a diagnostic. Projected position error averaged .51 px. Rendered error remained 10.26 px and **seven edits disappeared**. A point can be near the requested location yet contribute little to the rendered color. The decoder weights each point by how similar its original camera position and viewing direction are to the requested view. It also tests confidence, depth and agreement with surrounding colors.

To isolate the camera term, replace every source center with the target center inside the renderer. This sets the distance and direction penalties to zero while leaving the 3D selection and the other formulas unchanged. Recompute the base and edited image together, so this experiment also changes how the original scene is rendered. All seven missing known-position edits returned, and their mean error across the full visible set fell from 10.26 to 5.31 px. The automatic method went from 13.28 to 11.16 px with no missing edits.

**Keep this as a diagnostic.** Among 100 additional projections in the frame that failed the evaluation cloud's front-surface test, the automatic method produced a strong tint (peak at least 32) in 88 cases normally and 94 with camera weighting removed. The cloud is sparse and this counts change anywhere in the image. A neighborhood may remain partly visible when the exact center is hidden. These are warnings about visibility, not definitive per-pixel occlusion labels. Neither method reliably suppresses an edit when its anchor disappears. Better depth ordering and surface membership are the priorities before loosening visibility weights.

[When should an edit disappear?](RETURN.md) Adding two bytes of surface direction and testing depth improved successful hide-and-return edits from 7 to 59 of 181 on eight new subjects. Most failures still involve a visible tint on a hidden surface.

## Reproduce

Use Python 3.12, DejaVu Sans and the [same source setup](ANCHOR.md#replay-from-the-repository) through `python -m motion.unseen` for the first 24 videos. Follow the [official preview terms](https://github.com/facebookresearch/uco3d). The per-scene codes, photo renderings and video excerpts stay in the local cache. The public chart needs only the checked-in report and software dependencies.

```bash
cd latent_programs
python -m pip install -r joints/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m motion.orbit_replay --chart
python -m motion.unseen --orbit
python -m motion.orbit_eval --split orbit
python -m motion.orbit_checks
python -m motion.anchor_audit --orbit
python -m motion.orbit_visibility
python -m motion.orbit_replay --gallery
python -m unittest discover -s motion -t .
```

[Replay](orbit_replay.py) the pot from a source click or the saved address. Both commands made identical images across four withheld cameras. Only the click command needs the extra frames. Change `--tint` to program new RGB5 increments. Each output JSON records the selected IDs and scene hash.

```bash
python -m motion.orbit_replay --scene 3 --click 62.15 22.37 --out cache/motion/orbit/pot
python -m motion.orbit_replay --scene 3 --path '!756791/64' --out cache/motion/orbit/replayed
cmp cache/motion/orbit/pot.png cache/motion/orbit/replayed.png
```

The 12 additional videos and evaluation clouds required 981,447,299 archive bytes, including headers, within a 1.2 GB limit. This was a local inference and evaluation experiment with $0 additional Runpod spending. No further training was triggered. It establishes improved placement in an observed rigid scene. Semantic part discovery, motion of independent parts, and generation of new objects remain separate problems.
