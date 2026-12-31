# One byte of motion per point

Across 16 previously unused MOVi-E scenes, adding quantized motion to an RGB-only renderer reduced mean absolute image error by **10.9%** over the same points with time weighting alone. All 16 scene averages improved. The primary test of calibrated 3D motion was inconclusive on these new scenes. Neither grouping method reliably kept edits on the intended object.

![Scene-by-scene improvements for two motion estimators and the grouped tint](crossing.png)

## What a time query does

The decoder can render frames in parallel or out of order. It uses the same scene for every query. Temporal interaction happens when encoding the source observations. No generated frame feeds the next one.

* Eight 128 × 128 RGB observations at frames 0, 3, 7, 9, 13, 15, 19 and 21 supply up to 16,384 points **in total**. Each point has a source index. The [RGB variant](crossing_plane.py) samples a seeded grid and uses a fixed projection. The [calibrated variant](refine_tracks.py) uses stereo and sparse tracks, plus camera parameters for source and query views. Both have the same number of records per scene. Their sampling, confidence and projection differ, which prevents attributing their whole difference to calibration.
* [Motion estimation](crossing.py) uses DIS optical flow from each observation to its partner at frame 3, 7, 3, 13, 9, 19, 15 or 19 respectively. Subtract the displacement predicted by the cameras and divide by the signed time interval. The fixed projection leaves the full screen motion intact. Each axis uses four bits for zero or signed magnitudes of 1, 3, 6, 12, 24, 48 and 96 eighths of a pixel per frame. Index 15 is reserved.
* For a query at time t, move each point by its velocity times the elapsed frames, capped at four frames in either direction. Hold its source depth constant, quantize the resulting position again and leave out-of-range points in place. The [shared image renderer](locked.py) weights observations by temporal proximity with a 1.25-frame exponential decay in addition to its spatial weighting. It receives quantized points, with no image layers or query pixels. This motion rule cannot describe general 3D rotation or reveal a previously unseen surface.

**A concrete edit.** In scene `9_08`, point 3671 from frame 3 has motion byte 157. Its velocity is (+0.375, +6) pixels per frame. At frame 5 its requested displacement is (+0.75, +12) before position rounding. Setting the group's rate to zero holds all 64 selected samples still and leaves the other velocities unchanged. Color increments operate separately in RGB5 units. The replay trace records both the point IDs and the estimated global drift.

The [stand-alone RGB format](strip.py) packs two color bytes and one motion byte per point. A 36-byte header carries the version and a digest of the deterministic lattice and payload. Positions and source indices regenerate from the lattice. All 47 scenes reproduced the original point and motion bytes, using 21,249 to 49,188 bytes per scene. These are sparse observations with local motion. A point ID refers to one observation and does not establish an object identity across observations.

## Held-out images

[Protocol and code hashes](CROSSING_PROTOCOL.md) · [31-scene traces](../run/motion_crossing.json) · [16-scene confirmation](../run/motion_crossing_confirm.json) · [Scene file digests](../run/motion_strip.json)

We developed the settings on 15 scenes from test shard 8. The primary image criterion passed on 31 previously studied scenes in shards 6–7, permitting one new shard. Shard 9 had 16 distinct scene IDs disjoint from those three shards. Object assets may recur. There was no fitting. The test withholds frames 5, 11, 17 and 23. Only frame 23 requires extrapolation, two frames past the last observation. The RGB method was a prespecified secondary comparison.

Each scene contributes equally. Intervals are paired bootstrap 95% intervals over whole scenes with 10,000 draws, seed 412 and no multiplicity correction. MAE is in 8-bit RGB levels, lower is better. Higher SSIM indicates greater structural similarity.

| Renderer | Prior MAE | Prior SSIM | New MAE | New SSIM |
|---|---:|---:|---:|---:|
| Calibrated, static | 14.163 | .6187 | 12.121 | .6364 |
| Calibrated, time only | 11.589 | .6480 | 10.970 | .6540 |
| Calibrated, shuffled motion within source | 12.017 | .6338 | 11.554 | .6370 |
| Calibrated, reversed motion | 12.554 | .6267 | 11.870 | .6342 |
| Calibrated, two bytes of motion | 10.874 | .6669 | 10.683 | .6604 |
| Calibrated, one byte of motion | 10.910 | .6658 | 10.713 | .6597 |
| RGB, time only | 11.575 | .6352 | 11.676 | .6291 |
| RGB, one byte of motion | 10.202 | .6798 | 10.400 | .6658 |

**RGB.** On the new scenes MAE fell by 1.276 [0.692, 1.902] and SSIM rose by .0367 [.0220, .0519]. MAE fell from 11.862 to 10.653 for interpolation and from 11.116 to 9.641 for the last frame. On pixels labeled as dynamic instances for evaluation, MAE fell from 34.143 to 31.045. Rendered images still blur object boundaries and fine detail.

**Calibrated.** The primary criterion required improvement in both metrics over time alone and over shuffled motion. MAE improved over time alone by 0.679 [0.374, 1.092] in the prior scenes and 0.257 [−0.229, 0.750] in the new scenes. The new SSIM gain was .0057 [−.0053, .0167]. The comparison with shuffled motion passed, but the comparison with time alone failed. The direct MAE advantage of RGB over calibrated motion was also uncertain at 0.313 [−0.247, 0.813].

## Do the edits stay on the object?

We used instance masks and dynamic flags only for scoring. In the separate click evaluation, reference points simulate user clicks and supply visibility targets. No mask or target RGB enters the model.

**Calibrated groups.** The strongest connected velocity group often landed on background, in 81 of 112 prior proposals and 40 of 59 new proposals. Counting background and absent proposals as zero, the fraction of moved samples on the seed instance averaged 17.15% on new scenes, versus 16.86% for equally many nearby samples and 17.74% for stationary groups. The initial summary skipped absent proposals. We corrected the aggregation to follow the protocol and tested that a scene with no proposals contributes zero.

**RGB groups.** The [follow-up protocol](DRIFT_PROTOCOL.md) was set after the prior grouping failure and before inspecting shard 9 results. [The selector](drift.py) removes robust affine camera drift for selection, finds a locally consistent residual and ranks 64 samples by position, color and residual velocity. Each query starts from its preceding source. On the 64 new queries, 26 seeds were background and 21 were on dynamic instances. Projected support averaged 33.47%, versus 32.54% for nearest, 32.30% for fixed positions, 32.79% for color plus position and 33.94% for motion plus position. The improvement criteria failed.

The share of absolute RGB tint change on the original instance rose from 37.92% to 41.12% in prior scenes and from 32.13% to 32.95% in new scenes. The new gain was **0.81 percentage points [−1.08, 2.63]**. The [full group traces](../run/motion_drift.json) cover every query. The local gallery selects four illustrative cases after scoring. In `9_08` at frame 5 the group placed 91.1% of the change on target versus 75.0% for nearest. In `9_13` at frame 11 only 3.3% landed on target. In `9_08` at frame 17 a separately selected group fell to 28.2% versus 40.7% for nearest. These are local interventions, with no claim of long-term part tracking.

**Occlusion.** On the prior 31 scenes, we repeated [the fixed-click test](CLEARANCE.md) in the moving renderer. The [approach score](crossing_gate.py) adds the local mass moving toward the edit to patch mismatch. It includes the selected surface and lacks depth ordering. In 1,941 visible and 209 hidden cases, visible hit rate fell from 89.93% to 87.96%. Hidden rejection at 93% visible recall rose from 28.95% to 34.70% with an uncertain change [−7.91, 19.81] percentage points. Speed alone added to the patch reached 35.69%. Of 41 hidden-to-visible events, patch alone recovered 3, approach 8, speed 9 and reversed approach 5. Approach suppressed 27 of 38 moving cases versus 16 for patch and 28 for speed. The rule failed its gate and was omitted from confirmation.

**Decision.** Keep the RGB motion byte for short-range rendering. Before spending on training, test whether one fixed selection can be linked to independent observations across time and survive a gap. Compare with the same seed and point budget under direct flow and nearest selection. A useful part must retain its edit across observations even when the originating samples lose temporal weight.

## Reproduce

Run from `latent_programs` with the checked-in shield and refinement reports. The first evaluation builds the two prior MOVi-E caches. Confirmation verifies disjoint IDs and the [shard digest](../run/motion_crossing_shard.sha256). The only new download for this study was 139,736,135 bytes. All experiments used bounded parallel CPU inference, **$0 additional Runpod spend**, no new training weights and no benchmark reruns.

```bash
python -m pip install -r joints/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
grep -h '^    ' motion/CROSSING_PROTOCOL.md motion/DRIFT_PROTOCOL.md | sha256sum -c -
python -m motion.shield_eval --domain movi
python -m motion.crossing_eval
python -m motion.crossing_report
python -m motion.crossing_confirm
sha256sum -c run/motion_crossing_shard.sha256
python -m motion.drift_eval pilot
python -m motion.drift_eval confirmation
python -m motion.drift_eval report
python -m motion.crossing_replay --chart --gallery
python -m unittest discover -s motion -t .
python -m unittest discover -s stills -t .
python -m unittest transfer_pose.test_video
```

The chart can also be regenerated from the reports alone with `python -m motion.crossing_replay --chart`. The gallery and scene files stay in `cache/motion/crossing`. To inspect one file without the source observations, use the following commands. Both outputs include the untinted render, edited render, change map and JSON trace.

```bash
d=cache/motion/crossing
python -m motion.strip "$d/9_08.hlm" --source 3 --query 5 --out "$d/replay"
python -m motion.strip "$d/9_08.hlm" --source 3 --query 5 --rate 0 --out "$d/stopped"
```

For eight of your own 128 × 128 observations in the same time order, use `python -m motion.strip my.hlm --encode 0.png 3.png 7.png 9.png 13.png 15.png 19.png 21.png`. Encoding requires a new output path. Change `--tint 20 -18 6` to try different signed RGB5 increments.
