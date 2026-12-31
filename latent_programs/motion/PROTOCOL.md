# MOVi-E pilot commitment

One RGB fit on train shard 0, with snapshots after clips 1, 3 and 10. No tuning on test. Use test shards 0 and 1 once as development diagnostics. Hold the rest for fresh replication. Six non-overlapping windows per clip. Use RGB frames 1–3 to forecast displacement to frame 4, with RGB matching supervision in training. No labels in model selection at inference time.

Scale only if the 10-clip table reduces mean dynamic-object endpoint error by at least 5% over the lowest-error of six fixed RGB forecasts and the lower endpoint of a 95% paired bootstrap interval for the difference exceeds zero. Average within clip before averaging across clips. Use 10,000 resamples, seed 1703. Training prefixes share examples. This is a screening decision, not a significance claim.

Report static objects, visibility proxies, past-pose geometry assistance, future-pose calibration and a separate same-instance neighbor test. Compare RGB5 cell color, co-motion and their fixed combination against a spatially shifted motion control. No scaling based on secondary metrics.

## Follow-up after the initial screening decision

The privileged diagnostic suggested large gains from tracking. Compare the off-the-shelf OpenCV Dense Inverse Search (DIS) medium preset at full resolution, with fixed velocity, to the original robust method. Primary comparison uses the point sample at the evaluation pixel. Also report the 4×4 cell average. Run once on development shards 0 and 1 and report fresh test shard 2 separately. No threshold search or further fitting.

## Persistence experiment

Use ten original MOVi-E training clips and a single Runpod CPU fit. Estimate whether neighboring RGB cells measurably separate in the next two frames. Use quantized color, motion discontinuity, speed and cycle error. Use these costs to build a recursive hierarchy once per start frame, and transport its cells through four observed transitions. No labels enter the hierarchy or transport.

Use shard 2 for development, 3 for confirmation. Compare raw single-point DIS tracks, square neighborhoods, a color-only hierarchy, a hand-weighted color/motion hierarchy and the learned hierarchy. Use the same tracker for all group variants. Score exact destination cell hits for initially dynamic surface points still visible after four transitions, including returned points. Use the projected 3D surface under simulator motion for evaluation only. Measure grouping and reappearance separately. Average by clip, with paired bootstrap intervals. Advance the learned hierarchy only with at least two percentage points over the best simpler tracker and a positive lower 95% paired bound on shard 3. Otherwise retain simpler methods. No follow-on training based only on development scores.

## Multiview edit check

On the fixed eight uCO3D sequences, construct a binary tree over the renderer's quantized positions and color. Compare stereo, constant depth and unchanged image coordinates on transfer of the same source click from view 0 to at least two eligible held-out views (2, 5, 8, 11). Select up to six spread-out evaluation clicks per sequence from the public segmented point cloud using approximate z-buffer visibility. Pass only the 2D source click into the editor. Score the centroid of the actual RGB change against the independently projected point, with a 128 px penalty for a missing change. Report anchor error separately. Primary metric is sequence-mean edit error. Require at least 10% less than both controls and paired bootstrap lower bound above zero before scaling. This screen uses the same preview identities as the renderer check.

## Fresh 3D follow-up

The first eight scenes missed the 3D edit threshold. The anchor was twice as accurate as the rendered edit. Test a smaller spatial extent at the same point count by selecting the 64 nearest occupied voxels to that same anchor. Evaluate on the eight smallest untested RGB members of the pinned preview, with no image-based selection. Compare against the original tree and a flat cloud with the same nearest-point rule. Keep the same source, cameras, tint, click construction and error metric. Screen for at least 10% lower error than each control and paired lower bounds above zero. Also record whole-frame image metrics on the fresh identities independently.
