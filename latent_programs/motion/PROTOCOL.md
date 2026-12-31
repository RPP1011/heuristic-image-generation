# MOVi-E pilot commitment

One RGB fit on train shard 0, with snapshots after clips 1, 3 and 10. No tuning on test. Use test shards 0 and 1 once as development diagnostics. Hold the rest for fresh replication. Six non-overlapping windows per clip. Use RGB frames 1–3 to forecast displacement to frame 4, with RGB matching supervision in training. No labels in model selection at inference time.

Scale only if the 10-clip table reduces mean dynamic-object endpoint error by at least 5% over the lowest-error of six fixed RGB forecasts and the lower endpoint of a 95% paired bootstrap interval for the difference exceeds zero. Average within clip before averaging across clips. Use 10,000 resamples, seed 1703. Training prefixes share examples. This is a screening decision, not a significance claim.

Report static objects, visibility proxies, past-pose geometry assistance, future-pose calibration and a separate same-instance neighbor test. Compare RGB5 cell color, co-motion and their fixed combination against a spatially shifted motion control. No scaling based on secondary metrics.

## Follow-up after the initial screening decision

The privileged diagnostic suggested large gains from tracking. Compare the off-the-shelf OpenCV Dense Inverse Search (DIS) medium preset at full resolution, with fixed velocity, to the original robust method. Primary comparison uses the point sample at the evaluation pixel. Also report the 4×4 cell average. Run once on development shards 0 and 1 and report fresh test shard 2 separately. No threshold search or further fitting.
