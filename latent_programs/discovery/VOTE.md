## Additional development gate

Keep both fresh motion results frozen. Before any further fresh scoring,
require ≥70% mean post-occlusion recovery and ≥82/100 sibling-safe edits
on development shards 24–25 together. Otherwise keep the result in
development. Try one additional rule using the path of an RGB patch
through the early frames to estimate camera parallax and to separate
ordinary camera shifts from object motion. The held test stays unchanged.
No opportunistic replacement of the primary method by a successful control.

## Further development after the parallax attempt

The next trial used a short bidirectional velocity search, camera-relative
paths estimated from nearby reversible tracks, and a moving constellation of
17 RGB landmarks with a local affine transform. No simulator motion, camera,
depth or segmentation is used in the estimator. The terminology "dynamic"
in a score refers to the simulator's initial designation. Some other objects
also moved after an impact.

Run `python3 -m discovery.paths` in the full repository. On development
shards 24–25, [the combined path](../run/discovery/paths/temporal.json)
scored 67.8% [58.2, 77.4] across 28 clips with returns, 43.8% on moving
surfaces and 78.1% on the remaining surfaces. It made 77 successful
[held edits](../run/discovery/paths/edits.json) across 31 clips. This misses
both development requirements. No fresh motion data were opened. The
`bound` column is the local camera-relative estimate after matching the
original motif, and `sparse` is landmark transport alone. The tracker
uses RGB template consensus on the moving branch. These diagnostics
informed development and do not constitute another independent test.
The additional work used local cloud CPU only.
