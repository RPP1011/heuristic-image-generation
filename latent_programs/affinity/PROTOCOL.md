# Transfer motion grouping to text-driven generation

Keep the [quality bar](../quality/PROTOCOL.md), [challenge](../discovery/PROTOCOL.md)
and [previous contour results](../contours/README.md). This study asks
whether the local structure that predicts common motion in video also
predicts which parts of a still belong together. Do not request human
judgments before comparable quality. Do not use a neural model, reader,
hand-drawn noun shape, category supervision or supplied geometry.

## Three separate checks

1. Fit a shared relation between local RGB features, intervening edges
   and coherent motion. Use only ordered RGB frames in the earlier OVIS
   subset, 32 training videos, with correspondence inferred from pixels.
   Test on its separate 32 videos. The target is agreement in relative
   motion, computed independently of the static descriptor. It is noisy
   evidence about grouping. Compare the learned affinity with endpoint
   color alone and with the same estimator without intervening or motif
   information. Report the probability of ordering a positive pair above
   a negative pair at matched distance within the same clip and distance
   bin. Count ties as half. Use the mean over eligible bins within a clip,
   then average clips equally. Keep all clips and report missing coverage.
   This is a development check. It does not test occlusion recovery.
2. Test transfer on all images in the next unused COCO training shard
   (index 7), disjoint from earlier training and lessons. Freeze predictions
   before reading any test masks. Keep all 80 requested words, one aligned
   occurrence per image and word, same selection and mask evaluator as
   [the prior protocol](../contours/PROTOCOL.md). Primary comparison is
   IoU against the previous timed-stroke estimator. Compare with the
   identical new procedure without affinity, with endpoint features only
   and with reversed affinity. Test recovery of additional area and its
   cost by reporting recall, precision and centroid hit. No fitting on
   COCO masks, including earlier shards. Require positive lower paired
   95% limits against both the prior and no-affinity control to claim
   an improvement attributable to learned affinity. Keep failures.
3. Fit a candidate generator using these estimates on the original
   6,060 training and 128 separate lesson sources, even if transfer fails.
   Keep the original 64 terms, 16 lessons of eight observations each and
   200 paired prompts with reversed directions. No modification of the
   shared weights between base and lessons. Analyze the same 520 fixed
   prompts against the previous defocused condition. Retain all outputs.
   Use the same scene coordinates and shared decoder. Compare the four
   appearance diagnostics, normalized silhouette variation and resemblance
   to contributing source views as before. Check all eight complete input
   strings in the [reference file](../quality/reference.json) across four
   seeds. No substitution for unsupported prompts. Include all sheets
   and inspect native-size images. Check exact replay and editing. No
   recognition or quality claims from these numerical diagnostics.

Every interval uses 4,000 paired bootstrap draws at seed 734721 on clips,
photos, terms or unordered pairs as appropriate. Use the prespecified
full method for generation regardless of the control rankings. Publish
the estimates, costs, models, failures and commands.
