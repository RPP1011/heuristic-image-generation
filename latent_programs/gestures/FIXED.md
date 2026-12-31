# Separate foreground boundaries from source changes

The [main test](PROTOCOL.md) changes the support estimator throughout
training. This changes which observations form the three-view groups.
Only 6.0% of base groups and 10.4% of lesson groups kept the same three
source IDs in the same order at the same mode index, averaging by word.
This follow-up was specified after checking the ID logs, before
inspecting the new images. It is exploratory.

For each of the 475 modes of the previous motion-based generator,
reuse its three sources, in order, with the same chosen reflections.
Apply the new gesture estimator to each of these observations. Repeat
registration, pooling and quantization. Compare all original seeds
and prompts under these three conditions.

- The previous motion-based generator.
- Changed support, fixed old groups, order and reflections.
- Changed support, groups and reflections recomputed as in the main test.

Keep the lighting intervention off. Use no image to choose the condition.
Check all lesson and retention limits, all reference requests and the
previous full-image diagnostics. Report how much the
foreground changes in opacity coverage at the same seed,
using normalized shape comparisons before placement. For each of 720
subject occurrences, compare silhouettes in the earlier 128-square
canonical frame by Jaccard distance. Give the differences and paired
intervals by term. These are measures of sensitivity. A large distance
alone does not determine which image has the right subject. Keep all
images and failures even when a chosen triple fits poorly.
