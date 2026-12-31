# Pointer paths, shape variation and rendering

Keep [the visual gate](../quality/PROTOCOL.md) and
[original success criteria](../discovery/PROTOCOL.md). No human judgments
are sought. Preserve all original seeds, prompts, teaching IDs, synonym
rules, 16 lessons of eight observations each and the earlier failures.
No neural reader at any stage. Never use an evaluation annotation to form a
training example, fit a coefficient, set a geometry, or select a rendering.

## Does the traced path help?

Use only the 6,060 original narrated images to learn timing. Infer a
distribution of offsets relative to speech from cross-image agreement in
RGB appearance for repeated words. Use it to gather a path, estimate a scale
and propose foreground support from appearance and pointing. Freeze the
code and learned timing before scoring. Release all variants even if the
new estimate fails.

Take all photos from train shard 6 of the previous pinned COCO source as
the disjoint test. Never use these images in a fit. For each image and
term from the 80-word generation suite with an in-bounds, aligned mention,
use the same highest-priority occurrence as the previous method. For a
repeated exact token, break ties in narrative order. Evaluate on every
such pair with an exact same-name category mask from the earlier polygon
evaluator. Union all non-crowd instances of that category. Report coverage.
This is a localization diagnostic with a narration provided. It does not
test generation or imply that the identified support denotes a whole object.

Primary endpoint is mean intersection over union (IoU) of estimated support
at threshold 0.5 with that annotation on the 32 × 32 grid. Compare the
learned timing with the old single-point GrabCut and with the new spatial
procedure using a uniform time window. Also report the path estimate
without RGB and the new spatial procedure with a displaced window from
two seconds later. Use the closest available point for a missing displaced
window. Report foreground precision, recall and centroid hit as diagnostics,
with zero credit for empty proposals. Average pairs within photo, then
photos equally. Report 4,000 paired photo bootstrap draws at seed 734721.
Separate analysis by term is descriptive.

## What changes in generated images?

Retrain word fields using path-weighted support, align across independent
sources and fit a mixture of poses from their geometry. Use the same
renderer and editable scene coordinates as the previous generation study.
Training may not use a segmentation label, human quality feedback, a
category-specific rule or a source photograph at inference. Limit examples
per novel entry to the same frozen eight. Generate exactly once per prompt
and seed without selecting among outputs. Compare with unfiltered quality
study images, covering every one of the 520 prompts. Run the same eight
reference descriptions with all four seeds. Keep all failures.

Reuse the four image diagnostics and resampling rules from the previous
study. Also measure within-term silhouette variation. Render each first
subject's opacity on a 128 × 128 canvas after removing parent translation,
angle and global scale. Center the occupied bounds and normalize the
longest side. Average Jaccard distance across all six seed pairs per term.
Report the number of distinct normalized silhouettes. This can increase
from noise or wrong subjects. Do not interpret diversity or added texture
as proof of visual quality. Include a similarity check against contributing
training views and inspect all outputs. Do not change prompts or the target
based on these results.
