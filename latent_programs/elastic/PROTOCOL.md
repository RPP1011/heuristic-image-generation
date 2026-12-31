# Does the shape of a particular word improve when its learned parts can bend together?

Set three nonnegative weights that sum to one on a subject, or draw
them with the prompt and seed. Its cells should follow a coherent motion
in the local parent frame, keeping their appearance, IDs, links, adjoining
edges and parent placement. Neighboring subjects and background should
stay fixed in the program. Check a hand-written example independent of
any encoder. No noun geometry, semantic labels in fitting, pasted images,
neural synthesis or selection by readers.

## Synthesis first

Keep the 475 triples, reflections and frozen support estimates from
[recurrence](../recurrence/README.md). Estimate deformations on a 12-pixel
lattice by smoothing the earlier optical flow, constraining every edge
and quantizing the displacements. No fine brightness refinement. Keep
three positive contributors. Fit the same quantized primitives using the
earlier region material rule and bind by local displacement, agreement
of inferred supports and color. Fit the 16 lessons with frozen shared
weights and at most eight examples each. No shared refit.

Compare the original generator, the new fixed geometry and the same
geometry bent by the actual displacements. Select uniformly among three
endpoints and their three edge midpoints, independently by word, seed and
occurrence. Expose the entire triangle for manual edits. Each adjacent
displacement difference divided by pitch must be at most 0.74 / sqrt(2).
Check that this holds on every lattice. Verify the post-quantization
bound, positive signed area and shared vertices throughout every mesh.
Report folds before and after constraining the maps and loss of motion.
These tests address geometry, not semantic matching.

Generate all [520 unselected scenes](../run/discovery/challenge.json) and
attempt [all 32 paper descriptions and seeds](../quality/PROTOCOL.md)
per fit. Compare full scenes at native and common scale with DreamLite2.
Check original program retention, all 100 pair reversals, visible overlap,
source resemblance, image statistics and [local edits](../affinity/EDITS.md).
Include every failure. No human reviews below the visual bar.

## Does the distribution improve?

Use the previous [COCO](../profiles/PROTOCOL.md) and [LVIS](../profiles/LVIS.md)
evaluation units and frozen name mapping again as development diagnostics.
Run on every eligible object in each set. The forecast knows only the
word. Integrate all poses at their actual probabilities, all six bends
with equal mass and both horizontal orientations equally. Use the same
48-square scoring frame as before. Rasterize the occupied quadrilaterals
(opacity at least 16) after centering and isotropic normalization, with
fourfold supersampling. Compare previous, fixed, exchange and bent.
For exchange, apply the next word's mesh in alphabetical order within the
original or lesson split, matching pose index modulo available count.
Freeze the model and commit distributions before scoring. No evaluation
data may determine which sample to generate.

Use the energy score E[d(X,Y)] - E[d(X,X')]/2 with independent draws
and Euclidean distance divided by 48. Lower is better. Also report
pixel Brier score. Average within photo and word, then across words,
and separately for original and lesson terms. Report pointwise paired
95% intervals over 4,000 word resamples at seed 734721. To credit a
word-specific improvement require positive lower limits for energy
reduction over all three controls on both datasets. These tests do not
measure naming, natural occlusion or persistent physical identity.
