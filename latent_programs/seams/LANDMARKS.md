# Can a local correspondence learned on video align the interior of three subjects?

Keep the primary [boundary study](PROTOCOL.md). Add an independent
development intervention before seeing its images or localization
scores. Earlier objects have doubled edges and misplaced internal
details after combining three observations. Test whether descriptors
of a location at several spatial scales can align corresponding details
in changing appearances. Keep every output regardless of results.

## Learn to return to a location

Use the [established OVIS RGB paths](../run/affinity/split.json) only.
The same 32 training and 32 separate test clips remain development
material. Infer short tracks between successive frames with forward
and backward Lucas–Kanade consistency. Learn a common discriminant on
the training clips to distinguish the destination from one nearby
offset. Weight clips equally. Use local grayscale and orientation
comparisons at multiple scales with no semantic information.

For testing, perturb each estimated destination by an unknown angle
and distance between four and ten pixels. Give the estimator the
perturbed point and the two RGB frames. Search the same local grid
in all conditions. Compare leaving the guess alone, normalized patch
correlation at the middle scale alone, an equal blend of all
similarities and their learned combination. Use at most 256 sites
per frame pair, chosen by fixed random seeds. Count a hit within
three pixels and report mean distance. Require positive paired
lower 95% limits in hit rate against all three controls for a
learned advantage. The unit is the clip, averaging sites within
a clip. This noisy target favors locations trackable by optical
flow and requires visibility. It cannot establish persistence
under occlusion or across object identities.

## Test the generator

After the existing registration, match a grid in the first observation
to equivalent local neighborhoods in the second and third. Use only
brightness to refine correspondence. Limit and smooth the displacement
field. Move both appearance and signed distance in a common mean frame.
Run the same material pooling, region grouping and renderer for all 475
modes. No contributor, reflection or sample may be replaced. Record
the displacement and the change in pairwise disagreement of high-pass
luminance and chroma inside the common foreground before and after.
Use the same evaluation locations, a fixed intersection of the original
three aligned masks. Treat empty intersections as ineligible only for
those diagnostics. Keep all generated images. Report by word. The
initial masks and alignment depend on RGB. Even if agreement increases,
this is neither a test of withheld color nor proof of correct anatomy.

Use the [same suite and quality requirement](../quality/PROTOCOL.md),
paired intervals, complete archive, lesson retention, source resemblance
and edit checks. Hold back human review until the visual requirement
is satisfied. No nearest image or reader can guide synthesis.
