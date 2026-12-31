# Do the missing spatial frequencies help?

Keep the [single-grid model](../confluence/README.md), camera, sampled
poses, color modifiers, nominal light response, spatial layout, local
measurements, program edits and shared 256-atom decoder fixed. Use the
independent pose prior. No pasted examples, output-based selection,
neural models, layers, alpha blending or image postprocessing. Test
four successive levels with the same seeds.

1. The previous single field with four DC moments per token.
2. Recover signed right, down and diagonal contrasts in each moment.
   Use the frozen directional predictors from 6,060 permitted RGB
   observations. With direct evidence, also query the full local motif
   at the transformed sample positions. Use the finer evidence only at
   sites with all four quadrants represented. Fuse in coefficient
   space with independent weight 3 relative to 1 for the prediction.
3. Also retain the 32 by 32 registered color summaries of the same
   three source observations per pose. Verify the old 16 by 16
   summaries exactly. Use predicted detail at 32 and 64 to specify
   offsets in the joint graph. These remain tied to the same solved
   environmental variables as the subject measurements. No sampled
   grain or texture injection.
4. Also choose token patterns and strengths jointly by matching
   cross-cell differences of edge means to the predicted local slope.
   Use two full alternating checkerboard sweeps on the discrete
   objective. Never form or assess trial images to choose tokens.

## Does it predict unseen structure?

Use the first 400 distinct usable pictures after the first 120 in the
earlier [COCO validation shard 1 check](../quality/CEILING.md). Exclude
all the earlier ceiling and validation-zero IDs, training and lessons.
Use the same center crop and area sampling at 256. Treat this as
development. Supply only the 128 by 128 RGB means to the prediction
test. Withhold all three signed luminance contrasts inside each site.
Compare zero, reversed sign, the frozen conditional means, and the
conditional means with coupled token choice. Include a separate oracle
with all fine contrasts given, and check its token agreement with direct
projection. Evaluate pre-quantization contrast error, decoded RGB MSE
and PSNR, mean absolute error of signed differences across 4-pixel
boundaries and inside blocks, and all original quality diagnostics.
Compare paired mean error to zero and reversed prediction. Test whether
coupling reduces boundary error versus independent choices while
retaining RGB fidelity. A claim of improvement requires paired positive
lower limits for error reduction. Use 4,000 paired resamples of photos
with seed 734721. This tests conditional prediction, not generation.

## Generation and editing

Keep every output on the [520 tasks](../discovery/PROTOCOL.md), both
vocabularies and paired reversals. Preserve the prior archive as the
first level. Verify exact hashes, reference attempts, same original
draws without lessons, permutation invariance, reversals, exact replay
and linked region edits. Save summaries of which sites and coefficients
changed. Report blank area, fine and coarse contrast and discontinuity
with paired resampling by word or unordered pair against the prior.
Keep all failures, inspect unselected full images and sheets for both
single and multiple subjects and the fixed detailed prompts. Visual
assessment against [DreamLite2](../quality/PROTOCOL.md) remains the
gate for human review. No numerical proxy can pass it. Supply direct
grid editing plus manual geometry and subject-free replay.
