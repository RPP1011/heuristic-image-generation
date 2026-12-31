# Separate generation from decoding

The appearance trial showed extra four-pixel boundaries and weak fine
detail. For a diagnostic, bypass all word planning, grouping and appearance
estimation. Supply the true colors from 120 different photos to the same
motif encoder and renderer. Take the first 120 validation images on COCO
validation shard 1 in stored order, excluding the training, lesson and
shard 0 diagnostic IDs. Read IDs and RGB only. Center crop the largest
square and area resize to 256 pixels. No image filters or substitutions.

Compare the 96, 192 and 256 pixel inputs reduced to 4 × 4 motifs. Center
the opaque surface on the same 256 canvas at the nearest integer percentage
scale covering the canvas. Hold learned motif and neighbor weights, renderer
and codec fixed. The fourth control is the final RGB5 residual codec alone
on 256 pixels. Measure RGB PSNR, the same blank area, fine and coarse
contrast and block boundary ratios as in PROTOCOL.md. Report paired
differences and 95% bootstrap intervals over photos. Do not use any input
image, program or reconstruction for generation, parameter fitting or the
reference comparison. Publish the per-photo measurements and IDs. Keep
photos in the local cache. This is reconstruction with the entire image
provided, never a generation result or an upper bound on semantic quality.
