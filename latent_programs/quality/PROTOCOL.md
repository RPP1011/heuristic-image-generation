# Visual quality before annotation

DreamLite2 is the minimum generation-quality reference. Use the [paper](https://arxiv.org/pdf/2612.12225)
on page 2, Figure 1 (generation examples) and page 7, Figure 3 (rightmost
column). The published images are illustrative, with no public random sample
or common seed distribution stipulated here. Comparisons to them can disqualify
an immature model. They cannot establish statistical noninferiority on their
own. Do not import the reference model, its training data or a neural teacher.

**Defer all human annotation while below this standard.** The earlier
[review archive](../discovery/README.md) remains historical. Keep working on
image quality while any of the following fail.

1. Check complete scenes, recognizable objects, anatomy and parts, plausible
   perspective, lighting, materials, fine detail, integration with backgrounds,
   and fidelity to the description. A sharp isolated fragment on a blank
   background fails. Inspect full images at native resolution and common
   viewing scale. Merely enlarging an image adds no credit.
2. Show every seed on the [frozen 520-image suite](../run/discovery/challenge.json)
   covering the original terms, new lessons and pair reversals. Report
   clutter, unintended second objects, clipping, ambiguity, mode collapse,
   and copying risk. Preserve all misses. Inspect the complete sheet for
   each group. No postselection by humans, a classifier, a prompt reader,
   or an aesthetic model.
3. Exercise all eight Figure 3 scenes with the four original seeds.
   [Reference descriptions](reference.json) record which captions are
   complete. Use the visible description where truncated and disclose
   this limit. Never silently substitute a single supported noun for the
   full prompt. Count unsupported prompts as failures. Publish the aligned
   comparisons, full outputs and an explicit assessment of the remaining
   gap before advancing. A few matching images cannot pass this gate.

Once these conditions are met, the [original blinded protocol](../discovery/PROTOCOL.md)
and motion/transfer goals still apply. The authors' automated benchmark
scores mix several dimensions. They are context only. A single metric
cannot certify the reference quality.

## Full-resolution source experiment

This is development. Freeze the same 6,060 training photos, lexical exclusions,
128 lesson photos, prompts, order, 520 seeds and prior decoder. Read only IDs,
RGB, narration and pointers. Fit a word model from independent source groups.
Store quantized aggregate parameters. No selection based on generated images.
Generation must run from the prompt, seed and weights with the training cache
unavailable. Retain direct manual editing of one occurrence, parent or shared
type. Compare to the previous archive on paired prompts. Show the full suite
even if reference descriptions are unsupported.

Use four separate diagnostics. Measure blank regions as the fraction of
non-overlapping 16 × 16 windows with RMS luminance contrast below 2/255.
Measure fine and coarse detail as RMS difference between luminance and
Gaussian smoothing at 1 and 4 pixels on a common 256 × 256 canvas. Report
four-pixel grid discontinuity as the ratio of mean absolute horizontal and
vertical differences across block boundaries to those within blocks. Report
the mean and 95% intervals on differences across 4,000 paired resamples of
terms or unordered pairs, random seed 734721. Describe these features on
fresh RGB photos for scale. Sharpening and noise can game these measures.
Do not use them to pass the quality bar or to select individual images.
