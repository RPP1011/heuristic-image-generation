# Learning surroundings from repeated views

The [previous study](../referents/README.md) frequently left two
separate objects floating in a blurred field. This experiment isolates
the surroundings while preserving the same subject draws, translations,
region bindings, colors and shared renderer. Change one background cell
or all instances of a motif directly. Save and reload the resulting
scene without a generator, prompt, reference image or pointer.

## Development split

Learn a shared multiscale distribution from RGB alone on all 6,060
original training photos in [the existing split](../run/discovery/challenge.json).
Use neither lesson photos nor polygons to train this rule. Freeze the
fit before scoring. At each of 32, 64 and 128 cells per side, predict
the three signed Haar details of each cell at twice that resolution
from its neighboring coarse values alone. Use local contrast classes
and dominant axis. Fit regularized conditional means and residual
covariance in each class. Store quantized weights. No target coefficient
from the same level enters a prediction.

Test on every RGB image in training shard 11 after checking IDs against
all earlier grounding shards, training sources and lessons. Resize to
256 square. At each level supply only the true averages of 2 × 2 cells.
Measure luminance mean square error and Gaussian negative log likelihood
in bits per detail value. Compare with zero detail, reversed predicted
signs, bicubic interpolation and replacing the covariance by a shared
one per level. Use the same local covariance for all mean comparisons.
Use a single unconditional covariance per level for the covariance
control. Require positive lower paired limits for MSE reduction versus
bicubic and bit savings versus unconditional covariance at each level
to establish both effects. This is a one-level prediction test. A
sample from the distribution is not a reconstruction.

## Generate complete scenes

Use the frozen 475 triples, mirrors and estimated foreground regions
of the regrouped model. Derive one low-resolution color layout and
local texture statistics per mode from all three observations after
excluding the estimated subjects. Use the same transformation for all
words and the eight eligible lesson photos per new word. Learn no
shared parameters from lessons. Do not retain source patches or
individual photo fields for inference. Record all per-mode parameters.

Measure two changes. First generate with the new layouts and the
conditional mean alone. Then sample correlated residuals at every
level using an independent stream from the prompt seed. No per-image
selection. Both models must work directly from the prompt and seed,
using the same editable coordinates as before. Keep the previous RGB5
readout for matched comparisons. Keep direct RGB8 as a manual option.
Preserve all 520 outputs per condition and every attempt at the eight
reference descriptions with all four seeds.

Check exact subject equality to the prior program and exact base
retention after lessons. Compare the [four full-image diagnostics](../quality/PROTOCOL.md)
as well as interior and exterior contrast using the [seven-pixel
exclusion](../contours/FOCUS.md). Report the fraction of whole exterior
16 × 16 blocks with RMS luminance contrast below 2. Measure whether
adding samples changes these empty areas and what it does to grid
artifacts. Inspect full galleries of original and newly learned words
and every reversed pair. Check whether new texture obscures the subject,
creates ghost objects or supplies believable structure. Publish failures.
A contrast gain alone can result from noise.

Average repeated measurements within a photo, word or unordered pair
before taking 4,000 paired bootstrap draws at seed 734721. Report
pointwise 95% intervals. Keep the [quality requirement](../quality/PROTOCOL.md)
active. No human annotation while below DreamLite2.
