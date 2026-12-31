# Does the setting actually influence the subject?

At a site with n direct observations the [solver](../harmonics/field.py)
assigns 18n / (18n + 0.88) of its update to observed color and pattern,
while the rest comes from the four neighbors and scene variables.
These are update coefficients. The actual effect also depends on
feedback and quantization. Merely sharing a grid does not establish
that lighting transfers.

Freeze the changing-leader arm and try one additional intervention on
all 520 prompts. Use a broad local estimate of illumination from a
13 by 13 window on the 32-square ambient measurement grid. Mix equal
parts local and whole-scene means. Compare with the outer two rings
of each pose's existing 16-square context, including its existing tint
correction. Use a neutral offset of four RGB5 levels in both estimates.
Multiply each landmark's RGB and signed gains by a relative light
factor, rounded and clamped to the previous domains. Use exponent
0.75 for the ratio of achromatic means and 0.25 for the additional
per-channel ratio relative to that. This is a programmed approximation
to diffuse illumination. No fitting, rasterized subject, image merge,
invented shadow, label, resampling of a pose or change to the decoder.
Retain the original sparse points, references and ambient field as
editable observations. Recalculate light after moving a point.

Measure the following for both arms, first on the continuous scene
variables before token selection.

- Fractions of occupied sites and mean direct weight at those sites.
- Fixed pose and setting. Multiply the ambient observations by 0.80.
  Report the mean reduction of occupied and unoccupied brightness
  relative to a 20% reduction, and absolute deviation from that target.
  Report also on decoded image pixels over their corresponding sites.
  Compare paired deviations over original categories, lesson words
  and reversal pairs separately. An exposure response is useful only
  if error decreases on occupied sites and fine structure survives.
- Reverse causality check. Reduce the sparse colors and gains by 20%
  with the setting unchanged. Report the absolute change on occupied
  and empty sites of the solver, including empty sites more than four
  grid steps from a direct observation. Do not add shadows by hand.

Archive every unmodified and relit result, exact replay hashes, per-scene
data, and first six IDs, plus four detailed prompts. Retain frozen full
image diagnostics, score without ranking and report 95% paired bootstrap
intervals over the same units. Expose the change in the editor. These
are synthetic exposure interventions, never a test of natural lighting
recovery, object naming, occlusion, support, perspective or quality parity.
