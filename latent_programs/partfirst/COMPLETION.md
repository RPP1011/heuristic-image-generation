# Can visible strokes predict a hidden stroke?

This exploratory test reuses the [sketch split](PROTOCOL.md) after the original
recognition experiment. It has a separate endpoint. No recognition scores,
recognition flags, semantic part labels or gallery features enter prediction.
The following rules were set before computing any completion scores.

## Masking and information boundary

Use every noun and all 48 held-out drawings per noun. Hide exactly one stroke,
using the first eight bytes of SHA-256 of the UTF-8 string
`completion-v1|split|noun|row` as a big-endian integer modulo the stroke count.
Rows start at zero within train or test. Exclude single-stroke drawings and
drawings whose remaining ink has zero span. Retain dots as targets.

Only the noun and the surviving pen paths reach inference. Sort visible paths
by their own coordinates to remove pen order. Center their joint bounding box
and scale its longer side to 224 units. Derive no transformation from the
target. The original Quick, Draw! coordinates already reflect dataset-level
preprocessing of the full sketch. Visible-only normalization removes its
translation and isotropic scale, though rounding effects can remain.

## Proposals

For each possible missing slot of the frozen [stroke program](STROKES.md),
remove that slot from the template. Normalize its remaining geometry as
above, carrying the proposed path through the same transform. Consider both
horizontal orientations. Compare visible ink in both directions on a 48 × 48
grid with Gaussian distance falloff (3 pixels). Add one-to-one stroke
agreement on center, spread, orientation and length. Rank by 65% ink
agreement and 35% stroke agreement. Transfer the missing stroke using its
relative position to matched visible parts, adjusting the global prediction
by a bounded, proximity-weighted average of matched center displacements.
A template with no usable remainder predicts its sole or longest stroke in
the canonical frame. Keep these cases in the headline result.

Compare the following controls on exactly the same eligible test drawings.

- **Fixed** chooses a single frozen slot per noun by its mean completion score
  under the same masking policy on the 48 training drawings. It still uses
  visible evidence for orientation and placement. **Uniform** averages the
  scores of the slot proposals, equivalent to a random choice.
- **Global** uses the same adaptive slot without the local displacement.
- **Anchor** uses the same matching rule on the individual training sketch
  that anchored the frozen program, restricted to the corresponding original
  pen paths. **Retrieval** searches masked versions of all 48 training
  drawings, reranking the best 16 by visible ink overlap with the same rule.
- **Exchanged** uses the next frozen noun in a cyclic shift within each panel.

## Scoring

Resample the single predicted stroke and the hidden stroke at 48 evenly
spaced arc-length positions each. Transform the target using the visible
frame, without clipping it. For each sample, score the distance to the
nearest sample on the other curve by exp(−distance² / (2 × 16²)). Average
both directions equally. A perfect match scores 1. This measures geometric
proximity, not semantic part identity. Splitting a feature into several pen
actions or drawing several features in one action can defeat correspondence.

Average drawings within noun and nouns equally. Report the 52 fresh nouns
as primary, the 12 development nouns separately, and exclusions per noun.
Use 10,000 paired bootstrap resamples of nouns per panel with seed 81723.
Report percentile 95% intervals on means and matched differences. A lower
bound above zero versus fixed and uniform supports using visible evidence
to select a slot. Require separate positive bounds versus global for a local
placement benefit, versus exchanged for noun specificity, and versus both
anchor and retrieval for an advantage over exemplars. This is an exploratory
reuse of a benchmark, with no correction for multiple comparisons.

Run from `latent_programs/` with NumPy, SciPy and OpenCV.

```sh
python3 -B -m unittest partfirst.test_completion
OPENBLAS_NUM_THREADS=1 python3 -B -m partfirst.completion
```

The [completion report](../run/partfirst/completion.json) records the
per-noun results, the mask choices, the adaptive proposals' slot indices
and the paired comparisons. No fitted program is updated.
