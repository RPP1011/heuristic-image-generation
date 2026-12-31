# Can neighboring sites share texture along a contour?

The first comparison shows grain and rectangular noise around the tree
and bus in the [first six prompts](../run/backdrops/native.png). Details
drawn independently in adjacent cells need not form a line. This
follow-up is a development test after seeing these images.

Keep the two earlier conditions and all latent draws, including the
random samples. Take the difference between the sampled and mean fields
before projecting to the 64 × 64 editable cell grid. Share this
difference among nearby sites with similar predicted color. The
mechanism should allow texture to continue along a contour while
limiting transfer across it. Compare to uniform spatial weights with
the same neighborhood and iterations. Give both the same global RMS
deviation from the predicted mean per image, at 45% of the previous
sample. Measure this match before clipping and quantization. Preserve
the identical subject state and output codec. No refitting, reader,
image selection or per-word options.

Render all 520 scenes and retain all 32 reference attempts in each
condition. Compare the four full-image measures and interior, exterior
and flat exterior regions as before. As a diagnostic for the new
comparison, use the local structure tensor of luminance after smoothing
at sigma 1, with products averaged at sigma 3. Report energy-weighted
coherence on the same exterior pixels as the first study. Compare
directional to uniform weights with a positive lower 95% paired bound
required to claim increased coherence in each of the three groups.
Use 4,000 resamples at seed 734721 by word or pair. Report all four
newer conditions and the old background.

Grid lines can increase coherence too. Inspect galleries for visible
noise, blocks and edges, plausible supporting surfaces, perspective,
lighting, subject identity and fidelity. No diagnostic can establish
the [quality bar](../quality/PROTOCOL.md). Leave human evaluation deferred
while the outputs fall short.
