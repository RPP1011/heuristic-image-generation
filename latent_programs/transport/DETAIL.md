# Do edges agree after alignment?

A diagnostic after the landmark and motion tests, using training photos
only. Can the same object pose actually support common edges, or are the
appearance rules mixing signals that disagree? This is a check of the
generation mechanism. Nothing here can clear the visual quality bar.

Use every source triple of both word sets with no changes to the
generator. Compare normalized frames before alignment, the previous
alignment, and the new one. Reuse the fixed reflections. The evaluation
support is the intersection of the high-opacity pose cells in both
models, eroded by four pixels so the outer edge has less influence.
Use this same support for all conditions. No label masks enter the test.

For 1, 3 and 9 pixel Gaussian scales at 192 × 192, subtract the smoothed
grayscale image. Across each pair of sources, measure cosine similarity
of the signed residuals inside the support. Average over the three pairs.
Report the RMS amplitude of a simple mean of the three residuals divided
by the root mean square of individual source amplitudes. A ratio near
one indicates much of the signal can survive simple averaging. Uncorrelated
equal-strength signals give about 0.577. Also measure RMS of the model's
actual mixed appearance at each scale, before quantization, as a fraction
of the same aligned inputs. This can rise from amplification even when
edges disagree. These numbers cannot identify correct parts.

Average within each word then equally over words. Use paired intervals
from 4,000 word resamples at seed 734721. Keep the per-pose records and
flag any empty support. Report every scale and both mixing methods.
