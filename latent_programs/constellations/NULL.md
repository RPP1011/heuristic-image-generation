# Can local edge refinement create apparent agreement?

The registration step optimizes differences in local brightness. This
overlaps the signal we measure in the signed agreement test. Before
reading that test's result, add a check for whether unrelated images
can acquire similar patterns through the same last refinement.

Generate 96 triples of independent random fields, with independent
random phases and no shared objects. Use 32 trials for each of three
amplitude spectra proportional to frequency to the power 0, −1 and −2,
starting with seed 734721. Use identical grayscale channels, a mean
of 128 and a standard deviation of 32 before clipping. Use the same
192-square coordinates as the generator, zero initial displacement
and the same refinement. Compare signed agreement before and after
in the central 144-square interior at all three scales, paired over
trials. Also measure the fraction of sampled maps with a fold or
a local stretch above two and the mean displacement. Use 4,000
bootstrap resamples at seed 734721. A positive lower limit on
any agreement gain shows the metric can improve without true shared
structure. This is a diagnostic. It cannot estimate the size of any
artifact in the full image model. Keep all real fits unchanged.
