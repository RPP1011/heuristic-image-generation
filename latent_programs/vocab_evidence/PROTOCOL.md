# Can full-frame descriptors support additional photo nouns?

This trial reuses the preexisting 2,000-image COCO train2017 subset
in cache/inverse_frames. We deliberately reserve most photos for fitting.
Use the six-way classifier's 18-image audit only for a separate comparison.
Reserve every fifth remaining image by numeric ID modulo 5 equal to 3
for evaluation, except known structural, photo-variant, and six-way
training IDs. Those sources are assigned to training, never evaluation.
No annotated geometry enters prediction. Sum noncrowd segment area per
noun and retain those at least 2.5% of the original frame. Use exact
canonical IDs shared with the catalog, excluding the generic person class.
Require at least eight positive training frames per noun. Include all training
frames as evidence, even those without a surviving tag.

Use ridge fits on a single descriptor and two pooled descriptor groups,
without parameter search on the tests. Compare top 1 and top 5 recovery
of any retained tag on evaluable multi-label frames and report the
unscorable cases separately. Compare to training prevalence and uniform
random selection. Store all held-out top-five outcomes and 18 audited
ranks, unrestricted and restricted to six. Inspect retained failures.
These are exploratory reuses of training images. No human or automatic
assessment of generation quality follows from them.
