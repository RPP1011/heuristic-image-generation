# Short prompt completion experiment

Given a short subject phrase, can we predict a spatial relation and a
second noun that people might mention with it? Fit a new text-only memory
on COCO 2017 training captions. Use no images, segmentations, COCO validation
annotations, previous word lists or existing model weights. This experiment
uses a separate split and must stay out of the visual benchmarks.

Group captions by image ID. Use ID modulo ten equal to 0 for final scoring,
1 for development, 2 through 9 for fitting. No captions from the same image
cross the boundary. Count each construction at most once per image. Use a
fixed shallow English extractor and WordNet for noun boundaries. Fit aggregate
counts on the training portion only. Never ship caption rows.

For each held-out (image, subject) with a parsed relation, hide the entire
continuation. Predict three distinct (preposition, object noun) pairs.
Score a hit against any matching pair for the same subject in the same image.
Use the unfiltered ranking, before seeded sampling. Include unrecognized
subjects as misses. Report coverage, top one and top three, including a
macro average over subject types. Compare global popularity and raw counts
conditional on the head. Report the number of distinct source images,
queries and types. Use development to inspect failures, then score the
reserved portion once. This is a test of caption regularities under one
extractor, not a measure of grammar, visual realism or human preference.

Separately test that user wording survives, that changing just the seed
can change an inferred detail, that unknowns remain visible, and that the
planner works from the exported memory without access to images or captions.

## Before opening the test split

Development top-three hit rates were 32.29% for counts and 32.15% for
log-count plus 0.13 times discounted PPMI. Reducing the multiplier to
0.02 gave 32.20%. Keep 0.02 as an experimental ranking for the browser
and report the simple count baseline even if better. Keep top-five seeded
sampling separate from this test. Both conditional rankers use the same
noun normalization and WordNet backoff. Restrict overly broad generic
person and vehicle backoffs. Report scoring on parsed events only.
