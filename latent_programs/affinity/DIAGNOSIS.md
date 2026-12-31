# Where is the target lost?

This is an exploratory check after seeing the still-photo scores and
the generated images. Keep the predictions, words, timing and all matches
fixed. Only run on the evaluation shard. No model reads the output.

For each of the 2,357 matched queries, compare the original median cursor
location, any contact by the selected stroke and the timing-weighted
fraction of that stroke falling inside the 32 × 32 evaluation region.
Report misses, overlap under .10 and overlap of at least .50 for the
frozen full estimate. Break out estimates by whether the stroke hit at
all, and by whether at least half of its weight lies inside. Average each
measure within a photo first, and use the same photo bootstrap as the
main study within each subset. Photos can contribute to both subsets.
Pointing at contours rather than interiors, multiple instances, tiny
targets, category ambiguity and sparse polygons can all affect contact.
Do not treat these splits as causal or as a test of recognition.
