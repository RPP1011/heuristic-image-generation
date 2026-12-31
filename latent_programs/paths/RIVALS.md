# What enters the subject instead?

Follow the [band audit](BANDS.md) with a descriptive decomposition of
the previous and path fits. Use the same evaluation-only 32 × 32 COCO
maps. At each source sample give a target hit priority. Otherwise
split any rival hit equally between the other annotated categories
that cover the sample. Preserve unknown target masks separately.
Give unlabeled sites their own bucket. This can include background,
unmarked objects, rejected small masks and samples beyond the image.
Check the four resulting masses against every previous row in all
three bands.

Report totals for the original words and separately the poses with
all three target masks. Compare target and largest alternative mass
within a pose, and count the single draws with more mass on some
other single category. Give the same weight to each word in the mean.
Show the first six original single draws in trial order with their
unplaced source maps. Include the raw counts and pose indices for
every draw. There is no test of a selected rival or a claim of
recognition. Keep evaluation labels out of the generator.
