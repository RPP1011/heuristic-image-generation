# What was under the learned subject?

The [layout experiment](../layout/README.md) changed position and
size but kept the same subject cells. The book still looks like food.
Test whether observations already show this problem before changing
the decoder. This audit is retrospective on training photos. Its
results are for evaluation only. Do not feed them, per-source truth,
category matches or inferred rankings into training or generation.

Use all 379 poses across all 64 base terms of the frozen
[regrouped fit](../run/referents/base-sources.json) and all 379 of
the earlier [fixed groups](../run/referents/fixed/base-sources.json).
The two fits used the same inference procedure on different groups
of RGB observations. Preserve their memberships and weights. For
each pose, trace all 16 locations within every 4 by 4 high-opacity
cell (at least 16/31) back through registration, mirroring and crop
to the three contributing photo coordinates. Verify every opacity
and every stored subject parameter on replay before scoring. Freeze
the map hashes independently of evaluation masks.

Only at scoring time use [evaluation masks](../knowledge/grounding.py)
as a coarse measure of what was present in these source regions.
No annotations for the 16 new concepts are required. Match exact
names only. Report missing matches separately. For a matched view
each mapped location votes for the named union, another annotated
union or neither, giving the target precedence. Outside coordinates
count as neither. Average using equal votes, first view alone and
the material shares for each region before spatial smoothing. Also
report how often two or all three views support the same target
location. Treat missing matches as zero support for the all-view
counts. Show conditional results where all three are matched.

Report the same quantities for the actual four single-subject draws
per term and all subject occurrences in the 200 pair scenes. Include
each reversal. Average poses or appearances within term, then give
terms equal weight. Disclose how many terms are represented. Report
pointwise 95% intervals from 4,000 resamples over terms (seed 734721)
and paired differences over common terms. No tuning, new fitting,
generation or ranking on these scores. Do not infer visual recognition
or the contribution of individual pixels to the final image.
