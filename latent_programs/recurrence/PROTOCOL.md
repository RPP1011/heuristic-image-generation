# Which local shapes recur when a word is spoken?

[Tracing the sources](../provenance/README.md) revealed that much of
the learned subject can fall outside the named object. Test whether
the positions of edges and texture relative to a patch center help
distinguish independent observations of the word from their surroundings.
Use the trace results only to motivate the question. No evaluation masks,
source scores from that audit or noun-specific choices enter fitting,
generation or selection. No reader chooses an output.

## Observations and transfer

Keep the [6,060 original photos, 64 words, 16 eight-photo lessons,
prompts and seeds](../run/discovery/challenge.json). Use only RGB,
speech and pointing. Keep [timing](../contours/timing.py), speech
rules, radius, competing terms, color and motion estimates from the
[prior method](../referents/PROTOCOL.md). Measure unsigned gradient
orientation histograms, contrast and relative light around local
centers at two scales. Learn a shared regularized inverse covariance
of feature differences within original photos. Each word accumulates
the positive minus negative patch feature mean in each of its photos.
Use blurred cursor mass for positives, locations away from the cursor
in the same photo for negatives and the previous mention weights.
Account for reflection. Subtract a photo's own contribution to its
word statistic when estimating that training photo. Lessons may change
only the new words. Keep all shared coefficients fixed.

## Fresh test

Use all matched events on COCO train shard 13, disjoint from training,
lessons and prior held-out shards. Read only IDs, RGB and narrations.
Freeze predictions before reading annotation masks. Match exact
category names and use the [earlier grid, size bands and measures](../seams/DIAGNOSIS.md).
Compare the previous graph, adding a common structural prior shared
by all words, a cyclic exchange of word-specific structures, and the
proposed word-specific fit. Change only a unary term in the graph.
Report region overlap, precision, recall, center hit, boundary F1,
best rival, how often a different category overlaps more, severe
misses and log area error. Also test the structural responses *without*
a test point. Use the word and RGB to predict a field before applying
the graph. Measure its probability of ranking a target cell above
a non-target cell with half credit for ties. In photos with multiple
matched terms, report the same measure on disjoint target versus
other named locations. Retain missing cases and counts.

For evidence of word-specific transfer require positive paired lower
limits for the unpointed field over both common and exchanged controls
on the multiple-term comparison. Require positive lower limits for
improvement in graph overlap and reduction in wrong-object rate over
the previous fit to claim a downstream gain. Report failures and all
conditions. Average within photo first, with paired pointwise 95%
intervals from 4,000 resamples at seed 734721.

## Generation and direct control

Freeze the estimator, grouping and composition procedure before mask
scoring. Use every one of the following settings regardless of scores.

1. The published [visibility edit](../layout/CONTACT.md) with the
   original subject estimates.
2. Use the new graph and preserve every contributing photo triple
   and reflection. Re-register the subjects.
3. Use the same graph and also regroup the observations by agreement
   of local structure, retaining three independent positive contributors
   to each pose and using the same candidate pool.

Keep the earlier mean background per pose index, material model, single
renderer, layout, seed and prompt. Switching fits can change learned
subject geometry, materials and region IDs. Keep hand-editable coordinates
and a hand-written decoder test. Confirm unchanged original programs
after adding lessons. Preserve all 520 full outputs in each condition,
including 200 pair images, and 32 reference attempts each. Check reversal
invariants, changed silhouettes, overlap, all four image diagnostics and
source resemblance. Report paired intervals by term or pair. Review
the full galleries. Apply the [DreamLite2 minimum](../quality/PROTOCOL.md)
before human judgments. No proxy or partial success meets that bar.
