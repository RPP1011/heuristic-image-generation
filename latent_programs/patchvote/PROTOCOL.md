# Can a local memory distinguish two gestures in a new photo?

Motivated by [RSI-heuristic-learning](https://github.com/lidangzzz/RSI-heuristic-learning/tree/5a7867fab7fb1b91cc06e1866398833899be3612).
We use three ideas from its CoLA work. Give blocks of different sizes
comparable weight. Make memory predictions without seeing the query's
photo. Keep the one-time test separate from internal scores. No code,
labels, fitted classifier, rules, coefficients or data from CoLA are used.

## One-shot split

Use COCO train shard 17 at the revision in shards.txt. Read only image
IDs and RGB. Check disjointness against the earlier shards 6 through 16,
all training and lesson sources. Use timed Localized Narratives.
No need for segmentation annotations on this test. Retain every
photo with at least two distinct supported words with real pointer
samples. Take the same representative occurrence per word as the
previous timing procedure. Use the median within its spoken interval
without the learned timing offset. Include coincident pointers as ties.
No recognition model. No conditioning on test images during generation.

Fit memory only on the existing 2,924 original word observations from
the 6,060 training photos and eight observations per lesson. Each
descriptor sees the RGB and position only. Use the initial 64 words
for the normalizations. Keep the 16 additions independent. Withhold
one of five whole-photo folds at a time to score the original
training examples. Exclude that entire fold from the normalizations
and the comparison bank too. For the additions remove the queried
observation from that word's eight examples. Evaluate on shard 17
with the full training memory. Make no change to the rule between
cross-fitting and the new test. Report the other three previously
seen photo panels separately.

## Frozen comparisons

At two fixed field sizes describe local color, oriented edges and
texture. Standardize using only the training memory. Divide each
standardized group by the square root of its width and normalize
each row. Use the average group cosine to search within each
spoken word's memory, counting at most one match per photo per word.
Compare to one normalization on concatenated features, individual
blocks, all-neighbor averaging, a single nearest neighbor, and
shifting the query window half a frame. Primary score is the mean
of neighborhood means at 1, 3 and 5 (capped at available members).
For every pair of different words in a photo compare total score for
correct assignment vs exchange, award half on ties. This is a forced
two-way test with both words given. Report mean pairs within each
photo, then photos equally, and split off pairs involving new words.
Require better than chance and paired gains over the unbalanced,
single-neighbor, all-neighbor and shifted controls on the new panel.
Use 4,000 paired bootstrap samples, seed 734721. Freeze all scores
before evaluating the fresh panel. No tuning after the test.

## Causal generator change

In a separate intervention adjust the previous claims source score
with the specificity of the held-out memory response to the spoken
word at its pointer, relative to the other original words there.
Recompute pose sources before seeing the new test outcomes.
Use no masks from an evaluator, no render scoring for selection and
no source retrieval at generation. Keep learned shape and material
coupled by using the same three observations. Report any degradation
as well as gains. Compare to claims and the separate contour proposal.
Report the complete 520 draws, originals and lessons separately,
reversals, geometry, edits, resemblance and unsupported reference
attempts. Measure coarse target and rival weight against both,
requiring paired word gains with 95% intervals. No proxy qualifies
as parity or permits human annotation.
