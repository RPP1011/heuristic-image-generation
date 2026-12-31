# Does a change of pose preserve the noun?

This protocol was written before inspecting the new pose renders or their scores. It uses the [existing Quick, Draw! split](../partfirst/PROTOCOL.md) and the framing correction from the [earlier sketch study](../partfirst/README.md). That study has already used this test gallery. “Fresh” retains its original meaning of 52 evaluation nouns distinct from the 12 development nouns. Each noun has its own fit drawings. No generator, reader or pose selection may use these evaluation results for tuning.

## Primary comparison

Read all four fixed mixed settings of the two axes for every noun. Compare with all four corresponding settings that randomize the directions of individual strokes. Score **64-way top-1 accuracy on the 52 evaluation nouns**. Average the four scores within each noun first, including unchanged poses, failures and empty outputs. Give each noun equal weight. Report the paired difference **mixed minus scrambled**. Credit coordinated motion with improving this reader only if the lower end of the two-sided 95% interval for this difference exceeds zero. Test no other primary contrasts.

The uncompressed original and compressed neutral each have one query per noun. Compare neutral with original to measure the change from compression, and mixed with neutral to measure the further change from moving the strokes. Include uniform guessing and all 48 real fit sketches per noun queried against the same test gallery as calibration. Real sketch accuracy is a point of reference, not a ceiling. Top-5 and comparisons other than the primary contrast are descriptive.

## Frozen reader

Use the [prior image reader](../partfirst/SCORE.md) with one change to its original protocol. Apply [frame](../partfirst/checks.py) **to every gallery and query image** before extracting features. Rasterize human sketches with [sketch](../partfirst/score.py). Center the box of ink at least 20% as dark as the darkest pixel and scale its longer side to 113 pixels. Blank paper stays blank. This common frame removes cues from overall translation and size. Compare smoothed ink and gradient histograms against all 64 classes, using the mean cosine similarity to each class's three closest sketches among 48 withheld drawings. Supply targets only for grading. Share credit across exact ties at either cutoff. Blank paper gets chance credit.

Resample nouns with replacement 10,000 times, using NumPy's default generator seeded with 1729, first for development, then separately for fresh. Reuse each draw across all methods and both metrics. Report the 2.5th and 97.5th percentiles for every mean and paired difference. Intervals describe variation across these nouns, conditional on the fixed gallery, settings and scramble. They exclude variability from sampling artists or refitting. No adjustment for multiple comparisons.

This measures resemblance to independent sketches within a known vocabulary. Recognition can stay high if little moves. A claim about novelty, human naming or the physical meaning of a pose requires other evidence.

## Reproduction and output

Run from `latent_programs/` with NumPy, OpenCV and Pillow installed. The tests use synthetic data.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m unittest posebank.test_readout
OPENBLAS_NUM_THREADS=1 python3 -B -m posebank.readout
```

Inputs are `cache/partfirst/{train,test}.json` and `cache/posebank/renders.npz` in the [frozen vocabulary order](../partfirst/fetch.py). The [readout](../run/posebank/readout.json) includes SHA-256 digests, `splits.development` and `splits.fresh`. Each split contains `methods` and `pairs`. Estimates and intervals are fractions.

For noun `w`, `per_word[w].bank[0]` is neutral. For each mixed setting `i` from 1 to 4, pair `bank[i]` with `scrambled[i-1]`. The single uncompressed render is `original`. In each record `hit` is true only for a unique correct first choice, so a tie cannot count as an unambiguous identification when joining to novelty checks. The numerical `top1` and `top5` credits used for accuracy retain fractional ties. The rank is the target's midrank. Order displayed candidates by vocabulary index within ties.
