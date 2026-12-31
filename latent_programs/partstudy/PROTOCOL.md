# Do inferred parts carry information about a word?

This development pilot reuses the existing Profiles splits. They have been scored in other experiments. They are disjoint from the fit photos but are not a new confirmatory test. No changes to earlier data, splits, scores or generators are allowed.

## Fitting

Use the 64 original words and 16 eight-photo lessons from the frozen [challenge](../run/discovery/challenge.json). Read all 3,052 [Recurrence](../recurrence/README.md) training supports. Earlier programs estimated these foreground regions from photos, speech and pointing. They can contain pieces of other objects. Use the word only to collect demonstrations. Provide no object labels from annotations, category-specific rules, part counts, fitted RGB or silhouettes from the evaluation images.

1. Apply [Profiles normalization](../profiles/model.py) to each training support. Center and scale the foreground on a 48-unit square, preserving aspect ratio. Retain the per-word raw arithmetic mean without reflection as a control.
2. Within each word, choose the support with highest mean intersection over union with the other supports, allowing horizontal reflection. Align observations by that reflection. Average up to seven nearest supports including the central example. Give this central example a separate 1/3 weight and the mean 2/3. This programmed rule aims to preserve coherent outlines when examples differ in pose.
3. Fit up to eight overlapping ellipses to this field. Test a shared finite dictionary of sizes and angles at every pixel center. Score each addition by its reduction of expected binary pixel error in previously uncovered cells, with foreground threshold 0.45, including a penalty for covering off-frame area. Stop after the first part if no further addition improves the score by at least eight pixel equivalents. Use no gradient updates. Freeze the programs and matched controls before inspecting benchmark scores.

## Tests

Render all 80 programs with the same browser surface renderer. Uniformly apply the same palette to make the individual components distinguishable. Record the effect of shifting component two right five units wherever it exists. Compare changed pixels with that component's visible support before and after. This tests editability. The term *part* here means a proposed geometric component. The index does not establish semantic identity, attachment or persistence.

Score normalized binary silhouette intersection over union on the earlier [COCO](../profiles/PROTOCOL.md) and [LVIS](../profiles/LVIS.md) splits. Supply only the word at inference. The true extent is used by the scorer to normalize the target. Compare the full program with the first ellipse alone, a one-word cyclic shift inside each vocabulary, a shared silhouette from the 64 original programs, and the thresholded raw mean for the same word. Use 0.5 for evaluation thresholds. Average instances in each image and word, then images per word, then words equally. Report missing words, original and lesson groups separately, and paired 95% intervals from 4,000 word resamples at seed 734721. Labels and masks are for evaluation only.

Require positive lower bounds versus both exchange and shared for evidence of word-specific transfer, and versus first and raw for added value of the decomposition, on both panels. Keep the resulting library outside the live generator. Matching normalized area is insufficient to demonstrate recognizability or object understanding.
