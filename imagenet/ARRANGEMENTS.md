# Recurring visual arrangements

The experiment asks whether a statistical classifier gains useful information by learning recurring arrangements of more than two regions. See [the results](MOTIF_RESULTS.md) for counts, paired changes, and controls. [Open the atlas](patterns.html) locally to inspect all 384 patterns without a GPU or network access.

## Running the model

Work inside this directory. In a Git checkout, run `python restore_weights.py` first. For the NumPy-only verification run `python verify_motifs.py`. This uses the saved predictions and numeric labels. Use the CUDA environment described in BASELINE.md for inference and training.

```sh
python compare_reduced.py photo.jpg
python classify_motifs.py --explain photo.jpg
```

The first command runs the previous spatial classifier. The second adds the ordered-neighborhood classifier. The extra output reports the six templates with the largest absolute contribution to the new winner's margin over the runner-up. A positive contribution favors the winner. A negative contribution favors the runner-up. The grid location is the highest weighted match for that template, in zero-based row and column order. The classifier pools many locations and residuals, so that location alone cannot explain the contribution. IDs correspond to the offline atlas. Scores are ranking values.

## What the model learns

1. **Represent the image.** Start with an original encoded photograph from the pinned full-resolution ImageNet-1K mirror. The earlier model uses three views at a short edge of 480 pixels and a spatial correction. The new branch shares the 288-pixel view of that correction and reuses its seven scales and 992-component vocabulary. It constructs a second grid with 12 rows and 12 columns. Each cell receives soft votes for local appearance patterns. We project these histograms onto the 96 leading axes of the earlier spatial model, fitted on training data.
2. **Collect nine-region neighborhoods.** Sample a 3×3 arrangement at steps of one, two and three cells. These span three, five and seven cells of the image grid. All nine samples must be inside the image. This gives 100, 64 and 36 windows respectively. The steps receive weights 1, 1.35 and 1.70 at inference.
3. **Keep or remove ordering.** For the unordered control, average the nine cell vectors and keep 96 principal coordinates. For the ordered version, keep the first 48 average coordinates. Subtract the local mean from the first 64 channels of each cell and concatenate the nine differences in row-major order. PCA compresses those 576 values to 48 contrast coordinates. Two parts with similar appearance can therefore be distinguished by the arrangement of their neighbors.
4. **Learn a vocabulary.** Use 96 fitting images from each of the first 64 shuffled training shards. This yields 6,144 images and 1,228,800 neighborhoods. A balanced subset of 40 windows per spacing per photograph fits the contrast transform. Each arm learns its own 384-component diagonal Gaussian mixture, initialized by ten k-means updates and refined with fourteen expectation-maximization updates. Half the spatial training images use horizontally mirrored neighborhood order. Inference pools both orientations. Class labels do not enter the vocabularies. These patterns are statistical groupings of textures, edges and colors. They have no assigned semantic names.
5. **Pool and fit.** For each component collect its soft count plus first and second standardized deviations from its distribution. Each arm yields 384 × 193 = 74,112 features. Signed square roots, partial within-component normalization and whole-vector normalization precede int8 storage. A multiclass ridge system is solved by block Cholesky. Class weights are packed to four bits with a separate scale per group of 64 coefficients. All stages are non-neural. There is no gradient optimization, pretrained vision model, or teacher classifier.

## Controls and model selection

We reproduce the compact appearance-plus-pairwise classifier on the original splits. We compare it with the addition of either neighborhood representation. Both have the same feature dimension and number of mixture components. Because the PCA inputs differ and the mixtures are independently fitted, the difference between these classifiers includes representation and fitting effects. In a second check we permute the eight outer cells of each window, preserving its center and all its constituent cells. This preserves the unordered representation exactly while disrupting orientation and adjacency. That diagnostic measures sensitivity to corruption of learned geometry.

The fitting, development and confirmation partitions contain 1,241,487, 24,800 and 14,880 training photographs. We test four penalties, three class-scale exponents and thirteen blend strengths per arm. The choices use top-1 on development. The compact scores and mixture searches are in motif_choice.json. The blend search adds a multiple of the auxiliary score to the pairwise score. The 14,880 confirmation images have been used in earlier experiments. The full 66.366% classifier was fitted on all training rows, so it does not participate in these comparisons.

Only the ordered model is a candidate for transfer. Its coefficients are refitted on all 1,281,167 training images. The learned dictionary and centering remain fixed. The preselected transfer rule uses the smaller of 0.25 and 24% of the compact blend multiplier. This is a heuristic for a stronger classifier on a different score scale. We proceed to full validation only if the ordered blend improves on the compact baseline on confirmation. Validation covers all 50,000 labeled images from the same benchmark used previously. No validation labels enter the predictions. The results measure this particular transfer rule. They do not determine the best possible weight on the full classifier.

## Inspecting the templates

The atlas uses the 14,880 confirmation images after model selection. Its diagrams display the average relative difference between the nine regions weighted by each template's soft match strength. Select any square to see how other regions compare with it. The class associations are descriptive statistics of those same matches, smoothed by 12 average images per class. They are not used during classification. No dataset photographs are included.

## Reproduction

Use a clean working copy. Run `bash run_motifs.sh` to repeat this experiment using the original trained classifier files. For a full rebuild, run `bash run.sh` and `bash run_spatial.sh` first in that order, following BASELINE.md and the previous spatial study. The later experiment depends on their fitted objects. Source downloads are checked against the pinned shard hashes when they are first fetched.

The arrangement experiment used one A100 with 80 GB VRAM, about 250 GB host memory and 515 GiB of temporary storage. Budget more space when retaining earlier training caches. The actual run overlapped downloads, encoding and preparation. Numerical differences in decoding, parallel reductions and linear algebra can affect near ties. The scripts reuse caches and replace outputs. Avoid mixing different runs in motifbank, proxy or base. Running `python pattern_viewer.py` regenerates the viewer using the small standalone file arrangements.json and the class list. To rebuild the atlas data from the matching cached confirmation cells run `python atlas.py`.
