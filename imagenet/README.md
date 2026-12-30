# ImageNet-1K without neural networks

**Use the pairwise classifier for top-1 accuracy.** It scored 66.366% on the 50,000 ImageNet-1K validation images. The latest experiment added 384 learned arrangements of nine regions at three spacings. It scored 66.310% top-1 and 83.618% top-5. The top-1 result fell by 28 correct predictions, so the experimental classifier remains optional.

Read [the results](MOTIF_RESULTS.md) and [the method](ARRANGEMENTS.md). Download [patterns.html](patterns.html) and open it locally to explore the 384 learned patterns. No dataset photos are included.

In a Git checkout, run `python restore_weights.py` from this directory first. With NumPy installed, `python verify_motifs.py` audits both classifiers from their saved predictions. With the CUDA environment in [BASELINE.md](BASELINE.md), run `python compare_reduced.py photo.jpg` for the top-1 model or `python classify_motifs.py --explain photo.jpg` for the new experiment.

## Earlier spatial model


The preceding pairwise classifier reached **66.366% top-1 and 83.568% top-5** on the 50,000 validation images. The repository contains the training scripts, fitted weights, validation class IDs, and experiment records. ImageNet photographs are excluded. See [the spatial study](SPATIAL_RESULTS.md) and [the earlier comparison](RESULTS.md).

## First run

Use Python 3.11 or later. From the repository root, reconstruct the large checkpoints from the tracked files under `weights/`. The script checks SHA-256 before installing each model and preserves existing files.

```sh
cd imagenet
python restore_weights.py
sha256sum -c SHA256SUMS
python -m pip install numpy
python audit_layout.py
```

For inference install the CUDA dependencies in [requirements.txt](requirements.txt), then run `python compare_reduced.py /path/to/image.jpg`. For training instructions see below. Run the model scripts from this directory.

# Does patch layout add evidence on ImageNet-1K?

The revised model reached **66.366% top-1 and 83.568% top-5**. It gained 79 correct first choices and lost 31 top-five hits relative to the original run on the same 50,000 validation images. Use `python compare_reduced.py photo.jpg` for this version.

See SPATIAL_RESULTS.md for the measured changes and the limits of the comparison. The original classifier and training pipeline are included. The new branch uses only the same ImageNet training images, numeric class labels and the visual vocabulary fitted from scratch by that pipeline. All model fitting uses empirical distributions, PCA, ridge regression and small searches on labeled training subsets. There are no neural networks, pretrained embeddings, teacher predictions, or gradient-based training steps.

## Use the files

Run these commands from the extracted folder. NumPy alone is sufficient for the prediction audit.

- `sha256sum -c SHA256SUMS` verifies the unmodified archive.
- `python audit_layout.py` recomputes the new counts, comparisons and paired approximate intervals from the saved top-five integer IDs. The original archive's `python views.py` audits the earlier inference experiments.
- `python final.py photo.jpg` runs the earlier classifier. `python predict.py photo.jpg` runs the first spatial correction. Run `python compare_reduced.py photo.jpg` for the revised correction that omits the unordered outer product. All three accept several filenames. Scores rank the classes and are not probabilities. The input is the original image. Inference requires CUDA with the dependencies in requirements.txt, a C compiler, and development headers for the Triton kernels.
- See BASELINE.md for the earlier implementation and RESULTS.md for its original results. The data are the pinned full-resolution ImageNet-1K mirror in manifest.json. ImageNet images are not distributed in this archive. The prior run checked a sample against ILSVRC. The shard checksums pin the experiment to the same mirror.

## The representation

A local visual pattern has a soft assignment to each of 992 diagonal Gaussian components. We evaluate 12-pixel patches on seven resampled views with nominal short sides 288, 204, 144, 102, 72, 51 and 36. The patch steps in pixels are 9, 6, 6, 3, 3, 3 and 3. We pool evidence from each patch and its reflection at the same location. Original photographs are center-cropped to an aspect-ratio bucket up to 3:2, as in the earlier implementation.

Each patch votes into an 8×8 grid in image coordinates. Bilinear weights spread a vote over neighboring cells. We divide by the number of patches at each scale to keep large views from dominating. After cell normalization and square roots, we project each histogram onto 128 partially whitened principal directions. The PCA fit uses 2,048 images from the fitting subset of 64 shuffled training shards. It uses no labels. The grid of projected histograms is called H below.

| Feature group | Dimensions | Statistic |
|---|---:|---|
| Appearance | 31,744 | 32 first moments per visual pattern, covering local edges, color and surrounding edges. |
| Unordered | 16,384 | Outer product of the image-wide average of H. |
| Local | 16,384 | Sum of outer products of mean-centered cells, measuring which patterns occur together within a region. |
| Vertical | 16,384 | Cross-products of a centered cell with cells one and two steps below it, with weights 1 and 0.7. |
| Horizontal | 16,384 | Cross-products toward the middle from each side, using the same two distances. |

The total is 97,280 coordinates. Each group receives a signed square root, independent length normalization and int8 storage. The initial appearance and unordered groups constitute the position-free comparison. Local statistics depend on the membership of regions, yet ignore their ordering. The vertical and horizontal groups use the ordering. In the synthetic checks a permutation of the grid leaves the first two grid summaries fixed and changes both directional summaries. A horizontal flip preserves all four. Vertical reversal transposes the vertical table, providing a separate check on the confirmation images.

## Fit and transfer

The initial solver uses 1,241,487 training images. For each of the 310 training shards the fixed split reserves 80 other rows for development and 48 for confirmation. The dictionary, PCA and coordinate means exclude both holdouts. The earlier full classifier was fitted on all training rows. It is therefore excluded from the proxy comparisons on these training holdouts.

The solver centers and renormalizes each group, adds a diagonal penalty based on each coordinate's between-class variance and fits a shared multiclass ridge system. Each prefix is solved separately using the same block factorization. The penalty and class score exponent are chosen solely for the position-free control. We then compare adding same-cell information alone with adding all three spatial groups. The contribution is the difference between the spatial and position-free coefficient matrices after class scaling and zero padding. This removes the direct appearance prediction from the update. The change can include refitting the appearance coefficients as well as effects of the new coordinates.

We quantize that difference to four bits with one scale per 64 coefficients and class. The development choice is recorded before counting confirmation outcomes. The full correction is refitted on all training rows. The earlier classifier's original three views remain unchanged. Because the proxy and the original model have different score scales, we preselected a conservative transfer factor, the smaller of 0.35 and 0.30 times the chosen proxy weight. The correction acts on the final class scores. The rule only proceeds to the validation comparison if the compact classifier improves on confirmation. This transfer is a heuristic. A gain on a smaller classifier need not transfer to the stronger system.

## Second comparison

The unordered outer product hurt the first compact model on both training holdouts. For the next experiment we removed its 16,384 coordinates and compared spatial features directly with appearance. We reused the sufficient statistics for the retained coordinates. We selected the penalty and score exponent on appearance alone, then tried four ratios of spatial to appearance regularization and the same fourteen correction choices per ratio. The second correction was scheduled for validation if the packed result beat both the appearance control and the first compact model on development. Its transfer factor follows the same rule as before. We saw the first confirmation results before planning this change. The second confirmation is a repeated measurement.

## Reproduction

Use a clean work directory. For a fresh fit of both branches first run `bash run.sh` from the baseline, then `bash run_spatial.sh`. To reproduce only the new experiment use `bash run_spatial.sh` with the supplied original parameters. The latter script downloads pinned shards that are absent, fits the new axes and spatial classifier, recomputes original scores and evaluates the frozen correction. The run used a single A100 80 GB GPU, about 250 GB host memory and a 390 GiB temporary disk. The disk estimate is for the new experiment alone. The original training run needs more space. If the original feature bank is present, account for its space separately. Numerical reductions across GPU versions can change close decisions.

The actual run overlapped downloads, encoding and training-set sums. The script runs those stages in order. For a fresh experiment, use a new directory without spbank, mu.npy, base, stats.pt, layout_hold.i8 or any cached training data from other settings. The second comparison needs the statistics checkpoint, about 22 GB, and the original holdout cache. Leave SAVE_LAYOUT enabled for the complete experiment. If a complete checkpoint and matching holdout exist, `python fit_layout.py resume` repeats model selection and refitting. The scripts overwrite experiment outputs. The validation scores are paired on the same 50,000 images in numeric shard order. These images have already been used for previous evaluations.
