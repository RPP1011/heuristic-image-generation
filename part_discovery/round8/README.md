# Whole-image latent capacity · experiment 08

The earlier vehicle model put most of the structure into a category-specific mean before its six inputs had any effect. Here there is one representation across photographs. It has no car or wheel model, category selector, prototype retrieval, object-centered crop or alignment stage. Every method uses classical linear algebra and statistics.

## Findings

A larger representation preserves content across scenes, but most of that content is supplied by the encoder. The learned sampler produces multicolored texture with poor object structure. The appropriate next goal is to improve prediction under a fixed input budget. Increasing the number of coefficients available to a reconstruction would answer a different question.

| Method | Input payload | Mean RGB PSNR | Mean luma SSIM |
|---|---:|---:|---:|
| Global PCA, 6 values | 24 B | 14.53 | 0.309 |
| Local hierarchy, 6 fixed values | 24 B | 14.54 | 0.312 |
| Global PCA, 1,024 values | 4,096 B | 20.93 | 0.475 |
| Local hierarchy, 1,024 fixed values | 4,096 B | 22.28 | 0.653 |
| Local hierarchy, 682 values with positions | 4,092 B | 24.08 | 0.701 |
| RGB cosine transform, 682 values with positions | 4,092 B | 21.83 | 0.573 |
| Color-decorrelated cosine transform, same budget | 4,092 B | 23.63 | 0.678 |
| JPEG, fitted to byte limit | 4,053 B mean | 30.58 | 0.943 |
| Local hierarchy, 2,730 values with positions | 16,380 B | 29.82 | 0.890 |

The whole-image PCA is a new general baseline trained on the same data. The previous car generator cannot encode these arbitrary images. At the 4 KiB budget the local sparse model exceeds the color-decorrelated sparse DCT by 0.45 dB, winning on 207/256 images. The paired image bootstrap 95% interval is 0.38–0.53 dB. JPEG remains far stronger for compression. Both the color-adjusted comparator and JPEG were supplemental checks. No lossy quantization or entropy coding was applied to the floating-point codes.

## Data and protocol

The [COCO unlabeled 2017](https://cocodataset.org/#download) [metadata archive](https://s3.amazonaws.com/images.cocodataset.org/annotations/image_info_unlabeled2017.zip) had 123,403 entries. Python 3.12 random.Random(8081) shuffled its original order. Take the first 2,304, with no category, quality or content filter. The first 2,048 fit the transform. The last 256 are held out. For conditional distribution fitting, 1,792 of the training images form the modeling pool and 256 calibrate shrinkage. Calibration shares the training transform. ID and JPEG digest checks found zero overlap with the previous 2,401 images. The sampled corpus still reflects the collection biases of COCO. Distinct hashes do not exclude near duplicates.

Resize each entire frame to 128 × 128 RGB with area interpolation. Aspect ratios are distorted. collection.json records the exact order, source images, file names, checksums and license IDs. licenses.json maps those IDs to the original dataset metadata. The first 12 held-out images appear in the gallery, with the first six in the figure, in shuffled order. The displayed versions have been resized or transformed for evaluation. No original JPEG collection is bundled.

## Representation and storage

Start with 2 × 2 groups of RGB pixels. At each scale from 4 × 4 to 128 × 128, join four neighboring children, center using a training mean and rotate with one shared orthonormal PCA basis. Retain 16 high-variance channels for the next scale and keep the rest as separately addressable residuals at that location. The full transform has exactly 49,152 coordinates, the same as the input sample count. It is invertible before dropping coefficients. This is a change of basis. The tree is a spatial hierarchy and has no identified object or part variables.

The coarsest 16 channels, 48 top residuals and 4 × 48 next residuals form 256 coarse values. That subset is different from selecting the 256 largest training variances. Dense storage uses a shared ordering by training variance, charging four bytes per float. Sparse storage chooses the largest absolute deviations from training means per image. Each one costs a two-byte index and four-byte amplitude. Missing coefficients revert to their training means. The archive file format adds headers, and the costs exclude the shared weights. At 16,384 dense floats the code is already larger than raw uint8 RGB. A DCT baseline uses the same rules. The color-adjusted DCT first rotates RGB by the training color covariance. JPEG uses a per-image binary search for a quality within the limit. All metrics are taken after rounding and clipping. PSNR is averaged by image. SSIM uses an 11 × 11 Gaussian window with σ 1.5 on grayscale, excluding a five-pixel boundary.

## Generation versus recovery

At each scale learn a shared collection of regularized linear Gaussian predictors for the residual. The input is the 16 parent coordinates plus differences between neighboring coarse states. K-means partitions normalized coarse features and local contrast. Each location uses the nearest partition, and each level shares parameters. Finer levels cap the fit at 96,000 sites by selecting whole training images. Estimate a scalar shrinkage toward the residual mean on the calibration split. Model weights are fixed for test. The root is sampled from a fitted mixture over 16 variables, then the model draws correlated residuals within nodes using fresh Gaussian noise, conditional on coarse context. It draws no training image at inference.

**Prediction.** Reveal only the 256 coarsest coordinates and predict the rest without noise. Constant fill gets 19.350 dB and 0.448 SSIM. The conditional prediction gets 19.443 dB and 0.454 SSIM. It improves PSNR on 240/256 but by only 0.094 dB on average, paired 95% bootstrap interval 0.083–0.105 dB. The uncalibrated variant gets 19.431 dB. With actual parent features available, the model explains 6.15% of residual variance at the 4 × 4 stage and 0.024% at the whole-image stage. These diagnostics describe a weak predictor. They do not show that the model learned object relationships.

**Sampling.** The first outputs use seed 8077 with no source or prompt. Compare 128 conditional draws and 128 independent draws. A texture check measures the standard deviation across locations of within-block grayscale standard deviations in 8 × 8 cells. Held-out images score 17.25, the conditional sampler 9.41 and independent coordinates 7.51. This check has no semantic interpretation. Even the conditional samples remain noisy with visible grid artifacts. Full-frame nearest training correlation is a limited copying check. The generation task remains unsolved.

## Reproduce locally

From the extracted part_discovery folder, use Python 3.12. Saved models enable offline tests and generation after installing the dependencies.

```sh
python -m pip install -r requirements.txt
export PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
sha256sum -c SHA256SUMS
python round8/verify.py
python round8/run.py draw --seed 2027 --output samples.png
python round8/run.py encode --input photo.jpg --budget 1024 --output code.npz
python round8/run.py decode --input code.npz --output recovered.png
python round8/run.py complete --input photo.jpg --output predicted.png
```

Budget is in four-byte units. The example stores 682 values and indices. Use --dense for fixed indices. Use --independent with draw to bypass the conditional distribution. The 35 viewer settings show saved images. Node tests use stand-ins for document controls and check image dimensions.

To refit, use the following commands in a separate copy. The download script reads the frozen manifest and verifies public image hashes. Refitting overwrites local result files. Implementations of PCA and k-means can differ across numerical libraries.

```sh
python round8/fetch.py
python round8/bench.py
python round8/prior.py
python round8/diagnose.py
python round8/stronger.py
python round8/jpeg.py
python round8/exhibit.py
node round8/plot.cjs
node round8/check.cjs
```

The final two commands require Node.js and @napi-rs/canvas. Results are in results.json, diagnostics.json, prediction.json, color_dct.json and jpeg.json. The per-image arrays are in perf.npz and prediction.npz. state.npz contains the shared transform and baselines. prior.npz contains conditional model parameters.
