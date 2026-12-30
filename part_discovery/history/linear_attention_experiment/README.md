# Direct non-neural generation with linear attention

Start with the COCO experiment. Open the separate offline walkthrough for 32 matched examples. The COCO experiment uses a newly fitted dictionary. The smaller CPU test uses a single-scale adaptation of the saved ImageNet encoder. The two runs differ in data, dictionary and resolution and are not a controlled comparison of these factors.

## COCO at 128 × 128

From the coco directory, run python check.py to recompute paired tests and intervals with NumPy and SciPy. Run python viewer.py to rebuild the walkthrough from the measured examples and fixed report template. In each saved grid, rows follow the prompts in coco_sample.py. The columns show the clipped Gaussian sample, local predictor, uniform context and attention. The viewer interpolates no new samples.

To repeat training and generation on a CUDA worker, run the following in an empty working directory containing copies of the three coco_*.py scripts. The original worker ran PyTorch 2.8.0 with CUDA 12.8, numpy 2.3.2, pillow 11.0.0 and pyarrow on an RTX PRO 4500 Blackwell. Allow 10 GB temporary disk space. Training uses GPU tensor math and direct linear solves. No neural model, backpropagation, image teacher or text encoder is used.

```sh
python coco_data.py
python coco_fit.py 8
python coco_sample.py
```

The input is the first eight training shards and first 1,000 eligible records from the first validation shard of [AKCIT's COCO 2017 mirror](https://huggingface.co/datasets/AKCIT/coco2017-captioning). Check hashes against prep.log for dataset drift. Images with a side shorter than 128 are skipped. Full frames are resized to a square, which distorts some objects. COCO Consortium annotations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original photographs carry their own terms. See [COCO terms](https://cocodataset.org/#termsofuse). No dataset photos are included.

The denoising parameters in params.npz cover all three methods. Prompt-specific priors are rebuilt from training images by coco_sample.py. The script scores caption overlap plus a manually chosen keyword bonus, fits a whole-image Gaussian on 96 examples per prompt and samples through 40 principal axes. These are 16 fixed prompt tests. Different prompts require changing prompts and keywords and refitting the priors. This experiment does not test arbitrary prompt interpretation. Sampling from the fitted Gaussian requires no spatial cutouts or stitching.

For each noise scale, fit 128 centers with k-means over patch features sampled from the first 384 training photos with added noise. Square roots of normalized radial basis weights form nonnegative keys and queries. The values contain color and texture measurements. The attention and uniform predictors use equal-length feature vectors. Each predicts negative standardized noise using regularized least squares. The local predictor has fewer features. A deterministic update uses the change in noise scale times predicted negative noise. All three methods share a draw and the same noise. PSNR is measured on individual corruptions of real photographs, not on trajectories starting from a Gaussian sample.

The 16-topic judge is an independent random Fourier feature ridge classifier trained on the same training set using caption keyword prefixes. It uses colors and gradient statistics. Keyword prefixes can be ambiguous. The 361 single-topic real examples yield only 43.77% accuracy. The synthetic distribution is artificially concentrated by the prompt selection, which can make the judge favor unrealistic class averages. Scores are diagnostics. The paired binomial tests condition on these prompts and fitted models. The bootstrap for denoising resamples 1,000 validation IDs. MMD in scores.json uses pooled color, contrast and gradient features compared with the 361 single-topic examples. Topic frequencies differ. Neither score measures human preference.

## Small CPU check with the actual ImageNet dictionary

Run these commands in the archive root with Python, NumPy, SciPy, Pillow and scikit-learn. 

```sh
export OPENBLAS_NUM_THREADS=2
python test.py
python generate.py photos --label 4 --seed 45 --out water.png
python generate.py digits --label 8 --seed 70 --out eight.png
```

The 18 photo topics in order are sky, trees, mountain, city, water, grass, earth, sand, snow, road, paving, fence, wall, window, floor, storage, table and cloth. Use the same sample count and seed across modes. Saved batches draw all PCA coefficients before drawing pixel noise, so a single draw with the same seed differs from the first draw in a batch.

The saved encoder.npz contains the fixed PCA and mixture parameters needed for inference from the project's code.pt. `export.py` checks the specific checkpoint hash and columns. The CPU implementation uses float32 arithmetic, an edge-extended 12 × 12 token grid, one scale and one orientation. It reuses the encoder parameters without the classification heads. `test.py` checks the projection matrices, token layout, normalized attention against explicit pairwise products, batch isolation and seeded sample replays. To refit from the old study and public digits, run the commands below. The photo test treats each crop as a complete image, never composing strips. The held-out split keeps both crops of each source together.

```sh
python prepare.py photos /path/to/scenery_study.html
python prepare.py digits
for data in photos digits
do
  python denoise.py "$data"
  python evaluate.py "$data"
  python audit.py "$data"
done
python gallery.py
```

Per-dataset results.json contains the continuous image metrics. The secondary audit uses rounded RGB outputs. The extra 36px gallery can be rebuilt after preparing the data. Photo credits are in credits.json, with CC BY-SA 4.0 for photo adaptations as in the source study. Digit data are the UCI Optical Recognition of Handwritten Digits dataset by E. Alpaydin and C. Kaynak via scikit-learn, DOI 10.24432/C50P49.
