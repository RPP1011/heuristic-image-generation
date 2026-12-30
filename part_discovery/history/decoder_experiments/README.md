# Inside the image decoder

Open round3/decoder_lab.html offline. Select a pixel on either of the first two images to inspect its 284 inputs, fitted coefficients, and contributions. The bottom panel shows all 80 validation holes. The viewer computes the selected pixel from real float32 measurements and weights, with JavaScript double precision accumulation. The full views are saved reconstructions. Displayed scores describe this run.

## What the original model takes as input

The input is a whole photograph. Resize it to a 192 px square and apply the frozen 168 px view filter. Compute changes in brightness, vote into eight bins according to gradient direction, append RGB and pool to 56 × 56 cells. A moving 4 × 4 window of cells produces 53 × 53 patch records. Project the 128 normalized gradient histogram values onto 62 learned axes. Compute brightness and two opponent colors, each summarized by a mean and two directional contrasts. Concatenate these nine values with the 62 gradient coordinates.

For block (r, c), read rows r−2 and r−1 and columns c−2 and c−1, clamping each index to 0 through 52. Join the four records in row-major order. Multiply the 284 numbers by the same 284 × 27 matrix at every block and add 27 biases. Clip and round the output to form nine RGB pixels. Training used regularized least squares on 122,880 examples. There are 3,136 output blocks per image.

These are deterministic image features. The original 71-number decoder bypasses the 992-way patch classifier and all higher layers. The feature grid has 199,439 numbers for 84,672 RGB values. No learned prior or sampling process generates new grids. The structure branch separately estimates local missing-ID distributions given visible neighbors.

## Results

All scores below are means of per-photo RGB PSNR in dB, higher is better. The methods in each row used identical weights across both evaluation groups.

| Visible full frames | 80 validation | 160 car scenes |
|---|---:|---:|
| Original 71 | 24.57 | 23.64 |
| Add 53 unsigned cosine magnitudes | 24.56 | 23.62 |
| Add 53 signed cosine coefficients | 27.97 | 27.16 |
| Keep 9 gradient axes and 9 color terms with 53 signed coefficients | 27.99 | 27.18 |

Signed frequencies preserve light and dark positions. Keep the revised 71 as a reconstruction candidate. Its advantage over the 124-value record is tiny. Changing the inputs to the original classifier would require retraining and separate recognition tests.

| Missing 36 × 36 regions only | 80 validation | 160 car scenes |
|---|---:|---:|
| Structure using visible patch and pattern IDs | 13.46 | 13.36 |
| Appearance using 10-bit mean color | 15.67 | 15.18 |
| Appearance using 54-bit color statistics | 16.37 | 15.64 |
| Appearance using 54-bit color plus 32-bit edge summaries | 16.50 | 15.78 |
| Strip prediction with original 71 | 15.55 | 15.19 |
| Strip prediction with 124 | 15.75 | 15.35 |
| Strip prediction with revised 71 | 15.82 | 15.33 |
| Harmonic interpolation from adjacent RGB pixels | 17.73 | 16.81 |

The interpolation control solves the discrete Laplace equation inside the missing source region. It has direct access to the nearest visible RGB boundary. The learned methods use only complete feature footprints and different readouts. Comparisons within each branch isolate specific changes more cleanly. Added signed frequencies helped the masked strip predictor by 0.16 dB on the 160 car scenes. Luma SSIM changed by 0.00031. The structure branch lowered log loss on 7,840 fully hidden IDs from 9.762 to 8.891 bits per ID relative to unconditional training frequencies. Adding L1 over L0 alone lowered loss by just 0.003 bits. The detailed results include controls and uncertainty.

The next experiment worth running is to give each predictor the same boundary and learn residuals above harmonic interpolation. Report central-region error separately so that sharper borders cannot account for the entire gain.

## Protocol

The frozen ImageNet encoder runs locally. Discovery uses 320 PACO-LVIS photos without annotated car wheels. Four seeded placement draws per photo give 1,280 examples with 1,275 distinct image and location triples. Validation uses 80 separate images from the same selection. Confirmation uses 160 additional car-wheel photos from the earlier supervised wheel study. No wheel readout, labels or masks enter these reconstruction fits. All 560 image IDs differ. Neither group is a new external dataset.

Mask origins are multiples of three in [36,96] on each axis. Before encoding, replace every 192-grid pixel contributing to the 36 × 36 target square with a constant. Exclude sites whose combined resampling, gradient, pooling and patch footprints may overlap the hole. For structure training the model reads only the equivalent fully visible IDs of clean grids. Scoring uses the area-resized target. RGB scores for masked runs include only the hole. Do not directly compare their values with full-frame scores. The baseline controlled for finite boundary support by masking the same source rectangle. See each branch README and plan. Fitted methods used local CPUs and no neural networks.

## Run locally

Start inside the extracted directory with Python 3.12. The first verification and the demo need no dataset. The latter writes 12 PNG files, including full views, separate predicted crops, the target and the gray-masked input. Optional --x and --y set the upper left corner in 168 px coordinates.

```sh
python -m pip install -r requirements.txt
export PYTHONPATH=.:round2/inverse OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS
python round3/verify.py
python round3/demo.py example.jpg output --x 66 --y 66
```

For a full rerun use a copy. The original JPEGs, clean feature cache, masked case cache and bulk full-image array are omitted. The manifest identifies the exact COCO photos. Source digests are in source_sha256.json. The data loader retrieves the photos over the network. Rebuilding caches can use several GB of storage. After creating the image caches, the saved models can be replayed with the evaluation scripts alone. To reproduce training and rebuild the viewer, run all commands below.

```sh
set -e
export PYTHONPATH=.:round2/inverse OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python sources.py round3/images.json
python encode_cpu.py
python round3/shared.py
python round3/structure/stats.py
python round3/structure/run.py fit
python round3/structure/run.py eval
python round3/structure/run.py confirm
python round3/structure/test.py
python round3/appearance/run.py --refit
python round3/appearance/run.py --split confirm
python round3/appearance/check.py
python round3/expand/run.py
python round3/expand/confirm.py
python round3/full_confirm.py
python round3/expand/test_expand.py
python round3/expand/depth.py
python round3/evaluate.py control
python round3/evaluate.py predict
python round3/evaluate.py score
python round3/verify.py
python round3/viewer.py
```

The offline verifier recomputes masked metrics from the archived crops and checks ID accuracy and full-image summary means. For the original decoder the viewer uses the original round-two matrix. The rerun of the 71-coordinate control in the expanded experiment fits an equivalent matrix with minor floating-point differences. Results can vary slightly across numerical libraries.
