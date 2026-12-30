# Feature reconstruction and wheel localization

Open **round2/inverse/feature_reconstruction.html** offline to compare the first 12 validation photos. The PNG shows the first four. The earlier wheel experiment and its setup instructions are in README.md. All runs used local CPU and frozen non-neural image features.

## What the encoder preserves

A regularized linear decoder recovers recognizable 168 × 168 views from the measurements before the patch classifier picks a single word. The discrete hierarchy preserves some spatial structure but loses color, texture and border information. The strongest result uses direct local appearance measurements. Reconstructing an observed scene leaves open whether the model can predict a missing region or generate a new scene.

| Feature record | Mean RGB PSNR, dB ↑ | Luma SSIM ↑ | Luma MAE ↓ |
|---|---:|---:|---:|
| All 71 measurements | 24.57 | .735 | 9.89 |
| Nine color statistics | 23.34 | .683 | 11.07 |
| Nine color statistics, 54 bits | 23.27 | .671 | 11.31 |
| Nine color statistics, 36 bits | 22.42 | .604 | 13.47 |
| Three mean color coordinates, 24 bits | 20.63 | .528 | 16.09 |
| Three mean color coordinates, 10 bits | 19.97 | .484 | 17.91 |
| L0 patch IDs | 14.95 | .446 | 34.52 |
| L0 and L1 IDs | 14.65 | .390 | 35.33 |
| L1 pattern IDs | 13.43 | .327 | 40.64 |
| 62 gradient coordinates | 12.98 | .497 | 46.07 |
| L2 group IDs | 12.44 | .286 | 47.98 |
| Constant training mean | 11.60 | .344 | 56.51 |
| L0 shuffled within each image | 11.55 | .116 | 55.19 |

The decoder fit uses 320 PACO-LVIS discovery photos. The averages are over 80 separate validation photos, also used in prior feature diagnostics. Metrics are averaged per image. The reference uses area resampling of a full 192 px square view. The feature extractor uses its own resize filter. The original pixels supply training targets and evaluation references. At inference, only the selected feature records enter the linear map to 3 × 3 RGB blocks. No labels, patch retrieval or image library are needed.

- The continuous record contains 62 gradient PCA coordinates and nine color statistics. The compact versions uniformly quantize normalized color coordinates over the encoder's clipped range. The 10-bit version uses 4 bits of brightness and 3 bits for each color difference. The 992 possible L0 IDs also fit in 10 bits. Both grids have 53 × 53 sites. Counts are nominal per-site payloads, excluding decoder storage and file overhead. The experiment uses unpacked arrays.
- The continuous and compact fits use 2 × 2 neighborhoods and 122,880 sampled training blocks. ID decoders sum weights for each ID and relative position in a 4 × 4 neighborhood using 245,760 blocks and 18 conjugate gradient iterations. The 53, 49 and 41 sites per side at L0, L1 and L2 cover progressively less of the frame. Clamping at boundaries visibly stretches the edges. These results measure particular decoders. Decoder size, sampling and spatial support differ.
- The next useful test is to predict hidden blocks from surrounding IDs after excluding all overlapping receptive fields. Compare a model that keeps a separate compact appearance record with one using IDs alone, matching total storage and scoring only the withheld pixels.

## Parallel wheel experiments

Each method selects one point from 4,100 sites across four views of a whole image. A hit requires that point to land inside the target mask. The two new columns include all 100 remaining car-wheel photos and 200 seeded bicycle-wheel photos outside the previous 2,101 frames in PACO-LVIS train, accepting any annotated wheel of the target class. The preceding three columns reuse earlier benchmarks and their original target definitions.

| Model | Cars / 186 | Other cars / 300 | Bikes / 257 | New cars / 100 | New bikes / 200 |
|---|---:|---:|---:|---:|---:|
| Previous directional ridge | 10 | 13 | 15 | 6 | 5 |
| Cross-scale transfer | 5 | 9 | 21 | 5 | 3 |
| Pairwise agreement | 8 | 6 | 19 | 4 | 7 |
| Additive control for pairs | 9 | 8 | 24 | 4 | 10 |
| Image-balanced ranking | 14 | 18 | 19 | 3 | 5 |
| Fixed point | 5 | 0 | 22 | 0 | 12 |
| Supervised Hough votes, 900 masks | 22 | 22 | 16 | 15 | 8 |

Keep the previous directional ridge as the low-label baseline. No primary branch improved the new car score. The bicycle gain from pairwise agreement was smaller than the additive control's gain. Cross-scale direction improved embedding prediction on shared pixels but did not improve pointing. Ranking looked promising on previously used images and failed to repeat on the new sets. The fits used the same 58 calibration car masks, with 50 reachable images for ranking. The Hough model has far more supervision. Small counts make method rankings uncertain. The new sets lack negative images, so false-positive rates are unknown. In 22 new car and 11 new bicycle photos, no grid point fell inside a target mask.

Each branch includes a plan, implementation, weights, predictions and reproduction notes. See round2/scores.json for paired comparisons, including controls. Two independent replays of the original ridge agreed on all 1,043 winning locations and scales.

## Run from the extracted wheel_relations directory

Use Python 3.12. The following checks and single-image decoder require no reference dataset. Replace example.jpg with any local photo. The output folder receives 11 decoded views.
 
```bash
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python test.py
python round2/verify.py
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round2/inverse/decode_photo.py example.jpg decoded
```

For a full replay, work in a copy. Follow README.md through python encode_cpu.py to recreate the original photos, targets and grids. Keep the bundled baseline weights and predictions. The following commands regenerate the decoders, check all 1,040 metric rows from images and replay 33 outputs via the standalone decoder. The final section recreates new masks and predictions, then scores them together. Refer to the branch READMEs for optional checks. Floating point and image decoding differences can change exact outputs.

```bash
set -e
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round2/inverse/reconstruct.py
python round2/inverse/continuous.py
python round2/inverse/compact.py
python round2/inverse/report.py
python round2/inverse/gallery.py
# Optional static chart requires Node.js and @napi-rs/canvas
# node round2/inverse/plot.cjs
python round2/new_split.py paco.zip
python round2/reference.py
python round2/scale/scale.py fit
python round2/scale/scale.py validate
python round2/scale/scale.py predict
python round2/context/context.py
python round2/readout/run.py --refit
python round2/eval_round.py
python round2/verify.py
```
