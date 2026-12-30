# Signed local spatial frequencies

Signed coefficients recover much more detail from visible patches. They give a small improvement in RGB error inside a hole, with little evidence for better structural similarity there. The tests address feature inversion and prediction of missing pixels. Neither tests unconditional generation, object recognition or compression.

## Mean RGB PSNR by image in dB

| Readout input | Values/site | Visible 80 | Visible 160 | Masked 80 | Masked 160 |
|---|---:|---:|---:|---:|---:|
| baseline71 | 71 | 24.574 | 23.637 | 15.552 | 15.192 |
| magnitude | 124 | 24.557 | 23.622 | 15.693 | 15.288 |
| luma | 106 | 27.622 | 26.826 | 15.681 | 15.304 |
| primary | 124 | 27.970 | 27.162 | 15.747 | 15.348 |
| budget71 | 71 | 27.995 | 27.178 | 15.819 | 15.327 |

The 80 validation images and 160 confirmation images are separate from the 320 discovery photos used for fitting. The same weights apply to both evaluation sets. Mean paired differences below use approximate normal 95% intervals across images with weights fixed, without correction for multiple comparisons.

- Visible confirmation frames improved by 3.525 ± 0.146 dB with primary, winning on all 160. Mean luma SSIM rose from 0.7073 to 0.8876. Signed luminance coefficients alone accounted for most of this gain. Removing sign erased the gain in this linear inversion test. At the original feature width, budget71 improved by 3.542 ± 0.148 dB.
- Masked confirmation crops improved by 0.156 ± 0.044 dB with primary, winning on 115 of 160. Mean luma SSIM changed by 0.00031 ± 0.00133. Budget71 improved by 0.135 ± 0.070 dB in RGB PSNR.
- A post hoc check grouped pixels by distance from the closest mask edge. Primary gained 0.217 dB over baseline71 within the first six pixels, 0.124 in the next six and 0.107 in the inner 12 × 12 square on confirmation. Additional local appearance information seems most useful near visible boundaries.

## What the readouts see

The baseline is the continuous pre-quantization descriptor with 62 gradient PCs and nine color measurements. The expansion reads the same 12 × 12 footprint with stride three on the 168-pixel grid. It applies an orthonormal DCT-II, omits DC, and divides by 96. The 35 luminance coefficients use (R+G+B)/3 and horizontal plus vertical order 1 through 7. The two opponent channels R−G and B−(R+G)/2 each add nine coefficients of total order 1 through 3. Luma adds only the signed luminance terms. Primary adds all 53 signed terms and magnitude uses their absolute values. Budget71 retains the nine dominant gradient PCs and original color terms with the 53 signed terms. This matches width only. Even 71 float32 values at 2,809 overlapping sites occupy much more space than 168 × 168 RGB bytes.

Visible reconstruction uses four nearby descriptors per 3 × 3 output tile, repeating edge indices. Each image contributes 384 unique tiles sampled with seed 328, for 122,880 rows. A centered ridge regression with penalty 0.001 times the mean Gram diagonal predicts each tile. Input resampling uses the encoder's triangular filter and targets use area resizing.

Masked reconstruction masks source RGB before extraction via round3.shared and reads only fully valid descriptor sites. Training uses four mask draws per photo for 1,280 examples, including repeated draws. For each side a separate centered ridge regression predicts 36 × 3 strips through the hole from two distances on that side and its opposite. Each distance averages the two neighboring descriptors along the strip width. Each side uses 15,360 aligned strips and penalty 0.35 times the mean Gram diagonal. Predictions blend with normalized weights proportional to (distance from side + 4)⁻² before rounding and clipping. These supervised linear fits use RGB targets only at training and scoring time.

## Replay

From relations after preparing the shared data and inverse dependencies, run the following.

```sh
export PYTHONPATH=.:round2/inverse
python round3/expand/run.py
python round3/expand/confirm.py
python round3/full_confirm.py
python round3/expand/test_expand.py
python round3/expand/depth.py
```

For one prediction with mask_weights.npz in place, use the following.

```python
from round3.shared import cases, load_case
from round3.expand.run import predict
i, y, x = cases('validate')[0]
patch = predict(load_case(i, y, x), y, x)
```

full_images.npz stores validation decodes indexed by ids. predictions.npz and confirm.npz store cases in (image ID, y, x) order and RGB uint8 arrays keyed by method. The metrics JSON files include per-image RGB PSNR, luma SSIM and luma MAE. full_weights.npz and mask_weights.npz store the fitted readouts. Test coverage includes full image replay, valid supports at all 441 permitted mask origins, sampled exact crop replay and invariance to perturbing hidden RGB and invalid baseline descriptors.
