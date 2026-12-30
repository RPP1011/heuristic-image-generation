# Signed local spatial frequencies

Add 53 signed DCT coordinates on the same 12 × 12 support to each original 71-value continuous record. Use a normalized cosine basis and omit the DC term. Keep all luminance frequencies with horizontal + vertical orders 1–7 and opponent-color frequencies of order 1–3. Compare the following fixed representations.

- baseline71 covers the original 62 gradient PCs and nine color measurements.
- magnitude adds only the 53 absolute frequency coefficients and controls added dimensionality.
- luma adds the 35 signed luminance coefficients.
- primary adds all 53 signed coefficients (124 values per site).
- budget71 replaces 53 low-variance edge coordinates with the 53 signed coefficients, retaining nine dominant gradient PCs and nine original color values.

Evaluate inversion of visible full frames separately from prediction of absent pixels. Full-frame decoding reuses the four-nearest records, 384 seeded training sites per discovery frame and local ridge solver of the prior experiment. For masked decoding fit four side-specific strip predictors from fully visible neighboring descriptors, then combine their predictions with fixed inverse-square distance weights. All readouts are fitted exclusively on the discovery split. No validation tuning. Report mean per-image RGB PSNR, luma SSIM and luma absolute error plus paired uncertainty. These are feature-fidelity and conditional-prediction tests, not compression or random image generation.
