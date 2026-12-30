# Masked appearance test

Use the common group's exact train and validation holes. Mask first, then extract only fully visible sites. No target pixels at inference. For each hole, sample two nested, fully valid square rings of L0 contexts. Pool those rings into eight bins per side. Fit separate linear models with the same data, augmentations and penalty. Predict an RGB residual above the inner-ring mean on a 12 × 12 grid, then bicubically upsample to the 36 × 36 target.

- **primary** uses nine six-bit appearance channels (54 bits per L0 site) plus eight four-bit oriented edge summaries (86 total). Edge summaries come from the 62 frozen prequantization PCA axes.
- **color54** removes the oriented edge summaries.
- **mean10** uses three mean opponent color channels at 4, 3 and 3 bits.
- **mean24** uses the same mean channels at eight bits each.
- **flat** predicts a single color using the 54-bit variant's mean inner-ring color, with no learning.

Train on 4 holes per discovery image, augment with eight rotations/reflections and match vector signs and orientation bins. Fit a shared pixel regression per variant with fixed penalty 0.5 times the mean diagonal of the feature Gram matrix. Test on one hole for each separate validation image. These bit counts describe quantized features, excluding position and validity masks, model weights or storage overhead. Keep all results and choose no variant or regularization based on the validation images.
