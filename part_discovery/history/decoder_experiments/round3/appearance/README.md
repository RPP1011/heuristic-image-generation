# Appearance from fully visible neighbor features

The model predicts the hidden 36 × 36 region using only valid elements of the 71-dimensional pre-quantization feature map. It operates on two square rings of sites at lattice offsets 9 and 11 from the hole center. The code finds the nearest valid inner ring automatically. In this run each case used 68 sites on the inner ring and 84 on the outer. The immediate corners are omitted. Each side is divided into eight mean bins using fractional overlap weights.

| Saved key | Input per sampled site |
|---|---|
| flat | Constant RGB from the inner ring's mean opponent color at 6 bits per channel |
| mean10 | Opponent mean quantized at 4, 3 and 3 bits |
| mean24 | Opponent mean at 8 bits per channel |
| color54 | Mean, vertical contrast and horizontal contrast, each at 6 bits per channel |
| primary | The color54 channels plus eight unsigned-magnitude bins indexed by signed gradient orientation, 4 bits each |

Color is quantized over the clipped standardized range from −4 to 4. The primary model approximately inverts the 62 frozen PCA coordinates, clips negative root histogram components, squares and sums over 16 cells, takes the square root and rounds each orientation summary to one of 16 values in [0,1]. The omitted PCA directions cannot be recovered. These are nominal bit counts for individual visible-site features. Outputs and fitted weights are not bit-packed. The model never reads ground-truth feature values from inside the hole.

The decoder subtracts the local inner-ring mean then predicts the residual above that baseline. It fits a linear ridge regression on 1,280 training cases from 320 distinct images. Each case is reflected and transposed to yield eight symmetry variants. Contrast signs and gradient orientations follow each transformation. The regression target is a 12 × 12 grid of 3 × 3 RGB tile means. Bicubic interpolation expands the prediction to the 36 × 36 target. This explicitly favors smooth spatial structure. Texture and ambiguous sharp edges often disappear under the squared-error objective.

## Reproduction

From the wheel relations folder with the shared protocol and image inputs installed, use the following commands.

```bash
export PYTHONPATH=.:round2/inverse
python round3/appearance/run.py
python round3/appearance/run.py --split confirm
python round3/appearance/check.py
```

Use --refit to regenerate weights from discovery photos before prediction. The primary interface is `predict(case, y, x)` in `round3/appearance/run.py`. It accepts a dictionary with `valid` and `z` fields and returns a uint8 RGB crop. It requires no target data or image ID. The tests replay all 80 validation predictions after filling invalid sites with NaNs, randomize the hidden source pixels on three cases and check all 441 legal ring placements.
