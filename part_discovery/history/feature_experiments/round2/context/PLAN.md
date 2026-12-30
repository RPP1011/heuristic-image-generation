# Explicit agreement between visual features

Use the frozen 24-dimensional L0 and 32-dimensional L1 embeddings after the prior 320-image centering operation. Compare the following models at precisely the same 4,100 positions on the same four full-frame views. All use 58 calibration car masks to fit a linear ridge readout. No test mask is used for fitting or choosing a variant. No wheel shape or vehicle box is supplied.

1. **additive** concatenates both embeddings at the center and at 24 directed offsets (eight neighbors per radius of 2, 4 and 8 steps). All feature IDs contribute independently once their position relative to the candidate has been fixed.
2. **primary** adds 216 agreement terms to additive. For each ring and embedding level include all 36 unordered pair dot products on the center and its eight neighbors. The weights for each pair can vary by relative geometry. This is the primary comparison against additive.
3. **tied** uses the same terms and the same ridge penalty as primary but ties coefficients over the eight center-to-neighbor pairs and over the 28 neighbor-to-neighbor pairs per ring and level. This checks whether the identity of a pair's locations matters. The raw additive columns still preserve direction.

Missing offsets contribute zero. Keep every positive calibration site and a seeded 1/8 random sample of negatives, weighting the latter by eight to estimate the full least-squares objective. Center the design columns and labels and use the same ridge penalty, 0.25 times the mean diagonal of the additive Gram matrix. Select the highest score per photo. Compare paired hits on the original car, extra car, bicycle, and new blind images. Do not pick a model from the results.
