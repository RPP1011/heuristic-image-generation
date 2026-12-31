# Should missing cells prefer small movements?

In the [original experiment](PROTOCOL.md), path propagation at 16 × 16
sites only moved the hidden SPair sites by 4.29 pixels on average in
the inferred orientation, versus 18.29 pixels on the visible rows.
Even a completely blank site must pay for displacement. Its matches
are restricted to the image. A wrong competing position can win
because it pays a smaller penalty.

Test an alternative using the sealed path fields. Keep every site with
visible texture fixed. Identify low texture from RGB with the same
0.055 authority cutoff as the [earlier fill](../constellations/HIDDEN.md).
Predict displacement directly from textured neighbors in a Gaussian
window. Do not require these new predictions to stay in the picture.
Report outside positions. Compare the unweighted estimate, a version
with displacement evidence exchanged across visible sites, and a robust
estimate using a decreasing outlier scale. Include the original ten
controls. Also report exactly the robust solution after introducing
a zero-displacement observation of weight one in each fit. This tests
shrinkage at fixed information.

Use all the same test units, masking, scoring, controls, bootstrap
and failure criteria as before. Do not replace the sealed renders.
The visible retention comparison remains against unfilled predictions.
These results are exploratory because we have seen earlier outcomes.
