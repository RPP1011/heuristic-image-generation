# Follow up the failure in shade

Keep the original experiment unchanged, including its extrapolation error.
After seeing that the highlight extended through the shadow, try one child
that modifies the illumination of the top surface. Keep every existing
parameter frozen. Give the child one start and one end along the same
parent axis, a transition width and an achromatic brightness reduction.
Taper it continuously to zero across the neighboring section knots. These
are parameters of the joint spatial program before quantization. There is
no patch or separate image.

Use the ends of the interval x in [192,256) to estimate the four numbers,
withholding [216,232) for measurement. Use only the pixel rows in the
same scoring band as before. Choose the parameters by least squares on
the predicted color signal there. Read the error after decoding, also report
the original 24-column gap and compare all decoded pixels left of x=192
for exact equality. Preserve formulae and coefficients for both stages.

Success on the new gap requires reduced RGB mean absolute error with no
more than 0.5 pixel increase in mean front edge error. This is another
within-image check. We inspected the photo and observed aggregate
errors on the extension beforehand. The gap is excluded from the
fit, not an independent confirmation.
