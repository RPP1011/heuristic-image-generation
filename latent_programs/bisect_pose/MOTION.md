# Does one observed movement disambiguate a different edit?

Use all 80 first poses in the same written scenes. As in the inverse
probe, give the image encoder the exact parent transforms and opacity
grid. Keep its re-encoded material, motif choices and gains fixed.
For the upper occurrence choose the highest-opacity cell closest to
the origin within the largest region, breaking ties by index. This
is a supplied click. The grouping itself stays hidden. Observe the
unedited RGB and one additional RGB image after a known displacement
of (+12, −8) in local coordinates. Infer which cells moved by comparing
the error of the static and displaced samples of each cell. Use no
label or latent from the second frame. Compare to using the static
re-encoding, moving everything, and giving the same algorithm the
wrong direction for the observed displacement. No shared fitting.

Test a different translation (−8, +12), with no access to its image
until scoring. Predict the edit *difference*, subtracting each method's
unedited image to avoid charging it for unrelated RGB differences.
Average absolute RGB difference error in the union of the true upper
occurrence's two core footprints. Also measure selected membership
IoU. Compare to copying the true binding with the same re-encoded
colors, a diagnostic control. Save every prediction and result.
Average words equally with paired bootstrap intervals. Report original
and lesson terms separately. Require lower edit error and higher
membership than all three non-oracle controls on the full panel. These
are simulated interventions, not evidence that a part is physically
meaningful. No manual template selection or parameter tuning.
