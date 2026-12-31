# Does a second quantization erase useful detail?

In the [shared renderer](../discovery/geometry.py), a motif has already
been quantized before projection into the canvas. Every four-by-four
screen block is then independently requantized. Test the effect of
retaining direct 8-bit output instead. All motif types, colors,
amplitudes, learned fields, placements and the 256-pixel canvas stay
identical. Preserve both readouts and make switching an editable
setting. The older learned filter stays off in the paired images.

For a reconstruction diagnostic use the next 120 unique validation
photos from the second COCO validation shard after excluding all
training, lesson, [reference](../run/quality/validation.npz),
[ceiling](../run/quality/ceiling.npz) and
[filter](../run/quality/filter/reconstruction.npz) photos. Reuse
the previous center-square protocol at 192 motif input pixels and
a 256-pixel target. Report PSNR, area, fine and coarse luminance
contrast and the grid ratio on all photos, with paired intervals
as in the [quality protocol](../quality/PROTOCOL.md). Require a
positive lower 95% paired limit for PSNR to claim improved fidelity.
This test supplies a whole image to the encoder. It cannot measure
text-to-image quality.

Use direct output on all 520 landmark-refined programs and keep
the results even if the reconstruction test fails. Verify the sole
difference in each program and publish the same prompt diagnostics
including all reference failures. Inspect every sheet. Headline
structural and edit tests stay on the prior readout.
