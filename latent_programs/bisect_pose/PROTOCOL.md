# Where does a known scene break?

This is a decoder capacity test and a diagnostic for the planner and
image encoder. It is not an unselected generation test. Keep both the
primary example and all failures. Choose the first original word in
alphabetical order, airplane, and the first existing seed, 1049. Use
the supported prompt “a red airplane above a blue airplane”. Repeat
with all four standard seeds. Apply the same diagnostic to all original
and lesson words at seed 1049. Do not optimize any state against a
reference, reader, recognition model or human feedback.

Create a direct reference without calling the text planner or viewing
any rendered candidate. Instantiate two occurrences of the first
learned pose, using the same two sets of motif IDs, local gains,
opacities and linked regions. Write the parent transforms, plain
pale sky gradient and independent red and blue material values by hand.
Use no hand-drawn object geometry. Use the same default decoder, side,
quantization and final codec for ordinary, direct and hybrid scenes.
No resizing of a finished image to produce a result.

## Text to program

Cross four binary switches. In order these replace context, parent
transforms, local subject template and color assignment. Score all
16 combinations on the primary case. Measure full image and subject
area errors to the planted render, with that render's fixed visibility
footprint. Separately measure whether two visible supports are
ordered by centroid and the mean red minus blue channel on the upper
and blue minus red on the lower exceed 32 in byte units. Require at
least 256 core pixels per subject and vertical separation of at least
32 pixels. Report both margins, actual support areas and separation.
This measures placement and strong requested color only. It cannot
prove plane identity or imply that alternative poses or backgrounds
are wrong. Include both transplant directions. For the other cases
retain the endpoints and both directions of the color-only switch.

Within the color branch, exchange just the swatch or just the assignment
of cells to the color, with the existing Lab operation and fixed
uncolored ordinary geometry. Compare to assigning colors directly.
Check that region changes with RGB fixed cannot affect the unedited
render, and that translating one region exercises the actual binding.

## Image to program

There is no general single-photo inverse for the complete hierarchy.
Use the real pose quantizer and the three-observation region inference
in a controlled reconstruction. Supply the true support and transforms,
sample the generated RGB back into the native 192-square pose coordinates
and duplicate the single measurement for the three input slots. Disclose
this favorable side information and lack of independent views. Compare
to taking uncomposited, pre-codec material at native scale. Hold parent
transforms fixed. Swap just color levels, motif IDs, gains and region
membership individually and in groups. Measure changed elements,
decoded RGB error, region co-membership and the result after the same
local edit in each program. Also construct two explicitly different
bindings with the same rendering, then demonstrate different edit
consequences. Never interpret arbitrary region ID permutations as
different geometry.
