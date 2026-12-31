# Visibility after placement

This is a follow-up on the same 100 development pairs. In the frozen
joint layouts, 38 of 200 images have more than 25% intersection
relative to the smaller high-opacity footprint. The results below
will describe an engineering intervention on these examples.
They cannot independently validate a learned rule.

Starting from each joint program, leave the parts, background, colors,
angles and sizes unchanged. Along the requested axis only, increase
the separation by the fewest integer pixels needed to put the
intersection at or below 4% of the smaller footprint. Use the actual
projected high-opacity cells of the two groups, no image or reader.
Split the movement as equally as frame margins permit. Leave a
two-pixel margin for cell centers. If there is insufficient room,
use the feasible displacement giving the lowest intersection, with
ties going to the smallest displacement. Do not zoom. Use one rule
for all words.

Keep all 520 generations, 32 reference attempts, four pair sheets
and a comparison showing all 38 severe collisions in challenge order.
Require lower mean overlap and a lower rate of >25% overlap with
positive lower limits of paired 95% intervals across 100 pair units
(4,000 resamples, seed 734721). Preserve every reversal and keep all
high-opacity cell centers in frame. Report unresolved collisions,
movement and proximity (any two cells within three pixels in both
coordinates, including intersections). Check that all 320 singles
are identical. Proximity does not imply support or realistic contact.
No change to the four-way photo evaluation.
