# Isolate the effect of background detail

The original fit left visible fragments of training context behind subjects,
especially on pairs. This follow-up is a development experiment. Keep all
520 prompts, seeds and geometry from [the first pass](PROTOCOL.md). No
refitting. Before looking at any new outputs, freeze a generic change to
the 1,024 editable background cells alone. Re-estimate their parameters from
a defocused field in linear light, with a broad vertical color prior and a
larger aperture toward the top. This is a photographic heuristic. We have
no depth sensor, estimated depth or lens labels. The target is less clutter
around subjects. Over-smoothing and loss of spatial context are risks.

Run exactly once per prompt, toggling only that operation. Store unfiltered
images for both conditions and check exact identity of every subject
program. Report the same four full-image statistics, then measure the RMS
of luminance minus a Gaussian blur of sigma 2 pixels, separately inside
and outside the target silhouettes. Union filled opacity cells at or above
16/31, transformed by the subject pose. Exclude a 7-pixel band on both
sides of the boundary. Keep empty interiors in the full-image analysis and
report their number. Report paired differences with the same term and pair
bootstrap. The operation should reduce background contrast without
decreasing subject contrast. This is a check on the intervention. It cannot
tell us if an object belongs to its setting or if the prompt was fulfilled.
Use the same full contact sheets, compare at native size and record failures.
The optional learned boundary correction stays off for the comparison.
