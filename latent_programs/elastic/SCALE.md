# Fit both directions before drawing

The [first framing attempt](../run/elastic/frame.json) removes clipping
but increases severe overlap from four to eight. With parent translation
alone, 56 of 200 pairs have too much total span for a full gap. Keep
this failed intervention alongside the primary outputs.

For a second supplemental check, choose the largest common integer
percentage from 100 down to 1 that fits all corners in the frame with
a one-pixel gap between the two axis-aligned spans. Round each parent
dimension to the nearest positive integer. Check *both* orders on
the requested axis before accepting the percentage. Use the earlier
translation projection on these resized parents. No access to the
render or test targets. No changes to cells, links, aspect parameters
beyond rounding, angles, or backgrounds.

Check all 100 prompt reversals. Require zero clipped corners and
occupied centers, zero severe overlaps, the intended order in every
program and identical attributes except parent translations across
each reversal. Report scale loss, movement and areas. Render all 200
new images and report failures. An improved framing rule cannot pass
the visual quality bar or substitute for human identification.
