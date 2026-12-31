# Move a region in the decoder

Check every generated image, in the frozen order, without looking at
output pixels to choose a handle. Use the first requested subject and
the largest inferred group of linked foreground cells, with ties broken
by first occurrence. Move it eight local pixels right and six up. Compare
replayed pixels with the original archive. Report region count, size and
changed pixels, including empty changes and all off-target changes.

The expected footprint is the union of the old and new quadrilaterals'
axis-aligned bounds, rounded out to 4 × 4 codec cells. Report any changed
pixel outside it, and verify all other coordinates still match. Retain
every edited image, the deterministic commands and the per-image numbers.
For inspection show the first six IDs, in their original order, alongside
the previous defocused image, the new image, the affected region and the
edit. This tests program locality. It cannot demonstrate that changes
carry a persistent part across views or preserve a visible sibling in
a held-out clip.
