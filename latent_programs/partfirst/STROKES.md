# Matching pen strokes before averaging

The [stroke arm](strokes.py) takes 48 independent Quick, Draw! sketches per
noun. Each input already contains pen boundaries. A part here is a recurring
pen trajectory. One stroke can span several physical parts, and two people
can draw the same physical part using different numbers of strokes.

1. Center each sketch, scale its longer dimension to 226 units and resample
   each stroke at 64 evenly spaced positions along its length.
   Compare pairs of sketches on 72 × 72 distance grids, allowing one
   horizontal reflection for the whole sketch. Shortlist 12 candidate
   anchors by agreement with the ten closest drawings, favoring enough
   ink to retain detail.
2. Match strokes one-to-one in each pair using position, relative length,
   radius and centered path correlation. Try both pen directions and all
   cyclic starting positions for nearly closed paths. Discard matches
   scoring below 0.28. Pick the anchor by combining whole-drawing agreement
   (35%) with weighted stroke support (65%). Its stroke inventory limits
   what can appear.
3. Retain a trajectory only with matches in at least two other drawings.
   Align up to five matches by monotone dynamic programming, then average
   their coordinates. The anchor contributes 34% and the other observations
   share 66% according to path and whole-sketch agreement.
4. Infer likely contacts from endpoint proximity in the anchor. Move the
   estimated endpoints toward the corresponding averaged paths with an
   adjustment that decays along the stroke. Close small gaps in loops.

In [strokes.json](../run/partfirst/strokes.json), each part lists its
source drawings, stroke indices, horizontal reflections, traversal
reversals, cyclic shifts and averaging weights in matching order, anchor
first. All indices start at zero. A contact records
`[part, endpoint, other_part, other_sample]`. Endpoint 0 means the start
and −1 the end. These are fit-time hints. The [renderer](draw.mjs) needs
only the resulting points. Moving a part later does not re-solve contacts.

Run from `latent_programs/` after [fetching](fetch.py) the data.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m partfirst.strokes --dev
OPENBLAS_NUM_THREADS=1 python3 -B -m partfirst.strokes
```

I inspected only the 12 development nouns while choosing the global
matching rules. The full run uses those fixed rules for all 64 subjects.
No recognition flags, test drawings or category-specific edits enter the
fit. A shared stroke sequence can still be visually ambiguous. The
development airplane, for instance, resembles a cross.
