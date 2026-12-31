# Additional test for eight-example words

The eight-example terms do not have a comparable exact mask test.
Add a separate diagnostic before scoring. Use the same already specified
field without any test pointer input. Evaluate against timed pointing
in new photos only after predictions are frozen. Do not adjust any
weights or compare generated images to the gestures.

For every pair of distinct eligible terms in each photo, score each
word's average response on the two gestures. Use the existing timing
weights and cell containing each cursor sample on the 32 × 32 grid.
Assign the two terms to the two gestures by the higher sum. Ties get
half credit. Include overlapping and neighboring gestures. Compare the
common field, the cyclic exchange and the correct word. A common field
must give 50%. Separate all-original pairs, any pair including a lesson,
and pairs with two lesson words. Give each photo equal weight within
each panel. Report counts, paired intervals and failures with the same
bootstrap as the [main protocol](PROTOCOL.md). Report which lesson words
have usable pairs. These tests measure pointing agreement only.
