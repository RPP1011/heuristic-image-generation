# Test the association without a word-conditioned region

The original two proposals already depend on the spoken word. Before
reading scores, add a second check on the same photo and term pairs.
Keep the training bank and rules, change only the location at which we
sample the query. Build a disk of radius one fifth of the shorter
image dimension centered at the weighted point from the earlier gesture
timing. Use no word identity, class-specific radius or fitted mask to
construct it. Include every pair in the two panels even when the gestures
coincide or overlap. Use the same aggregation, exchange and pass criterion
as the [main protocol](PROTOCOL.md).

As a position control, keep each gesture at the same normalized location
and replace the photo with the next eligible photo in numeric ID order
within the same split, wrapping once. Require a positive paired lower
limit over this control as well to credit correct RGB association.
The two words are supplied and gestures provide position. No object
naming, blind review or part-identity claim is possible here.
