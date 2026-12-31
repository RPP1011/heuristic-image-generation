# Which parts of the pose belong to a different spoken word?

In the previous [weight inspection](../paths/README.md) 38 of 207
fully annotated original draws put more coarse weight on another
single category than the requested one. Give each of several spoken
words in the scene a separate chance to explain the RGB. Test whether
the evidence can identify and remove a competing object *before*
matching the three observations. A person should be able to see the
different claims on the same scene, switch which geometry was learned,
move one bound region, bend an entire subject and recover the same
program from JSON. Include a two-region test written by hand without
using the encoder. No category-specific drawing rules.

## Inputs and controls

Use the same 2,924 original training proposals and 128 lesson examples
as [the earlier audit](../consensus/CANDIDATES.md), the same disjoint
development panels on shards 13, 16 and 14 and all 80 terms. No test
or lesson photo contributes to the shared RGB or speech weights.
Lesson terms use their own eight observations with the current photo
removed when estimating visual contrast. Keep prior programs available.
No new shared optimization. This is development on previously examined
data. Use only RGB, timed speech, gestures and the existing learned
weights for inference.

On a 32 square grid, let the target and up to six other timed terms
compete. Use the [broader speech vocabulary](../contrastive/README.md)
to include words outside the prompt grammar. Diffuse pointing evidence
along an RGB graph with a cost for crossing edges. Modulate each claim
by the word's previously estimated visual response, with the current
photo left out. Remove a site only when another claim is stronger
by a margin. Preserve the highest-confidence target area. Keep
the unmodified proposal as a control. Compare the following ways
of ordering sites within it.

* Distance inside the original boundary.
* Target pointing alone.
* Target versus competing gestures at their real locations, no word response.
* Move competing gestures half an image on both axes.
* Exchange the target's and competitors' visual filters cyclically,
  holding gesture sites and filters as a set fixed.
* True gesture locations and word identity.

Record signed fields, all claims and proposed changes before joining
any assessment bits. Without a competitor the competition methods
leave the original region intact.

## Diagnosis

At fixed retained area keep the highest scoring three quarters of
each original estimate, rounded up, breaking ties in row-major order.
Primary question: does the last method retain a larger target fraction
than *every* control on all three panels? Restrict this comparison to
the original 64 words with a usable exact target mask, at least one
competitor and both a target site and a different labeled category
inside the original estimate. Also compare pairwise ranking of a
target site against another labeled category there, excluding overlap
from competitors and awarding ties half. Test each against all controls.
For the actual modified masks separately report intersection over union,
target precision, recall and other-object share for all matched queries,
including unchanged cases, and break down by target size. Require a
gain in overlap and precision and a decrease in other share, with the
lower bound for recall change above −2 percentage points. Report counts
of unsupported, unmatched and unchanged cases. Use means within photos,
then photos equally, with paired 95% intervals from 4,000 resamples at
seed 734721. Require directed changes to exclude zero. Keep all misses.
Labels enter only in evaluation.

## Generation

Use the no-neighbor-vote [previous registration](../paths/STUDIO.md)
as baseline. Replace its support with the new masked estimates on the
same inputs in the same order and orientations. Separately let scores
for competing claims and speech prominence affect the order and
selection in the same earlier grouping procedure, using these same
new supports. Freeze the choices before evaluating. Use the same
constrained mesh, fusion, vocabulary size, placement, background and
one renderer across the comparison. Compare both to baseline. Require
higher coarse target share, lower competing share and no loss in
three-source agreement on the common original poses. Use paired word
means and the same bootstrap. Report unknowns, masks, source changes,
pose counts, area and detail. Include all lesson terms and verify
original parameters are unchanged upon addition.

Keep all [520 scenes](../discovery/PROTOCOL.md), 100 pair reversals,
linked edits, comparison to all three registered observations and the
32 [reference attempts](../quality/PROTOCOL.md). View the unselected
complete scenes. Neither localization scores nor local edits establish
recognition or a persistent part. Defer human annotation while quality
is below the required minimum.
