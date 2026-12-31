# Completing the gap between two subjects

In the [browser planner](../../docs/prompts.mjs), try `a blue vase ___ a wooden table`
or `two cats and a sofa`. The [pair matcher](../../docs/composition.mjs) fills
only a missing relation. It keeps the noun phrases in their original order,
including case, counts and colors.

These examples show the highest-count proposal before seeded selection. Each
count measures distinct training images with the indicated caption construction.
The counts describe nouns and relations. They say nothing about the requested
numbers, colors or materials.

| Input | Proposed phrase | Observed construction | Images |
| --- | --- | --- | ---: |
| a blue vase ___ a wooden table | a blue vase on a wooden table | vase on table | 215 |
| two cats and a sofa | two cats on a sofa | cat on sofa | 21 |
| a brick building and a yellow bus | a brick building behind a yellow bus | bus in front of building | 75 |
| three red apples and a glass bowl | three red apples in a glass bowl | apple in bowl | 21 |
| a purple eagle and a snowy tree | a purple eagle in a snowy tree | bird in tree | 43 |
| two striped zebras and a field | two striped zebras in a field | zebra in field | 357 |
| a sailboat and a lake | a sailboat on a lake | sailboat on lake | 5 |

A fixed English grammar recognizes short noun phrases. The matcher looks up
both directions, keeps compound nouns intact and tries WordNet aliases only
when the exact pair has no supported construction. Reversing a relation is
a programmed inference, as in the building example. A reversed observation
of “in” becomes “containing”, which can sound awkward for locations. An
alias can also be too broad. The eagle example borrows evidence from birds
in general. Neither transformation adds observations.

The original single-subject planner left 25 conjunctions unchanged and
appended unrelated text to both explicit gaps in a [27-example walkthrough](../../tests/composition.test.mjs)
at seed 2. The new planner proposed a relation in 22 cases. Five pairs
remained unresolved, including a girl and a tennis racket, and a steam engine
and a bridge. A lack of evidence in the exported memory does not make such
a scene impossible. These hand-picked probes describe behavior separately
from the [reserved single-subject benchmark](PROTOCOL.md).

The seed can select among up to five proposals. For `a train and a bridge`,
“over” ranks first with 33 images while seed 2 chooses “on” with 26. An
explicit relation, negation, quoted text, action or ambiguous extra clause
blocks interpolation. Run `node --test tests/composition.test.mjs` from the
repository root to check the examples against the shipped memory.
