# Can a description bind several subjects in one scene?

Supplement the existing challenge without changing its prompt, scoring
or seed lists. Start with the [competing word generator](../claims/README.md).
Use the same learned directional axes, pose indices, foreground,
background predictor, material swatches and single geometry renderer.
No training or external evaluator. Program explicit size semantics,
parsing of sentences and references, and a constraint solver for an
arbitrary number of entities. Never add a category-specific shape.
Unsupported words and references must fail explicitly. A noun
introduced with an indefinite article creates an occurrence. A definite
reference must match one previously introduced occurrence. Additional
sentences can constrain existing occurrences. A size word controls
the longest side of the projected high-opacity outline. Each seed
keeps its appearance draws across added color and size specifications.

Keep these four examples and their failures at seed 1049.

1. A small yellow bird above a large blue boat. A red car left of the boat.
2. A red airplane above a blue airplane. A small white clock right of the red airplane.
3. A small green apple left of a large brown bear. A yellow banana below the apple. A red umbrella above the bear.
4. A large green tree right of a blue bicycle. A small red hat above the bicycle.

Exercise all 80 words with all four original seeds. Use the sorted
vocabulary and the next words at cyclic offsets 17 and 39. Use a
horizontal relation rotating by word index, then a vertical one
rotating every two words. Introduce the third object relative to
the second. Compare a plain three-entity description with a detailed
one assigning the first object small, the second large, the third
medium, and red, blue and yellow respectively. Separately change
just red to green. Keep the three draws paired. Record each trial,
every visible failure and all full images. Test parsed names, relations,
presence of pigment, unchanged local shapes, which pixels changed,
clipping, intersection and the requested size ordering. Count outcomes
by starting word, bootstrap these 80 units over all four seeds using
4,000 draws with seed 734721. These are controls on latent fields,
not tests of recognition. Do not count any as blinded judgments.
