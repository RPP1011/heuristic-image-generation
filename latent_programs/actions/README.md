# Can a verb move an object?

The answer depends on the edit. The model can recolor and move a ball without changing the person. It cannot bend that person's joints to turn a throw into a kick. When asked to generate a new action from scratch, it selects a different photographed pose. This version lacks articulated parts. The [follow-up pose editor](../articulation/README.md) adds joint controls to the same appearance bank. Hidden surfaces remain unresolved.

This is a development experiment with V-COCO training roles, COCO keypoints and the original 80-category region model. It has no official benchmark score. No benchmark prompts, judges or score lists are inputs to this fit.

## Direct control

[Reproduce the ball comparison](direct.py) or inspect the [programs and changes](example.json). The first intervention changes 1,452 RGB cells of the ball's 4 × 4 block grid to shades of cyan. All detail IDs and gains stay fixed. The second starts again from the original and changes only the ball layer's center to (0.24, 0.895) in canvas units. Of the 1,024 × 1,024 output pixels, 21,819 change and zero changes fall outside the old and new ball and shadow rectangles. The last image replaces the actor, illustrating the cost of obtaining a different pose.

Both interventions operate on known programs. Neither uses an image encoder or a pixel target. They preserve any holes, jagged edges and missing detail in the stored region. The actor has at most 192 native pixels along the long side, enlarged to about 860 pixels on the canvas. This explains part of the visible blur. The diagrams are hand-selected examples and do not measure image quality.

## What the model learns

The [grammar](language.py) resolves one actor, one verb and one object. For an unsupported clause it falls back to the original region sampler. The [fit](fit.py) learns 25 verb–role rules covering 22 verbs with object or instrument links. Human annotators supply the roles and body landmarks. The rule search chooses which landmark or landmark pair to use, its gain and a two-dimensional offset. A rule can use the actor box alone.

Given actor center **c** and longest side **L**, the target is (object center − **c**) / **L**. Express the anchor **a** in this same coordinate frame. The prediction is **gain × a + offset**. The [search](rules.py) considers face, shoulders, elbows, wrists, hips, knees and ankles, with options for the midpoint, higher, lower or farther joint. A gain comes from 0.5, 1 or 1.5. The offset is the coordinate-wise median of training residuals. A joint candidate needs at least 12 usable links and must beat the constant median's mean Euclidean error by 0.005 + 0.25 / n. Missing landmarks revert to the constant prediction. Size uses the median object to actor long-side ratio.

| Fitted role | Selected anchor | Gain | Training links | Held-out links | Constant error → pose error |
|---|---|---:|---:|---:|---:|
| Hold, object | Wrists | 1 | 1,279 | 137 | 0.340 → 0.271 |
| Catch, object | Farther wrist | 1 | 111 | 14 | 0.374 → 0.215 |
| Kick, object | Higher knee | 1.5 | 54 | 8 | 0.411 → 0.216 |
| Jump, equipment | Ankles | 1 | 199 | 25 | 0.270 → 0.153 |
| Snowboard, equipment | Ankles | 1 | 142 | 24 | 0.232 → 0.088 |
| Ride, equipment | Hips | 0.5 | 201 | 21 | 0.507 → 0.518 |
| Drink, equipment | Higher wrist | 0.5 | 56 | 2 | 0.207 → 0.306 |

Small rows are examples, with considerable sampling uncertainty. The ankle rule is shared by five sports or movement verbs. A wrist rule was also selected for “look,” which need not involve the hands. The association does not imply a causal understanding of looking.

The [context extension](context.py) fits noun, verb–role and joint verb–role–noun models. The joint rule gets a weight of n / (n + 24), where n counts distinct source photos. Available parent rules split the rest equally. A global fit handles two missing parents. The constant 24 is a heuristic. Centers mix linearly and scales geometrically. The compiled program records each contribution, including the selected anchor, actual coordinates, gain and offset. A large object goes behind the actor if its estimated relative size is at least 0.65. This simple ordering can produce impossible occlusions.

## How much transferred?

[First diagnostics](../run/action_diagnostics.json) · [Context diagnostics](../run/context_diagnostics.json) · [Rules and pose index](../run/action_rules.json) · [Context parameters](../run/action_context.json)

The project's fixed image-ID split yields 5,759 training links from 2,095 photos and 649 development links from 241 disjoint photos. All come from the official **training** split. The placement task supplies the actual actor box, annotated keypoints and role of the held-out person. It measures mean object-center distance in units of the person's longer box dimension. Lower is better. It does not measure the realism of rendered images or whether the parser identified the verb.

| Development experiment | Verb and pose | Noun and pose | Combined rules |
|---|---:|---:|---:|
| Held-out photographs | 0.3501 | 0.3232 | 0.3076 |
| Also withhold entire verb–noun pairs | 0.4331 | 0.3527 | 0.3556 |
| Withheld pairs with both parent rules available, 460 links | 0.4375 | 0.3918 | 0.3904 |

Initially the actor center alone averaged 0.4860 and the verb–role median averaged 0.4154. Adding pose brought that to 0.3501. The first noun-plus-pose diagnostic used a global constant for one unsupported noun. The context follow-up uses the learned global pose rule for that case, changing 0.32335 to 0.32321.

The follow-up reused the same development split after seeing the first diagnostic. The combined model reduced error versus noun and pose by 0.01564 on that split, about 4.8%. A paired 4,000-resample photo bootstrap yielded a 95% interval of −0.0276 to −0.0047 for the difference. This is exploratory. The interval does not account for model selection.

The harder check partitions exact verb–noun pairs into four deterministic folds, keeping all roles of a pair together. For each fold we remove that fold's links from the training photographs and assess only its links on the development photographs. This tests placement transfer, with no appearance sampling. The combined difference versus noun and pose became **+0.00293**, interval −0.01085 to +0.01651. There is no reliable gain on unseen combinations. In the smaller subset where both parent rules exist, the difference was −0.00141, also inconclusive.

A separate [pose matching check](pose.py) compares the closest actor for the annotated role with an equal number of randomly selected candidate actors without the same linked verb. On the 640 links with finite matches on both sides, mean normalized landmark error was 0.2035 versus 0.2158. This small advantage is conditional on knowing the query landmarks. The generator does not see them. Missing annotations can hide real actions in the control group.

## Run locally

Use Python 3.11.18, NumPy 1.26.4, SciPy 1.15.3, Pillow 11.3.0 and Requests 2.32.5 from `latent_programs/`. The figures require DejaVu Sans. [Sources and credits](DATA.md) include pinned release hashes. For drawing, first rebuild the [original COCO appearance bank](../regions/README.md) in its own environment. The action scripts will fetch the annotated actors from COCO. The repository contains indices and parameters. Photo-derived pixel caches stay private.

```sh
export OPENBLAS_NUM_THREADS=1
python -m actions.fit --materialize
python -m actions.direct
python -m actions.inspect_programs
python -m unittest discover -s actions
```

Open `cache/actions/inspector.html` for the eight object groups, three seeds and three alternate verbs per group. The controls show paired precomputed outputs and program JSON, not live training. The figures are `cache/actions/direct.png` and `cache/actions/compare.png`. To rerun the entire fit and diagnostics, use these commands in a fresh checkout. They overwrite the corresponding index and reports.

```sh
python -m actions.fit
python -m actions.evaluate
python -m actions.context
```

```python
from actions.model import ActionModel
m = ActionModel()
before = m.compile("a person throwing a ball", seed=1)
fixed = m.retarget(before, "kick")
m.render(fixed).save("cache/fixed.png")
```

The selected 143 actor templates use 141 distinct training photos. The actor and the other object must come from different photos. The verb determines the candidate pool and the seed selects a template. Neither body articulation nor camera pose is inferred. A locked-actor verb edit recomputes layout and framing, which may change both positions. The separate direct position test fixes the camera.

The Runpod CPU worker had four memory-optimized vCPUs, 32 GB RAM and no GPU. It started at 00:50:48 UTC on 2026-12-31 and was confirmed stopped by 00:55:21. About 273 seconds at $0.22/hour gives **$0.0167 estimated compute**. Runpod had no itemized billing row at the time of writing. Other account activity prevents attributing the account-wide balance change to this experiment. No full judge run was started.
