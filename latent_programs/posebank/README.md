# One curve bank, multiple poses

**Thirty of 52 evaluation subjects had two opposite poses that blind models named correctly and that passed both geometric novelty checks.** The changes include a dog's ear positions, a butterfly's wing angles and a helicopter's rotor. The horse was mistaken for a fox and a saw. Both errors matter. A change can be large and still make little sense.

![Neutral and two opposite mixtures between their nearest training sketches, including a failed horse](../run/posebank/comparison.png)

[All four mixtures of the selected examples](../run/posebank/poses.png) show how the two controls interact. See every subject and all four settings in [gallery 1](../run/posebank/gallery1.png), [gallery 2](../run/posebank/gallery2.png), [gallery 3](../run/posebank/gallery3.png) and [gallery 4](../run/posebank/gallery4.png). Each row starts with neutral. The [single-stroke follow-up](../run/posebank/sections.png) replaces seven rows in the interactive lab.

## Try a pose

From `latent_programs/`, with standard Python 3.10+ and no training files, run

```sh
python3 -m posebank.lab /tmp/pose-lab.html
python3 -m posebank.install /tmp/curves.pb01
```

Open the HTML locally. Choose a subject. Drag A and B, or use the five preset drawings. Expand **Inspect the shared geometry** to highlight one path and read its motion vectors, curve references and contacts. **Save pose** exports three bytes. **Load pose** restores them with this bank. PNG and scene JSON expand the geometry. The lab embeds one complete bank plus the JavaScript decoder, scene builder, renderer and interface. The second command only exports the raw bank for independent use.

### Manual generation

Run this from `latent_programs/` after installing the bank above. The code requests a crab at a setting outside the four evaluation presets and writes a standard editable scene. No source drawings, image lookup, encoder or gradients enter this operation.

```js
import {readFileSync, writeFileSync} from "node:fs";
import {unpack, recipe, decode, frame} from "./posebank/model.mjs";
import {drawing} from "./partfirst/draw.mjs";

const bank = unpack(readFileSync("/tmp/curves.pb01"));
const z = recipe(bank, "crab", 95, -51);  // raw bytes [38, 95, 205]
const posed = decode(bank, z);
const scene = drawing(frame(posed));
writeFileSync("/tmp/crab.json", JSON.stringify(scene));
```

Run the snippet as an ES module or paste into `node --input-type=module` with standard input. The recipe is a zero-based subject index and two signed integers in [−127,127]. The byte sequence has no version field. Use the same bank for reading and writing.

## What gets learned and stored?

The earlier [stroke learner](../partfirst/STROKES.md) supplies one inventory per noun. A training sketch supplies the layout, contacts and some weight in each pooled curve. The other contributors are registered strokes from additional examples. The training noun and the pen boundaries are supplied. The model infers approximate correspondence.

1. **[Learn the motion](LEARNING.md).** Match the inventory separately to each of 48 training sketches. Remove one overall similarity. For each matched stroke estimate relative translation, rotation and log scale. Learn two joint directions per subject from the partially observed variation. Each stroke stores two four-byte vectors. A and B mean different things for different subjects.
2. **[Share shape](pack.py).** Sample subpaths at seven scales, normalize their endpoints to the unit chord and represent the interior by seven pairs of tangent and normal offsets. Learn a length-weighted vector quantizer including a straight line. Use the same quantized curves at arbitrary positions, angles and sizes. Recursively split if the maximum point error exceeds 2.25 drawing units. Prune codes used by fewer than two nouns and rebind. Mean error on the original 64 samples was 0.78 in a 256-unit scene.
3. **[Pose](model.mjs).** Expand a path through its references, combine the two vectors with weights A/127 and B/127, and transform it around its centroid. Eight passes on the contact graph bring paired displacements together. Corrections decay with arc length and wrap around closed paths. Mean change in endpoint gap vectors dropped from 21.52 to 0.052 units. This checks constraint enforcement only. Some connections bend unnaturally.
4. **[Draw](render.mjs).** Center and scale for display, simplify strokes within 0.45 units and render through the [same scene renderer](../../docs/renderer.mjs). The geometric tests use the unsimplified points. There is no stored trajectory per output.

| Persistent bytes | Primary bank | Interactive bank |
| --- | ---: | ---: |
| Header, names and counts | 562 | 562 |
| 29 normalized curve primitives, once each | 406 | 406 |
| References, one byte per use | 1,786 | 1,759 |
| Path starts, knot positions and indices | 6,366 | 6,369 |
| Two directions per path | 2,688 | 2,912 |
| Contact graph | 1,744 | 1,880 |
| **Total** | **13,552** | **13,888** |
| Same format with each curve inlined at every use | 36,364 | 36,349 |

The interactive model costs 13,888 bytes once. For 1,000 independent saved poses the packed payload becomes **16,888 bytes**, excluding software, filesystem overhead and optional exports. Changing a slider adds zero persistent state. The 29 primitives are short curves. A new noun still needs a layout, stroke bindings and motion parameters. This experiment does not establish reusable semantic parts like a single leg shared across species.

The primary [bank](../run/posebank/bank.bin) stores 336 paths. The [replacement records](../run/posebank/sections.pbs) update seven subjects while leaving the curve table and other 57 programs byte-identical. The installed bank has 364 paths. Every primary curve occurs in multiple subjects. In the installed bank 28 of 29 still do. [Storage breakdown](../run/posebank/storage.json) · [Interactive model](../run/posebank/extended-storage.json) · [Fidelity](../run/posebank/fidelity.json)

## Evidence and limits

The [primary protocol](PROTOCOL.md) fixes the same four signed mixtures for all 64 words before evaluation. Report the 52 evaluation nouns separately from 12 development nouns. These nouns have been studied before. Each has 48 training sketches and 48 other drawings for the fixed reader. Artist identities may overlap. All unchanged cases count in the denominator.

| Check on 52 nouns | Result |
| --- | ---: |
| Exact blind naming, neutral | 43 / 52 |
| Exact blind naming, Mix 1 and Mix 3 separately | 40 / 52 and 45 / 52 |
| Both correct | 40 / 52 |
| Both correct with relative movement and distinct ink | 35 / 52 |
| Both also clear the observed training pose check | **30 / 52** |
| Both also identified by the fixed 64-way reader | 17 / 52 |
| At least two of four strict successes using the fixed reader | **37 / 52** |

- **[Novelty](NOVELTY.md).** Factor out global translation, rotation, reflection and scale. Require at least 5% of drawing radius in relative motion, with local similarities explaining at least half the remaining change. Compare ink with every same-noun training drawing. All neutral images passed ink difference alone, which shows why that test is insufficient. Of 208 mixtures, 183 passed both movement and ink. A stricter check also requires 5% separation from the closest estimated training configuration on comparable strokes. It retained 173. The matcher sees only partial poses, with a median 32 comparable drawings per active subject out of 48. A missed match could hide a familiar pose. In a subsequent pairwise check, all 339 within-noun pairs of primary geometric successes across 64 words differed in both directions.
- **[Blind naming](../run/posebank/joint.json).** Each shuffle went to a separate model context with no previous messages, word list or feedback. One English guess per image, exact after case, hyphen and edge-space normalization. “Duck” misses “bird.” These are single model judgments. [Original guesses](../run/posebank/guesses.json)
- **[Rotation check](../run/posebank/turns.json).** Of the 30 strict double hits, 18 had two elongated paths whose relative angle changed by at least 20° between mixtures. This exploratory screen requires eight joint observations, a major-axis RMS extent of 10 units, an axis ratio of 1.5 and a similarity-fit residual of at most 20% for each path. It does not assign anatomical meaning to any stroke.
- **[Fixed reader](READOUT.md).** On 208 generated poses it gave 140 unique first choices, 127 also passing movement and ink and 118 meeting the stricter condition. For that final fraction the noun-bootstrap 95% interval was 46.6–66.3%. Accuracy before compression was 76.9%, compressed neutral 75.0%, mixtures 67.3% and per-path sign scrambling 67.8%. The paired difference for learned minus scrambled motion was −0.48 percentage points [−5.77, +4.81]. [Scores](../run/posebank/readout.json) · [Geometry](../run/posebank/novelty.json)
- **[Fitting held-out sketches](FIT.md).** Searching 25 settings per drawing reduced mean contour distance from 6.673 pixels for neutral to 5.887 versus 5.996 for scrambled controls. The learned settings visibly moved farther. [Matching average displacement](RANGE.md) reduced the advantage to **0.031 pixels** with a 95% interval of **−0.018 to +0.073**. We found no reliable advantage for learning the coordination over equally large scrambled changes. A useful next test would require predicting motion of a hidden part from visible ones across frames of a moving subject.

## Single-stroke extension

The primary learner kept fish, baseball bat, crown, elephant, hand, octopus and shoe fixed. The [exploratory extension](SPLIT.md) divides each path into five connected sections using bends and arc length. It learned two directions for every case using the original dictionary. Four of the six evaluation subjects in this subset achieved at least two strict fixed-reader hits. The elephant and hand each achieved one. The bat folds over itself in Mix 3. Sectioning increases the freedom of the motion test, so these results stay separate. [Gallery](../run/posebank/sections.png) · [Scores](../run/posebank/sections.json)

A [supplemental naming test](SUPPLEMENT.md) used Mix 2 and Mix 4 on the extended bank. Fresh model contexts named 34/52 and 39/52. Only the crown and octopus passed both among the six revised evaluation subjects. The other **46** evaluation programs are identical across both experiments. In a post-hoc intersection, **24 of those 46** were named exactly across all four poses and passed the stricter geometry test for each one. [Guesses](../run/posebank/extra-guesses.json) · [Intersection](../run/posebank/extra.json)

## Reproduce

The installed lab uses only the repository, the Python standard library and an ES-module capable browser. Regenerating results additionally uses NumPy, SciPy, OpenCV, Pillow and Node 20+. Run the following from `latent_programs/`. The first command fetches the original split if absent. The pooled program already ships with the earlier study.

```sh
python3 -m partfirst.fetch
sh posebank/reproduce.sh
python3 -m posebank.lab /tmp/pose-lab.html
python3 -m posebank.check_lab /tmp/pose-lab.html
```

The last check additionally needs Playwright and Chromium. The script re-scores the recorded guesses and writes numbered panels to the ignored cache. It cannot reproduce independent model judgments. [JavaScript checks](check.mjs) exercise a manual pose, signed bytes, quantization bounds and both shared and local edits. Editing curve 3 changed all 50 of its primary subjects across all five settings. Editing a single neutral occurrence preserved every sibling.

Drawings adapted from [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Split and source hashes](../run/partfirst/sources.json).
