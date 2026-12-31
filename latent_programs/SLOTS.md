# What does a repeated concept mean?

**Status — diagnostic examples only.** The [design guide](../AGENTS.md) describes the intended embedding. These experiments test edit mechanics and show what the existing codes lack. A graph exported for inspection is a report. It supplies no learned entity hierarchy to the text generator.

A type has one definition. A role names one place inside its parent. Following roles from the scene root gives an occurrence, with its own position and other instance parameters. An edit can select that path or all uses of a type. The [expander](assembly/slots.py) rejects duplicate sibling roles and cycles. It permits the same type to appear twice, including when that type expands into further parts.

[Graph and predictions](run/slot_graph.json) · [Interventions](run/plan_concepts.json) · [Example and tests](assembly/test_slots.py) · [Giraffe outputs](planning/GIRAFFE.md)

```python
from assembly.slots import Concept, Slot, expand

# Illustration of the addressing rule. The numbers are example IDs.
defs = {k: Concept(k, (), (), {}, {}, {}) for k in (112, 251, 307)}
defs[42] = Concept(
    id=42,
    children=(Slot(112, 0), Slot(251, 1), Slot(251, 2), Slot(307, 3)),
    relationships=(), variations={}, appearance={}, expansion_rules={},
)
nodes = dict(expand(defs, 42))
assert nodes[(1,)] is nodes[(2,)]
```

The two executable examples share this data structure. Their dictionaries are separate. A type number is meaningful only within its dictionary.

## What actually drives the decoder?

| Field | [Photo](branches/concept_graph.py) | [Depth views](assembly/slots.py) |
|---|---|---|
| ID and children | Learned 4 × 4 brightness patterns 0–255. Equal child types in the same order and relative position share a local definition from 256 up. | Learned density patterns 0–63. Composite IDs start at 64 and are local to this program. A composite can carry geometry itself. |
| Relationships | Recorded relative offsets of the two child origins | A minimum spanning tree between sampled surfaces. A pivot and gap are stored per attachment. |
| Variations | Four-bit gain per leaf | Box endpoints per occurrence. A manual rotation moves the addressed subtree around its saved pivot. |
| Appearance | Shared brightness pattern with five bits per color channel on each occurrence | Fixed depth shading used for inspection |
| Expansion | Deterministic union. Each of the 1,024 cells must be written exactly once. | Replay the five records. Optional conditional frequency estimates can fill a missing density given placement. |

**The missing piece is learning a reusable parent across examples.** Both adapters start from existing encodings. Neither can infer an arbitrary scene from a parent ID alone. Position, contact and type repetition within one image are evidence to test. They do not establish stable semantic roles, disentanglement or identity across observations.

## An actual table program

![Four uses and a local rotation](assembly/supports.png)

For [development object 545](assembly/LOCAL.md), six depth views gave five boxes. The independent density choices for the supports were 53, 15, 16 and 16. A manually imposed sharing rule tied them to the best joint choice, 16. The original encoder used similarity to select those densities. The graph reads the resulting IDs and attachments directly.

```mermaid
graph TD
    T["Local composite 66 · top density 49"] --> A["Role 0 · type 16"]
    T --> B["Role 1 · type 16"]
    T --> C["Role 3 · type 16"]
    T --> D["Role 4 · type 16"]
    A --> R["Shared point renderer"]
    B --> R
    C --> R
    D --> R
    T --> R
```

Address 2 belongs to the top. The roles use the other record addresses. They stay fixed during these rotations. Re-encoding a different view may assign different addresses. The graph recreates the exact 20 bytes before editing. Rotating role 0 moved 129 points. Applying that rotation to every use of type 16 moved 515 points and preserved all 1,533 top points exactly. The viewer shows three camera angles rendered from the same point sets.

```python
import json
from pathlib import Path
import numpy as np
from assembly.local import FILE, Local
from assembly.slots import Frequencies, Graph

with np.load(FILE) as weights:
    model = Local(weights)
src = json.loads(Path("run/assembly_supports.json").read_text())
g = Graph(model, bytes.fromhex(src["program"]["after"]), Frequencies(model.index))
one, one_mask = g.edit(path=(0,))
all_four, shared_mask = g.edit(type_id=16)
filled_code = g.fill((0,), method="geometry")
```

## Can a parent predict a missing child?

This exploratory test reused 128 previously examined ShapeNetPart programs. Hide one of four non-anchor density IDs at a time. Supply all five boxes. Choose the largest approximate surface area as anchor from geometry alone. No two boxes within a tested program have identical bounds. Use the child's longest axis, the axis of largest center displacement from the anchor and the sign of that displacement. The frequency tables count the 2,048 stored training programs. Add one count per type globally, then smooth each conditional row with 20 observations from the preceding distribution.

| Information supplied | Mean bits per hidden type ↓ | Top choice correct ↑ |
|---|---:|---:|
| Overall frequencies | 5.516 | 8.59% |
| Relative geometry | 5.352 | 12.30% |
| Geometry and anchor density | 5.424 | 14.06% |

Over 512 predictions, geometry saved 0.164 bits [0.022, 0.304]. Adding anchor density saved −0.072 bits [−0.168, 0.022]. Intervals use 10,000 paired whole-object bootstrap draws with seed 117. Geometry is the default. The test scores all four box contexts per object independently of the contact tree. In interactive use, a conditional fill is available only when the anchor is also that slot's contact parent. Predicting a density with known bounds leaves the number, placement and relationships of children unresolved.

## Try the two inspectors

Run from `latent_programs/` with NumPy, SciPy and Pillow. Use the checked-in weights. The generated example uses a separately supervised silhouette control. No new training or paid compute is required.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m assembly.slots
python -m assembly.slot_view
python -m planning.weight_control
python -m branches.token_view
python -m unittest assembly.test_slots branches.test_concept_graph
```

Open `cache/assembly/slots.html` or `cache/branches/tokens.html` locally. In the latter, choose **Open photo** or use the demo. Click **Find repeated type**, then **Next occurrence**. Compare a tint with **Tint every occurrence of this type** off and on. The image stays in the tab. The automatic tokenizer merges adjacent regions using learned color boundary costs. It can split a single object or group unrelated objects together.

Use **Export JSON** for exact replay. Pass its path to `python -m branches.concept_graph exported.json` to obtain `graph.json`, `replay.png` and `edited.png` under `cache/branches/graph/`. Passing a photo directly resizes it with Pillow, which can differ from the browser crop. The browser test `python -m branches.check_tokens` needs Playwright and `/usr/bin/chromium`. On the demo it checked all 2,047 addresses and matched both edited images pixel for pixel. Only three composite definitions repeated. One chosen two-cell type occurred twice.

## Compare the actual address spaces

* **Caption planner.** At pixel (64, 64) for “a giraffe”, seed 0, changing split 58 to 3 affects 16 grid cells with subsequent choices frozen, or 249 with resampling. “A table” gives 16 and 308. “A robot” gives 16 and 280. None has an entity address in this planner.
* **Geometry-assisted table.** The address selects an attached group that rotates across views. Sharing was imposed in the example.
* **Calibrated xArm.** A separate learned kinematic hierarchy C → A → B propagates an A edit to 1,853 CA and 2,641 CAB points, leaving 2,118 unchanged. In frame 10 the changed-region IoU is 70.06% versus 27.80% with the same codes applied independently. This needs robot calibration. Reproduce with [tree](tree/README.md) and [pose](transfer_pose/README.md) assets, then run `python -m planning.concepts`.
* **RGB motion.** [Following a click](motion/THREAD.md) still failed to establish stable moving parts or reliable suppression during occlusion.

A useful next test would learn repeated parent rules on one set of identities, then hide an entire child including its bounds on unseen identities. Require lower description length including the rule cost, better prediction than spatial controls and an edit that stays attached across a change of view. Keep any inferred role anonymous until those interventions establish its behavior.
