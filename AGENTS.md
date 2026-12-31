# Agent guide for Heuristic Learning

## Project goal

Build an **interpretable and programmable latent space for image generation**. A person should be able to read what the model has represented, predict what a change will do, and write or edit the latent values directly to generate the intended image. The same meanings should work across inputs, views and contexts. Judge work by what becomes understandable and controllable.

## How to read and write the representation

A concept hierarchy is one way to express the composition already present in the embedding. Learning a hierarchy is not the success criterion. A useful primitive can be shared across contexts when its role and effect are clear. Avoid assuming a semantic taxonomy in advance.

Use `z` for the quantized state of a scene and `W` for learned, shared weights. The encoder infers `z` from observations. A text planner should eventually infer a distribution over the same coordinates. A person can set those coordinates directly. One decoder uses `z` and `W` to generate a coherent image for the requested view.

**Treat the diagram and the Python notation as ways of reading the embedding.** The inspector reads the actual bindings and parameter values that the decoder uses. Never require a separately serialized hierarchy to give an embedding its structure. Never infer the explanation by clustering rendered pixels or ranking nearby vectors. The decoder must work when the inspector is absent. Account for every per-identity mask, reference, transform and appearance value as part of the representation, even if it rarely changes.

For example, a human might read one active binding as

```python
Concept(
    id=42,
    children=[
        Slot(type=112, role=0),
        Slot(type=251, role=1),
        Slot(type=251, role=2),
        Slot(type=307, role=3),
    ],
    relationships=learned_constraints,
    variations=learned_parameters,
    appearance=shared_attributes,
    expansion_rules=learned_distributions,
)
```

These IDs are illustrative. Type 251 has one reusable meaning. Roles 1 and 2 bind two occurrences. Each can have its own pose and variation. A shared edit should reach both. Changing one occurrence should preserve its sibling except for consequences predicted by the model, such as occlusion. A parent transformation should propagate through its descendants. Every reported field should trace to the coordinates or weights responsible for its effect. Mark unknown fields explicitly.

## What counts as progress

1. Start with a specific operation a person should be able to perform. State which values they can read or set, what should change, and what should stay invariant. Include a manually written example that bypasses the encoder when testing generation.
2. Discover repeated behavior from raw observations. Use temporal continuity, independent motion, occlusion and multiview consistency to propose persistent entities and recursive parts. Keep RGB-only inference separate from geometry-assisted inference. Reserve semantic labels and simulator truth for evaluation.
3. Establish a shared type by testing its behavior in different contexts. Can the same parameters predict a withheld part or transfer a controlled change across unseen identities? If incompatible effects remain after conditioning on the visible role and context, investigate polysemanticity. A new name or ID alone resolves nothing.
4. Compare against simpler controls at matched information and compute. Remove the proposed binding or exchange roles while holding appearance and other factors fixed. Check predictions, localized edit effects, side effects, and persistence across views. A diagram, exact replay, high cosine similarity, a spatial subdivision or a better reconstruction alone cannot establish conceptual discovery.
5. Keep the generator non-deep, quantized and inspectable. Use one shared renderer. Avoid pasted examples, hand-authored object geometry and hidden per-instance state. Carry a mechanism into generation only when its effect can be traced and measured.
6. Publish the protocol, code, weights, data provenance, controls, held-out units, uncertainty, representative failures, visual examples and costs. State exactly what was learned, inferred, programmed, or supplied. Preserve failed experiments as such.

## Check for circular evidence

Trace the inputs to a proposed test. The [robot fitter](latent_programs/tree/fit.py) unions a child's motion mask into the selected parent's mask. Recovering that parent by testing containment of the repaired masks would only recover a decision the fitter had already made. Likewise, imposing a shared type on four table supports and then detecting four uses tests bookkeeping. Neither counts as discovery.

One way to test whether this particular compositional rule helps is to infer a new example with one occurrence hidden. Withhold its location as well as its contents. Measure whether the parent predicts the missing occurrence better than matched local and spatial predictors. Change the value for role 1, keep role 2 fixed and verify the distinct effects in a withheld view. A shared change to type 251 should transfer to both occurrences. Do not supply the intended grouping or the number of repeats.

## Where the project stands

- [Current evidence and missing pieces](latent_programs/SLOTS.md) describes diagnostic adapters. The table uses a forced tie. Image merges are local. The caption planner has spatial codes. These are partial demonstrations of programmability. The text planner still lacks controls for individual entities and their parts.
- [Robot calibration](latent_programs/tree/README.md) and [pose edits](latent_programs/transfer_pose/README.md) demonstrate causal composition. Each identity still requires separately fitted structure. A pose vector alone cannot specify the scene.
- [Temporal edits](latent_programs/motion/THREAD.md) test RGB persistence on MOVi-E. [View transfer](latent_programs/motion/INTERVAL.md) covers camera tracks. Use those observations to test the representation. Keep image generation as the downstream objective.

## Working practice

Run Python modules from `latent_programs/`. Read the relevant protocol before changing an experiment. Preserve frozen evaluation splits and published evidence. Keep raw datasets and temporary renders in ignored caches. Run focused tests and check that edits affect the intended outputs.

For the current pilot use Runpod for training, with bounded jobs and a recorded stop condition. Check cumulative spend against the authorized $20 initial cap before launching a job. Parallelize independent hypotheses when requested. Prefer cheap falsification using existing weights before scaling. No benchmark reruns are needed for this objective.
