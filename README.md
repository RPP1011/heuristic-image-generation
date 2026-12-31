# Heuristic Learning

## Project goal

Build an **interpretable and programmable latent space for image generation**.

A person should be able to inspect an embedding, understand what its values mean, predict the effect of an edit, and write the values needed to generate an image from scratch. An image encoder, a text prompt and a human author should all be able to work in that same space.

**Current status.** We can program individual visual primitives, rotate selected parts of a shape and control the pose of a calibrated robot. We cannot yet write a general object such as a giraffe as a set of meaningful, reusable controls and reliably render it. The experiments below use separate representations.

[Run Postcard Studio locally or on GitHub Pages](latent_programs/postcard/WEB.md).
The JavaScript app generates editable coastal images in the browser.
[Prompt lab](latent_programs/promptcraft/README.md) uses caption counts to
suggest details for a broader range of subjects. [Try two-object prompts](latent_programs/promptcraft/EXAMPLES.md)
and inspect the evidence for each proposed relationship.

[Generate a coastal poster from a sentence](latent_programs/postcard/README.md) and inspect the explicit constraints, defaults and sampled geometry. [Compare two seeds and a second prompt](latent_programs/run/postcard/preview.jpg). This small procedural vocabulary covers lighthouses, cottages, sailboats and gulls.

Start with the [scene format guide](latent_programs/SCENE_FORMAT.md) to write a JSON scene, rotate an attached part, [edit text on a sign](latent_programs/SCENE_FORMAT.md#editable-text), inspect the decoder tokens or render at 1024 × 1024. The [sleeping cat](latent_programs/tabby/README.md), [grazing zebra](latent_programs/stripes/README.md) and [five other scenes](latent_programs/folio/README.md) use one procedural renderer with individually supplied layouts and fitted appearance. These examples demonstrate editing and replay. Producing a new layout from a prompt remains open.

The [spatial detail study](latent_programs/harmonics/README.md) compares four ways to choose a single scene grid. Predicting missing signed contrasts reduced decoded RGB error by 18% in a 400-photo reconstruction check. In generation the setting became more structured, but the same subjects still lack major parts. [Compare methods and edit](latent_programs/run/harmonics/studio.html) or [generate from a prompt](latent_programs/harmonics/STUDIO.md).

The [single-grid scene study](latent_programs/confluence/README.md) jointly solves subject and environment constraints before expanding one quantized grid. The decoder receives no layers. [Edit geometry or individual tokens](latent_programs/run/confluence/studio.html) or [write a multi-sentence prompt](latent_programs/confluence/STUDIO.md). All 320 specified three-subject size orders held. Missing subject parts and low scene detail remain major failures. The [prior rendering experiment](latent_programs/tableau/README.md) is historical.

The [visual memory study](latent_programs/patchvote/README.md) matched two supplied words to two gestures in 63.2% of comparisons on 981 new photos. Averaging all examples reached 64.8%, with a 31–33× speedup for the score calculation using one vector per word. Neither memory nor [contour ranking](latent_programs/integrity/README.md) reliably improved the generated subjects. [Remove the background or scramble material](latent_programs/run/patchvote/layers.html), [edit the generators](latent_programs/run/patchvote/try.html) or [see the full images](latent_programs/run/patchvote/native.png). The score often favors visibly damaged renders over real photos. It cannot establish image quality.

The [latent bisection study](latent_programs/bisect_pose/README.md) found a prompt where the ordinary program cuts off a zebra’s legs. [Writing the latent directly](latent_programs/run/bisect_pose/zebras.png) produces a recognizable grazing animal. [Swap the outline, material, source weights and region links](latent_programs/run/bisect_pose/inspect.html) or [see the bird counterexample](latent_programs/run/bisect_pose/comparison.png). On 80 controlled scenes, observing one simulated movement improved prediction of a second edit on 78. [Identical pixels can hide different edit behavior](latent_programs/run/bisect_pose/airplanes.png).

The [competing word study](latent_programs/claims/README.md) raised the share of coarse weight from the requested subject from 54.45% to 57.43%. Removing sites also lost needed parts of subjects. [Try the three fitted generators](latent_programs/run/claims/try.html) or [inspect unselected scenes](latent_programs/run/claims/native.png). Overall image quality remains below the minimum for human annotation.

The [site-by-site inspection](latent_programs/paths/README.md) found that one competing category contributed more coarse weight than the requested subject in 51 of 256 original draws. This still happened in 38 of 207 fully annotated draws. [See six examples](latent_programs/run/paths/rivals.png) or [inspect the coefficients](latent_programs/run/paths/explore.html). Changing which observation led the blend failed to improve target coverage. [Both experimental fits remain editable](latent_programs/run/paths/try.html).

The [weight audit](latent_programs/consensus/DIAGNOSIS.md) traced 1,425 fitted poses. The word filters distinguish a target point from a point on another labeled object about 60% of the time. Disabling local pattern votes improved reconstruction, but the [same wrong subjects](latent_programs/run/consensus/weights.png) persist. [Inspect a cell and its neighbor votes](latent_programs/run/consensus/weights.html), [trace the three inputs](latent_programs/run/consensus/agreement.png), [edit geometry](latent_programs/run/consensus/try.html) or [compare all 520 scenes](latent_programs/consensus/README.md#all-generated-images). Image quality remains below the minimum for human annotation.

The [color study](latent_programs/pigments/README.md) learned how 11 spoken color words relate to RGB under pointing gestures. Given two color words and two pointing locations, it matched them correctly in 84–87% of trials across three development sets. [Try the shape and color editor](latent_programs/run/pigments/try.html), [generate from a new prompt](latent_programs/pigments/STUDIO.md) or [see the first complete scenes](latent_programs/run/pigments/native.png). Edits still color too much of the subject. A [new boundary rule](latent_programs/edges/README.md) pulled in more background. The images remain below the [minimum for human annotation](latent_programs/quality/PROTOCOL.md).

The [patch transfer study](latent_programs/reach/README.md) found evidence for missing object regions in independent photos of the same word. At similar distances from the estimated outline, adding that evidence to local appearance improved cell ranking by 2.2–2.6 percentage points across three photo sets. [Forcing every outline to grow](latent_programs/run/reach/example.png) hurt coverage measured by intersection over union. The rule stays out of the generator.

The [boundary study](latent_programs/contrastive/README.md) tested three ways to separate subjects from their surroundings. On 6,881 matched mentions, even choosing among all the tested outlines with the answer key left 31–32% of the object area uncovered on average across each photo set. [Compare editable outlines](latent_programs/run/contrastive/scale/try.html), [inspect the unselected scenes](latent_programs/run/contrastive/scale/native.png) or [generate and edit from a prompt](latent_programs/contrastive/scale/STUDIO.md). The images remain below the [minimum for human annotation](latent_programs/quality/PROTOCOL.md).

The [word and material study](latent_programs/distinctive/README.md) matched two spoken names to two gestures in 61.9% and 63.8% of comparisons on two development sets, with 50% chance. Both names were supplied. Changing the material mix helped a little, but the [full images](latent_programs/run/distinctive/surface/native.png) still confuse objects and their surroundings. [Bend one subject and change its material](latent_programs/run/distinctive/surface/try.html), [inspect a pose](latent_programs/run/distinctive/atlas.png) or [generate from a prompt and seed](latent_programs/distinctive/STUDIO.md). Human annotation stays deferred.

The [editable shape study](latent_programs/elastic/README.md) lets you bend one subject with three weights. [Try the offline editor](latent_programs/run/elastic/try.html) or [generate a new scene](latent_programs/elastic/STUDIO.md). The mesh stayed ordered in 2,850 variations. A [framing correction](latent_programs/run/elastic/framing.png) removed clipping and severe overlap in all 200 pair images. Borrowing motion from unrelated words predicted outlines better than using each object's own motion on both COCO and LVIS. [Image quality](latent_programs/run/elastic/native.png) remains below the minimum for human review.

The [relative position study](latent_programs/constellations/README.md) improved visible landmark matching from 10.63% to 12.30% on 39,244 points. [Hidden points](latent_programs/run/constellations/categories.png) remain difficult. Local refinement increased agreement even on unrelated noise and folded 13.4% of sampled interiors in real poses. [All 520 region edits](latent_programs/run/constellations/edits.png) stayed local, but the [generated images](latent_programs/run/constellations/native.png) remain below the minimum for human review. [Inspect a point across photos](latent_programs/constellations/README.md#try-the-correspondence-test) or [generate and edit your own scene](latent_programs/constellations/STUDIO.md).

The [object ownership study](latent_programs/coherence/README.md) traces the material in 379 poses to the original photos. Revising boundaries with fixed groups increased the share on the intended object from 50.7% to 51.4%. Regrouping for texture agreement reduced that share to 48.9%. The [generated scenes](latent_programs/run/coherence/native.png) still fall far short of the [minimum for human review](latent_programs/quality/PROTOCOL.md). [Compare all 80 words](latent_programs/coherence/README.md#inspect-the-poses), [see all 16 lessons](latent_programs/run/coherence/lessons.png) or [generate and edit your own scene](latent_programs/coherence/STUDIO.md).

The [fourth-instance study](latent_programs/profiles/README.md) asks what three observations tell us about an unseen object's outline. Across 18,640 COCO objects, a shared predictor beat a generic outline but lost much of the variation between words. That advantage did not reliably transfer to 58,067 LVIS objects. Using the forecast in generation slightly improved thresholded overlap while worsening probability error. [Compare all 80 words](latent_programs/profiles/README.md#what-the-viewer-shows), [see the 16 lessons and edits](latent_programs/run/profiles/lessons.png) or [generate a scene](latent_programs/profiles/STUDIO.md). Images remain below the [minimum for human review](latent_programs/quality/PROTOCOL.md).

The [photo correspondence study](latent_programs/transport/README.md) uses matches learned from video to align training photos and divide generated objects into editable regions. Across 475 poses the largest region shrank from a median of 76% to 31% of occupied cells. [All 520 edits](latent_programs/run/transport/edits.png) stayed local. The regions failed to beat misplaced motion evidence, and [stronger detail](latent_programs/run/transport/native.png) amplified conflicting edges. [Try the editor](latent_programs/transport/STUDIO.md) or [see every eight-shot word before and after editing](latent_programs/run/transport/lessons.png). The images remain far below the [minimum for human review](latent_programs/quality/PROTOCOL.md).

The [size and surface study](latent_programs/extent/README.md) lets you move a region and switch its material while keeping your hand-edited coordinates. Run `python3 -m extent.studio 'lamp' 'book left of bowl' --seed 786 --out collection` from `latent_programs/` and open `collection/scenes.html`. [Gesture-based sizes](latent_programs/run/extent/size.png) hurt small-object overlap. The new surface fit reduced reconstruction errors on noisy views of the same photo but softened [generated scenes](latent_programs/run/extent/native.png). All [520 region edits](latent_programs/run/extent/edits.png) were local, though the median region covered 76% of the subject's cells. Image quality remains below the [minimum for human review](latent_programs/quality/PROTOCOL.md).

The [local structure study](latent_programs/recurrence/README.md) learned to distinguish two named regions in a fresh photo before anyone points. A target cell scored above another named object's cell 61.4% of the time, compared with 50.7% for a shared filter. The outlines expanded too far on small objects. [See all 16 eight-example words](latent_programs/run/recurrence/lessons.png) or [compare three editable fits](latent_programs/run/recurrence/native.png). Run `python3 -m recurrence.studio 'boat above cat' 'boat below cat' --seed 23 --out collection` from `latent_programs/` and open `collection/scenes.html`. Images remain far below the [minimum for human review](latent_programs/quality/PROTOCOL.md).

The [observation audit](latent_programs/provenance/README.md) traces all 379 learned poses for the 64 original terms back to their training photos. On average, 52.6% of the material weight landed on the named object, 17.6% on a different annotated object and 8.5% on views without an eligible target annotation. The rest lay outside either set of regions. [See all 64 terms](latent_programs/run/provenance/sources.png) or run `python3 -m provenance.inspect` from `latent_programs/` to compare 456 generated images with the source measurements. This audit cannot establish recognition.

The [pair layout study](latent_programs/layout/README.md) learned a wider range of sizes and positions from co-narrated photos. On 456 held-out photos, it predicted both distributions better, but chose the larger object correctly only 52.7% of the time, down from 64.6%. Shuffling size relative to placement helped. A [position edit](latent_programs/run/layout/contact/severe.png) reduced severe overlaps from 38 to 2 among 200 images. [Compare the layouts](latent_programs/run/layout/native.png) or [generate and edit pairs](latent_programs/layout/STUDIO.md). Object identity and image quality remain far below the [minimum for human review](latent_programs/quality/PROTOCOL.md).

The [pair framing study](latent_programs/framing/README.md) uses the spread of earlier pointing gestures to size two subjects. On 524 held-out photos, predicting which subject occupied more area improved from 44.8% to 66.0%. The generated sizes still differ far too little. [Compare the first six reversals](latent_programs/run/framing/native.png) or [generate your own editable pairs](latent_programs/framing/STUDIO.md). Images remain below the [minimum for human evaluation](latent_programs/quality/PROTOCOL.md).

The [background study](latent_programs/backdrops/README.md) learns how fine detail depends on neighboring colors. It improved prediction at three scales on 2,932 new photos. Sampling that detail added grain and left objects floating. [Compare five settings](latent_programs/run/backdrops/guided/native.png) or [see all 80 terms](latent_programs/run/backdrops/versus.png). [Generate editable scenes from your own prompts and seed](latent_programs/backdrops/STUDIO.md). Run `python3 -m backdrops.inspect` from `latent_programs/` and open `cache/backdrops/scenes.html` to switch backgrounds without losing hand edits to the subjects. Images remain below the [minimum for human evaluation](latent_programs/quality/PROTOCOL.md).

The [speech and appearance study](latent_programs/referents/README.md) learns which colors, textures and gesture sizes recur for each word. Average overlap with a named object rose from 34.5% to 35.1% in new photos. The speech rule hurt presence ranking and small objects remain easy to confuse with nearby objects. [Compare three fits](latent_programs/run/referents/native.png) or [all 80 terms](latent_programs/run/referents/comparison.png). Run `python3 -m referents.inspect` from `latent_programs/` and open `cache/referents/scenes.html` to hand edit either fit across all 520 scenes. Images remain far below [DreamLite2](https://huggingface.co/papers/2612.12225). Human evaluation stays deferred.

The [boundary study](latent_programs/seams/README.md) fits outlines to image edges and learns to match local details from video. Target overlap on new photos rose from 32.6% to 33.9%. A different category still matched the estimate better in about 23% of cases. [Compare the same six prompts](latent_programs/run/seams/native.png) or [all 80 terms](latent_programs/run/seams/comparison.png). Run `python3 -m seams.inspect` from `latent_programs/` and open `cache/seams/scenes.html` to compare alignment, hand edit geometry or toggle direct 8-bit color across 520 scenes. The images remain far below the [minimum for human review](latent_programs/quality/PROTOCOL.md).

The [gesture study](latent_programs/gestures/README.md) tests whether multiple narrations of one photo help locate the named object. The previous method still did better. A learned brightness change near the base of each subject had little visible effect. [Compare four conditions](latent_programs/run/gestures/fixed/native.png) or [all 80 terms](latent_programs/run/gestures/comparison.png). Run `python3 -m gestures.inspect` from `latent_programs/` and open `cache/gestures/scenes.html` to edit all 520 scenes, including geometry and surface lighting. Image quality remains below the [minimum for human review](latent_programs/quality/PROTOCOL.md).

The [motion study](latent_programs/affinity/README.md) learns which points move together in videos and uses that evidence to group cells across aligned observations. [See the first six edits](latent_programs/run/affinity/edits.png) or [compare all 80 terms](latent_programs/run/affinity/comparison.png). Run `python3 -m affinity.inspect` from `latent_programs/` and open `cache/affinity/scenes.html` to move linked regions in all 520 scenes. The motion cue failed to improve subject localization over a simpler control. Regions are often too large. The images remain well below the [quality requirement](latent_programs/quality/PROTOCOL.md) for human evaluation.

The [previous generation study](latent_programs/contours/README.md) uses timed pointing to learn several shapes for each of 80 words. [Compare the first six images at native size](latent_programs/run/contours/native.png) or [all 80 subjects at seed 1049](latent_programs/run/contours/comparison.png). The model often draws a nearby object or a fragment. It remains well below [DreamLite2](https://huggingface.co/papers/2612.12225), our minimum before human evaluation. Run `python3 -m contours.inspect` from `latent_programs/` to edit all 520 scenes offline and compare two backgrounds for each. The [previous generator and decoder tests](latent_programs/quality/README.md) remain available.

The [geometry editor](latent_programs/discovery/README.md) uses the same decoder for hand-written coordinates and scenes generated from words. Run `python3 -m discovery.editor` from `latent_programs/` to build the offline editor. [Move one part, reshape a repeated type or transform a parent](latent_programs/run/discovery/geometry.png). A targeted movement stayed local in all 520 generated scenes. [The earlier gallery](latent_programs/run/discovery/gallery.png) documents the baseline. Both fresh tests of tracking after occlusion missed their targets.

The [previous text-to-image experiment](latent_programs/assemblies/README.md) draws from one or two spoken terms and a seed. Run `python3 -m assemblies.browser` from `latent_programs/` to build the offline generator. It learns local visual patterns and offsets from diverse scenes. A frozen reader identified 13 of 128 generated subjects among 64 choices, up from 3 for the previous decoder. [See the outputs](latent_programs/run/assemblies/prompts.png). Objects are still difficult to recognize.

The [earlier word study](latent_programs/concepts/README.md) tests learning from spoken words and pointing on fresh scenes. Eight teaching images per term raised two-point accuracy from 50% to 60.6% on COCO and 59.1% on Open Images. The [decoded filters](latent_programs/run/concepts/decoded.png) recover some color and texture. Recognizable object geometry remains open. The [earlier pilot](latent_programs/knowledge/README.md) tested a different prediction task.

[Agent guide](AGENTS.md) · [Inspect the existing codes](latent_programs/SLOTS.md) · [Experiment archive](EXPERIMENTS.md) · [Offline demos](EXPERIMENTS.md#run-the-interactive-demos)

## What should a programmer be able to do?

Imagine a table with four supports. Read which values control the tabletop, which describe the common support shape, and which place each support. Change the length of one support. The other three should keep their values. Change the shared shape and all four should update. Turn the camera and the edit should stay on the same physical part.

A hierarchy is one way to **write out what the embedding means**. For example, two occurrences of the same type can have distinct roles.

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

These IDs illustrate the notation. The two uses of 251 share a definition. A programmer can address each through its role. The inspector should read these bindings from the same values and shared weights the decoder uses. No separately stored tree should be needed to supply their meaning. The value of this structure depends on what it lets a person understand, predict and control.

## What works today?

![A table with four supports, one selected for a rotation](latent_programs/assembly/supports.png)

In this [table experiment](latent_programs/assembly/LOCAL.md), rotating one support moved 129 of 2,048 points. Applying the rotation to the shared type moved all 515 support points and left 1,533 tabletop points fixed. **We imposed the sharing rule.** The encoder initially chose four shape codes, 53, 15, 16 and 16. Forcing sharing hurt reconstruction on 29 of 42 changed objects in a separate test. The demonstration establishes the scope of an edit. It leaves open when parts should share a type.

| Capability | Evidence | Remaining limitation |
|---|---|---|
| Write an image by hand | [Six decoder-only examples](latent_programs/OBJECTS.md), including a sailboat built from pattern IDs | The author supplies the arrangement. |
| Inspect an input | [Region inspector](latent_programs/SLOTS.md) shows the pattern, color, gain and grouping of image cells. | A color boundary can split one object or merge several. |
| Edit a moving part | [Calibrated robot edits](latent_programs/transfer_pose/README.md) reached 67.3% overlap with the intended change using three RGB views. | Each robot needs its own fitted reference and movement observations. |
| Preserve an edit across views | [uCO3D camera tracks](latent_programs/motion/INTERVAL.md) improved geometry and edit placement. [MOVi-E tracking](latent_programs/motion/THREAD.md) followed one selection through time. | Motion remains difficult. The visibility rule failed all six new hide-and-return cases. |
| Generate from text | [Four seeds for “a giraffe”](latent_programs/planning/GIRAFFE.md) show what the caption weights influence. | The planner controls layout and texture. Recognizable silhouettes required a separate supervised shape prior in this comparison. |

## How we judge progress

1. **Read.** Identify which latent values and shared weights determine a visible property. Explain the role of context and what remains unknown.
2. **Write.** Set those values directly, bypassing the encoder. Predict the change and the properties that should stay fixed before rendering.
3. **Verify.** Compare the result with simpler controls on unseen examples, viewpoints and combinations. Measure unintended changes, occlusion errors and failures as well as intended effects.

We use temporal observations and multiple views to test whether a control keeps its meaning. RGB-only discovery and geometry-assisted inference are evaluated separately. Semantic labels and simulator truth are reserved for evaluation in discovery experiments. Earlier supervised models are documented as separate comparisons.

The target generator uses quantized, inspectable components and a shared renderer. It should generate its images without deep networks, pasted example layers or hand-coded object geometry.

## Try a local edit

From the repository root with Python 3.12, build an offline inspector using the checked-in weights and example code.

```bash
cd latent_programs
python -m pip install numpy scipy pillow
python -m assembly.slot_view
```

Open `latent_programs/cache/assembly/slots.html` from the repository root. Compare one occurrence with every use of the shared type, then switch cameras. The page shows precomputed views of the same edit. [Python commands and tests](latent_programs/SLOTS.md) reproduce it directly.

See the [experiment archive](EXPERIMENTS.md) for model sizes, training protocols, earlier benchmarks, dataset credits, the shoe editor and [image classification](imagenet/README.md).


## READ THESE
- https://latent-space-programming.github.io/
- https://trinkle23897.github.io/learning-beyond-gradients/
- https://trinkle23897.github.io/beating-neural-nets/
