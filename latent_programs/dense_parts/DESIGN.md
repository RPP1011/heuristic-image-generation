# Learning which regions belong together

**Design proposal · Heuristic Image Generation · baseline 2ce7374**

**Decision requested.** Run a controlled experiment on finding the shapes of objects before spending more time on naming them. Keep the current text planner, editable JSON and renderer. Only the feasibility measurements in §2 and the linked pilot results have been run. The proposed encoder, thresholds and milestones below are unvalidated.

## 1. What changes

The project has already tried contours, image features, decision trees, iterative feedback and part grammars. Repeating those steps with new names would teach us little. The missing experiment is to **learn the decision to join two neighboring regions at a particular level of the hierarchy, then test whether that decision recovers previously unreachable objects**.

Consider the junction between a chair back and a rail. It can be a real part boundary and still belong inside one chair. A dark stripe across the rail may separate neither parts nor objects. A neighboring chair can share the same color and a long edge while remaining independently movable. A single edge strength cannot express all three decisions.

| Question | What we have measured | Proposed comparison |
|---|---|---|
| Where is the object? | Handwritten searches propose rectangles. The recent pilot classifies sparse points independently. | Learn local membership from instance masks. Build competing masks before assigning a name. |
| What is the part? | A supplied part outline and known parent make the task much easier. | Predict the outline, the parent and the name independently, then replace one input at a time with the annotation. |
| Does feedback help? | Earlier passes adjusted existing outlines and searched for siblings. | Allow a predicted relationship to split a merged region or join fragments. Compare with the same number of extra image-only searches. |
| Is a rule reusable? | Many detectors were added for particular configurations. | Fit shared tests across classes. Withhold entire categories from membership training and evaluate their geometry. |
| Can we edit the result? | Manually supplied pieces already move correctly. | Measure the loss from predicted mask to compact outline to rendered ownership, then verify attachment edits. |

The previous failure was partly circular supervision. Direct annotations already fixed that in the [pilot](README.md). **The new variable is the unit of prediction.** A training row describes a possible cut or join, with a known consequence for a complete object. Merely changing datasets or adding iterations does not test this hypothesis.

## 2. Evidence and limits

### Existing results

* [Earlier candidate audit](../shared_vocab/LAGOON.md) found 281 possible joint box-and-mask matches among 938 objects using two searches. Only seven remained among the best 20 guesses per photo after class filtering and ranking. Both proposal coverage and selection lost objects.
* [Earlier outline grammar](../shared_vocab/GRAMMAR_SEGMENTS.md) raised saved hits from 421 to 427. Its paired interval for the gain included zero. [Extra sibling searches](../shared_vocab/AVENUE.md) added more guesses after the first pass without adding correct matches.
* [Direct supervision pilot](results.json) achieved 6.10% mean IoU with balanced local texture and coordinates against 4.97% with balanced coordinates alone. This was a sampled grid on 18 development scenes. Only 29 of 36 trained labels had positive evaluation points.
* With supplied boundaries and parent categories, PartImageNet++ yielded 1,501 correct part names out of 2,029. On ADE20K, parent majority alone got 57/120, the ADE tree 56/120 and pooled training 47/120. [Six naming translations](aligned.json) recovered 55/120. There is no demonstrated cross-dataset gain. A rule that calls both an upper and a lower narrow chair piece a leg passes neither an attachment test nor an edit test.

### New feasibility check

Run from `latent_programs/` with the pilot cache available. [The check](feasibility.py) uses SciPy and OpenCV. It fits nothing and reads only the 18 previously inspected ADE training-split development images.

```sh
python3 -B -m dense_parts.feasibility
```

At 192 pixels on the long side, the [existing rectangle generator](../shared_vocab/region_primitives.py) emitted 6,338 boxes. Treat each filled rectangle as a mask. Maximum-cardinality one-to-one matching at mask intersection over union (IoU) ≥ 0.50 recovered **114/238 top-level polygons (47.9%)**. All 238 survived resizing. For regions of at least 64 pixels it recovered 108/204. The remaining small regions got 6/34. This includes scene surfaces alongside countable objects. It is a ceiling for selecting these exact rectangles on these images. A different search or a changed outline can exceed it.

A second question is how much geometry a representation can express. Give an oracle the true mask and let it select any union of square cells, independently per target. No connectivity, candidate cap or competition is imposed.

| Cell side at 192 px | Targets expressible at IoU ≥ 0.50 | Fraction |
|---|---:|---:|
| 16 px | 115 / 238 | 48.3% |
| 8 px | 172 / 238 | 72.3% |
| 4 px | 216 / 238 | 90.8% |

For target area A and cell overlaps I inside and E outside, the IoU condition is sum(I − 0.5 E) ≥ 0.5 A. Include every cell with positive contribution. This is an exact feasibility test for an unrestricted union. The oracle sees the answers. **90.8% is not measured recall** and cannot be subtracted from the one-to-one box result to claim an attainable gain. It does show that fixed 8-pixel cells alone cannot reach the proposed 80% target on this sample. Start at four pixels, measure the remaining failures, and test adaptive subdivision separately.

## 3. Data contract and leakage controls

| Source | Allowed training signal | Limits |
|---|---|---|
| [ADE20K](https://huggingface.co/datasets/1aurent/ADE20K) | RGB, original polygons, separate instances, immediate parent IDs, depth and occlusion metadata where reliable | The current cache contains gray thumbnails and polygons. Re-fetch the extra fields before depth experiments. Omitted parts are unknown. |
| [PartImageNet++](https://huggingface.co/datasets/lixiao20/PartImageNetPP) | Part polygons, category vocabulary, relative shape and placement | The pilot used annotations only. A union of annotated parts is an approximate object extent. Without paired photos, exclude these examples from pixel learning. |
| COCO | Independent transfer check on unseen image IDs with applicable object masks | Previously explored COCO photos including 44138 are regression cases. Unlabeled background is outside the instance task. |

Keep source annotations separate from inference. Save a manifest per run containing revision, source image ID, image digest, original dimensions, resize transform, split, category mapping version, exclusions and reason. Whole photos and near duplicates stay together. Use the original instance IDs, including ID zero. Reject cycles and missing parent links before generating examples. Preserve raw names alongside explicit aliases. A side-specific arm may share geometry with an arm while retaining its side.

1. Keep the pilot's 81 fit and 18 development scenes for debugging. Their scores informed the design.
2. Before scaling, lock a larger disjoint sample of ADE training photos, initially 1,500 fit, 250 tuning and 250 confirmation, subject to accessible data. Group by source and near duplicates, stratify scene families and object sizes, record the seed and publish the exact IDs. Exclude the 99 pilot photos. Stream shards within the available storage budget.
3. Within fitting, hold out selected object families entirely for a separate category-transfer experiment. Exclude photos containing those families from that fit. Evaluate unnamed masks on them. A category unavailable to the name classifier cannot count as a correct named prediction.
4. Use tuning for feature search and thresholds. Freeze code, weights, budgets and report definitions before confirmation. Record any use of confirmation data for subsequent changes and obtain a new untouched set for the next claim. Keep official ADE validation for the final frozen system.
5. Each inference call receives the image and shared rules only. Strip filenames, source dimensions beyond the actual raster, category lists, neighboring dataset rows and annotations. Save predictions before joining evaluation data. Never recycle earlier predictions as positive or negative truth.

## 4. First experiment — can shape recovery improve?

### 4.1 Build local training decisions

At a fixed image scale, make a four-neighbor graph of cells. Each edge represents two adjacent regions. The first implementation uses gray input so it can run on the cached sample. Extract directional derivatives on both sides, continuity along the shared edge, tangent alignment, corner and junction support, local texture change, common boundary length and relative area. Normalize distances by working scale. Keep absolute screen position out of the primary membership model. Give a separate control access to position.

For each sufficiently annotated adjacent pair, compute two targets independently.

| Observed ownership | Same root instance | Same immediate part at the selected depth |
|---|---:|---:|
| Both inside one annotated rail | 1 | 1 |
| Rail and upright on the same chair | 1 | 0 |
| Two different chair instances | 0 | 0 |
| Same chair, one side lacks part labels | 1 | ignore |
| Ambiguous overlapping roots or unknown ownership | ignore | ignore |

For the initial purity rule, require at least 90% of each cell to have one unambiguous owner for that target. For root ownership follow parents to the root. For part ownership compare ancestors at a common annotated depth. Exclude unresolved occlusion from ownership training and report its prevalence. Train a separate pixel-edge test on contour crossings so discarded mixed cells do not remove the actual boundaries from training. At evaluation, retain difficult targets.

Sample hard cases from high-gradient interiors and low-gradient annotated seams. These are evidence about membership. They do not by themselves label shadows, materials or occlusion. Test shading sensitivity with controlled brightness ramps and texture changes that leave the annotated geometry fixed. Compare with a true seam having matched contrast. Keep augmented copies with their originals.

### 4.2 Learn inspectable rules

Start with shallow binary trees using the pilot's JSON format. For each target, compare raw edge strength, a single learned threshold, then depth-limited combinations. Store positive and negative counts, distinct source images, and the path taken. Estimate leaf frequencies on withheld fitting folds with the original class prevalence. Balanced sampling alone distorts probabilities.

Search over a small typed vocabulary of measurements, comparisons, conjunctions, relative offsets, repetition and adjacency. Bound expression depth and candidate count before the run. For example, test whether collinear continuation across a gap helps after controlling for contrast. Retain a new test only if it improves held-out proposal recall at the same budget and survives removal and randomized-feature controls. Store a repeated measurement once, reference it by ID and account for serialized bytes and CPU time. The search automatically fits thresholds and combinations. The initial operators and constraints are programmed.

### 4.3 Assemble competing candidates

1. Start from cells. Compute the root and part scores for every neighboring pair once.
2. Merge the strongest supported adjacent pair first. Maintain a priority queue. Update the shared seam score using a length-weighted average of original contact evidence. Break ties by stable region IDs. Retain the two children and their union so early decisions remain reversible.
3. Use separate merge histories for root and part scores. A high root score and low part score should yield one object with distinct internal pieces. Never force a merge across an unsupported gap. A disconnected occurrence can later be proposed by a separate continuity test and measured as its own ablation.
4. Rank candidate masks by closure, weakest boundary support, interior agreement and stability across nearby thresholds. Fit a class-independent quality score against best training-mask IoU using out-of-fold proposals. Suppress near identical masks above 0.90 mask IoU. Preserve nested candidates at different levels.
5. Freeze the first 100 root candidates per image for the primary test. Also report recall at 10 and 300, the unranked pool, unique masks before pruning, edge evaluations, peak memory and time. Set equal work ceilings for competitors. Report a recall-versus-time curve if equal output counts hide unequal generation costs.

```text
image → measurements → neighboring-cell decisions → competing masks
                                                     │
                         frozen candidates and scores ┤
                                                     ↓
                              role hypotheses → proposed attachments
                                      ↑              │
                                      └─ local split or join request
                                                     ↓
                                      selected scene → editable JSON
```

### 4.4 Factorial comparison

Run every arm on the same images, grid, mask rasterizer and scoring code. Use the same ranker feature definitions and training budget wherever applicable. The earlier audit's joint box-and-mask scores serve as history only.

| Arm | Candidate geometry | Selection | Question |
|---|---|---|---|
| A | Existing rectangles | Common quality ranker | What can the current search do? |
| B | Cell unions using gradient strength | Common quality ranker | Is allowing unions enough? |
| C | Cell unions using learned root membership | Common quality ranker | Does learning the cut help? |
| D | C plus independent part evidence | Same budget | Do internal seams improve whole objects? |
| E | D plus targeted feedback | Same total work as extra image-only passes | Do predicted relations add information? |

Also evaluate shuffled membership scores within comparable contrast bands, and the best possible selection from each arm's actual candidate pool. If B and C tie, keep B. If unranked coverage is high and ranked recall low, work on selection. If both are low while the cell oracle is high, inspect merge history and proposal diversity. If the cell oracle is low, change spatial resolution before adding semantics.

## 5. Recognition, attachment and bounded feedback

Train on both annotated regions and realistic imperfect proposals. For the latter, generate candidates out of fold, assign targets only against human annotations and label ambiguous matches unknown. Keep hard negatives from lookalike shapes, same-class neighbors and plausible pieces of the wrong parent. Compare against the most frequent role for each supplied parent.

For each candidate, retain its top role alternatives plus unknown. Score a prospective child-parent pair using relative position, extent, shared contact, orientation, repeated spacing, independent appearance evidence and the changes in visible ownership it would require. Include an unattached option. Require a single immediate parent, no cycles, and compatible visible ownership. Treat support, proximity and part ownership as separate relations. A seated person and a chair should remain separately movable.

Start with bottom-up candidates. Then permit at most two rounds of local revision. Use a fixed allowance of 20 additional split or join requests per image per round. Each request names a missing part or contradicted attachment, a region to inspect, the old hypothesis and a predicted measurable consequence. Re-evaluate actual image evidence. Reject additions supported only by a parent prior. Stop when no accepted change improves the frozen objective or when the allowance is reached. Keep the best previous state and log gains and losses.

For an evaluation example, hide one chair leg from the initial proposals. A repeated-leg rule can predict a search window. The new leg must have local boundary support. Repeat with the leg deliberately absent, with a shuffled parent, and with the same search budget spent on high-uncertainty seams. Count both recovered legs and hallucinations. The intervention is a diagnostic separate from natural misses.

### Replay the same question with corrected inputs

| Inputs supplied during diagnosis | Remaining test | Interpretation of a large gain |
|---|---|---|
| Image only | Full pipeline | Reference for every comparison |
| Image and best available candidate chosen by truth | Name the selected candidate | Ranking discarded usable geometry |
| True mask only | Name the region | Candidate geometry or coverage limits recognition |
| True masks and names | Assign immediate parents | Remaining failure is association |
| True masks and parent identity | Name the child | Compare directly to the part pilot |
| Correct hierarchy and outlines | Compile, decode and edit | Remaining failure belongs to the representation or renderer |

Change one input at a time where possible. Match the same instances across diagnostic arms, identify unmatched denominators and report a conditional score as well as the full-population score. Supplied truth is disallowed in the headline image-only result.

## 6. From a selected region to the editable latent

Map fitted outlines into the existing aspect-preserving 256-unit canvas. Simplify and quantize with the existing [outline code](../shared_vocab/quantize_outline.py). Preserve parent-before-child ordering and map known roles through the existing vocabulary. If a role lacks a compatible representation, report it explicitly and retain unnamed geometry where supported. Record drops from the 96-piece limit, collapsed polygons, occlusion ordering and unavailable forms. Never encode uncertainty by silently substituting another subject.

The following hand-written control bypasses perception. Its values are illustrative. Run it from `latent_programs/`. Moving the umbrella should carry the panel and leave the bottle fixed.

```python
from shared_vocab.library import Library
from tabby.program import transform
import numpy as np

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "umbrella", "form": "fabric",
         "outline": [20,100,44,68,80,56,120,60,156,80,176,108]},
        {"role": "umbrella_panel", "form": "fabric", "parent": 0,
         "outline": [72,60,80,56,104,60,136,104,52,100]},
        {"role": "bottle", "form": "hide",
         "outline": [192,128,208,128,208,148,220,164,220,216,180,216,180,164,192,148]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "umbrella", move=[24, 8]))
for i, expected in enumerate(([24, 8], [24, 8], [0, 0])):
    key = f"environment.{i}"
    delta = transform(key, after["groups"]) - transform(key, before["groups"])
    np.testing.assert_allclose(delta[:2, 2], expected)
```

Repeat on predicted assemblies. Move only the child, remove the parent link and swap two proposed parents. Report transform changes and visible ownership separately. An occlusion change can alter visible pixels on a stationary sibling. Run replay without the original image or inspector.

Keep full masks, candidate IDs, original pixel spans, scores, evidence paths and rejected alternatives in a separate diagnostic record keyed by latent JSON path. The latent contains shared references, editable geometry and bindings only. Account for shared rule bytes and per-scene bytes separately. Compare shape IoU before simplification, after quantization and after visible ownership. The renderer receives one coherent scene. No image patches enter replay.

## 7. Scorecard and decisions

These targets are proposed milestones. The pilot used different tasks and cannot satisfy them.

| Milestone | Proposed success criterion | Required companion measurements |
|---|---|---|
| Boundary recovery | ≥85% recall at a distance of two working pixels at 192 px long side | One-to-one contour matching, precision and F1 at the same threshold, precision-recall curve, separate root and internal seams |
| Proposal recall | ≥80% of countable instances at mask IoU ≥0.50 among the first 100 proposals per photo | Maximum-cardinality one-to-one assignment, recall at IoU 0.75, size bands, separate surfaces and all-root results |
| Mask-assisted recognition | ≥80% top-one accuracy given an annotated object mask | No supplied class or parent, macro accuracy, known vocabulary coverage, unknown rejection |
| Part attachment | ≥85% correct immediate parent given annotated masks and no parent IDs | Real sibling distractors and null parents, plus end-to-end linked-pair precision and recall with predicted masks |
| Scene segmentation | ≥30% mean semantic IoU from the image alone | Full-resolution visible masks on a frozen label mapping, per-class support, false positives, missing classes, score after JSON replay |

Define countable objects, surfaces, unknowns, void pixels and the mapping to the standard ADE scene-parsing categories before testing. Use verified visible semantic maps for scene IoU. Do not derive overlapping semantic truth by arbitrary polygon draw order. Count predictions on labeled background as false positives. Report omitted labels and coverage. A target erased by resizing is a miss. For end-to-end links, match predicted endpoints to reference instances one-to-one first. A missing parent or child cannot quietly disappear from the denominator.

Report paired 95% intervals from 10,000 image-group bootstrap resamples, pooling numerators and denominators anew in each draw. Publish failures by object size, scene family, occlusion and frequency. Show fixed examples from low, median and high coverage groups. Include at least one empty prediction and one false positive where available. Use no external human review gate for ordinary iteration.

### First decision, before any large run

The first deliverable is a reproducible A/B/C comparison with the proposals frozen before scoring. A proposed practical threshold for carrying C forward is **at least five absolute recall points above the stronger of A and B** at the fixed budget, with the paired gain positive at the lower confidence bound on confirmation. Check precision at the same boundary recall and report small-object regressions. If the gain is uncertain, retain the simpler baseline and gather independent evidence. Five points is a proposed engineering threshold, separate from the 80% research target.

| Order | Deliverable | What would change the next step |
|---|---|---|
| 0 · completed here | Reproducible 18-scene geometry ceiling | Fixed coarse cells lose too much detail. Test four-pixel cells first. |
| 1 | Split manifest, pixel ownership tests, boundary examples and controls | If the annotation mapping is ambiguous, exclude and account for those edges before fitting. |
| 2 | A/B/C candidate lists, matched-cost curves and failure records | Spend the next iteration on resolution, merging or ranking according to the measured loss. |
| 3 | D, role and attachment replays with corrected inputs | Continue pooled learning only where cross-source transfer beats within-source controls. |
| 4 | E, feedback controls, JSON compilation and intervention tests | Keep feedback only if it improves image-only outcomes against equal-work search. |
| 5 | Frozen validation report, compact rules and representative failures | Claim each milestone only on its specified task. Preserve unsuccessful comparisons. |

The initial experiment needs no paid infrastructure. The pilot cache fits locally. Check available storage before scaling, stream and discard raw batches after extracting reproducible measurements, and preserve split manifests. No new runtime dependency or change to the public generator is required for stages 0–2.
