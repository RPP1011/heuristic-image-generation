# Iteration and missing subjects

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

[Measurements](../run/shared_vocab/orchard.json) · [Earlier audit](CROSSING.md) · [First feedback study](AVENUE.md) · [Scoring](COVERAGE.md)

## Move a shade with its pole

Run from `latent_programs`. This hand-written scene bypasses recognition. The offset is in units of the 256-unit image frame. The pole should follow the shade while the carrot keeps its position. Remove the pole's parent field and repeat. Now only the shade should move.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "umbrella", "form": "fabric",
         "outline": [32,80,68,44,100,32,132,44,168,80]},
        {"role": "umbrella_shaft", "form": "metal", "parent": 0,
         "outline": [96,76,104,76,104,188,96,188]},
        {"role": "carrot", "form": "gold",
         "outline": [184,168,200,160,216,168,208,188,192,188]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "umbrella", move=[24, 8]))
```

Both cases were checked against every expanded transform. In automatic scenes the umbrella in 44328 moved with its shaft. In 79555 a single carrot moved right while the other nine stayed in place. Four further edits moved a car, a carrot in another meal, a display and a donut. Geometry remains coarse. The decoder only receives the edited latent and shared vocabulary.

## Where people disappear

In the 35 lowest-coverage development photos there are 242 individual people and no final person labels. The original 35 photos are a separate group. Across all photos the default matches 1,100 of 9,181 people. The following tests concern the difficult 35.

**How much evidence was available?** We verified the cached 60 windows, six shortlisted windows and 14 head peaks against fresh RGB searches on all 35 photos. An evaluator can inspect every candidate in isolation and choose a one-to-one assignment using the minimum of box and mask IoU at 0.50. These counts depend on the answers and get zero detection credit. They ignore occlusion between competing candidates.

| Candidate source | Possible matches out of 242 |
|---|---:|
| 60 window hypotheses per photo, same simple body envelope | 23 |
| Six shortlisted windows, same envelope | 8 |
| Those six after fitting flanks | 6 |
| 14 independent head hypotheses with inferred bodies | 8 |
| Union of the 60 envelopes, six fitted shapes and 14 head-based bodies | 26 |
| Union extended with flank fits for every eligible in-frame window | 29 |

This isolates a loss during ranking even with fixed geometry. The remaining 213 people lack a passing shape among those extended proposals. The experiment cannot distinguish a missing visual cue from a failure to represent a pose, partial visibility or a bad size estimate.

**Can a provisional person ask for more evidence?** Start from the same six windows without the usual acceptance threshold. An upright body predicts where to look for a head. A local head fit then changes the center used to search for a body. Three rounds test relative scale offsets of 16%, 9% and 5%. An equal-budget control resets to the original position on each round. Both use the same three scales per round, image fields, update bounds and verification score. Each candidate may retain the original state.

| Selection on the difficult 35 | Initial | Three fixed searches | Three adaptive searches |
|---|---:|---:|---:|
| Evaluator selects a state for each window | 6 | 8 | 11 |
| Encoder selects a state, evaluator selects windows | 6 | 6 | 8 |
| Force the encoder to insert its highest-ranked window in each photo, score the actual scene | 2 | 3 | 3 |

The adaptive search helps the first two rows. It still makes 32 unmatched proposals under forced selection. For example in 61488 a later step fits a market vendor, but the scoring rule prefers a different patch. In 101491 it finds the traveler and misses two possible background matches. In 93875 it mistakes a chair for a person. The first two rows allow multiple detections. The last row deliberately imposes a one-person limit as a control.

**Broader comparison.** A lower-cost screen kept 2,474 tentative windows with prior score at least 1.45 in 1,603 photos. The screen itself excludes eight of the eleven possible adaptive matches above. At most one new person per photo was tried, ordered by score. At a budget of 100 additions in each split, direct gains were as follows. No previous match was lost. Earlier work inspected the reserve, so these are development comparisons.

| Strategy | 3,270 development photos | 1,662 reserved photos |
|---|---:|---:|
| Existing ranking | 24 | 16 |
| Recheck without moving | 26 | 14 |
| One update | 22 | 17 |
| Three fixed searches | 24 | 17 |
| Three adaptive searches | 24 | 15 |

This experiment took about 47 seconds for the local measurement pass on three CPU workers. It uses the project's directional and stance measurements. No reference labels, filenames, externally trained segmenter or per-photo rules guide the search. The provisional loop remains experimental. Another failed experiment used manual inspection of 1,600 proposed figures from 1,040 other development photos. Of these, 254 looked upright, 1,190 did not and 156 were uncertain. Local decision trees picked 16 clear positives in the highest 49 scores in grouped cross-validation, versus 20 for the existing score. Adding context improved the ranking in some tests but still promoted aircraft wheels and shop displays. Neither trial supplies default detections.

## Feedback after an object has been accepted

Run `python3 -B -m shared_vocab.iterate photograph.jpg results` for the optional loop. The baseline already includes a radial neighbor check. The additional experiment searches for further neighbors once and revisits boundaries up to three times. It selects between the original and revised outlines from image evidence. All 844 changed JSON scenes compiled and their predictions were measured again.

| Stage | Predictions | Matched before rounding | Matched after saving JSON |
|---|---:|---:|---:|
| Current default | 3,347 | 1,910 | 1,896 |
| Further neighbor search | 3,364 | 1,915 | 1,901 |
| Plus verified outlines | 3,364 | 1,921 | 1,910 |

Direct gains and losses were 27 and 16. The match count increased in 26 photos, fell in 14 and tied in 4,892. A paired bootstrap of photos with 10,000 draws and seed 2718 gives a descriptive 95% range of −2 to +24 net direct matches. The original 35 went from 45 to 44 direct matches. The priority 35 stayed at 12. All 2,946 photos without a COCO object prediction stayed that way. This is a limited refinement tool. In the earlier experiment the default lacked the current radial check, so the earlier gain of 20 cannot be added to this one.

To recompute the paired comparison without the photographs, run the following from the extracted runtime, pointing to the extracted evidence directory.

```sh
python3 -B -m shared_vocab.audit_iteration "$EVIDENCE" "$EVIDENCE/experiments/orchard/splits.json"
```

## New default searches

The structure-only audit reuses 2,000 reduced RGB inputs and 2,932 native inputs. It requires the same prediction to match the same non-crowd individual in separate one-to-one box and visible mask assignments, both at IoU ≥ 0.50. Every new search ran across all 4,932 photos. The thresholds were developed by inspecting failures. Only automatically inferred pieces enter the score.

* [Cut carrots](platter_shape.py) originally failed the taper test. Smooth colored patches suggest candidates. The rule checks compact sections, texture, repeated size, neighboring material and the grain of the surrounding food. The 21 additions give 20 matches across four meals, ten in 79555 alone. Dropping context on development gives 16 gains from 82 additions and six losses. A mild blur leaves only three gains. A pre-existing foliage label over the meal in 91543 is still wrong.
* [Umbrellas](sunshade_shape.py) can lack visible arch tips. Test a scalloped edge or converging ribs against an aligned support. Four of five additions match. In 87618 the new mask passes but the box fails. Small umbrellas and loungers in 87249 remain unnamed.
* [Rear-facing cars](coach_shape.py) use lamp contrast to suggest a scale. Verify the roof, body, axle and road. Two of four additions match. Removing the axle and road checks gives two gains from 79 additions on development. A 15% decrease in exposure erases both development gains.

The defaults gained 26 matches from 30 additions with zero losses, also after rounding. Only four of those gains are in the reserve, all on one meal. These changes address specific views and depend partly on color and illumination. They leave 31,168 of 33,078 individuals missed, with no prediction of the correct class in the photo for 26,195 of those misses. Of 80 classes, 45 receive predictions. The 1,641 photos with no visible semantic name are a subset of those lacking COCO predictions.

The 441 supplemental regions have 85 outline and 79 visible matches, or 83 and 78 after rounding. The separate 331 crowd reviews have 209 clear, 108 uncertain and 14 mismatched groups. For 93 groups there is some same-class overlap, with five reaching half coverage. None contributes individual credit.

The full scoring and fresh replay took 169 seconds on the shared CPU. Fresh inference agreed with the staged audit in all three structural modes for all 81 checked photos, covering every change, both focus sets and 44138. The live observer includes other processing. Of 16 live comparisons, nine latents were identical and 15 had the same matched objects. Live processing missed a person in 95850 that the structural audit retained. The evidence includes the discrepancies, probes and rejected experiments. The audit still leaves many objects, parts and background regions unresolved.
