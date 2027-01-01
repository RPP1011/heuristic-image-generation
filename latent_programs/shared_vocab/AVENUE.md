# Feedback from objects to pixels

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

[Full audit](../run/shared_vocab/avenue.json) · [Grammar experiment](GRAMMAR_SEGMENTS.md) · [Earlier results](SQUARE.md) · [Scoring protocol](COVERAGE.md)

## Move one book without moving its neighbors

The shelf search writes one outline for each book. Their common support helps detection. It does not force a group transform. This hand-written control bypasses detection. Move the left book 24 units right and eight down. The second book should stay in place. A deliberately incorrect parent link makes the second book move too. Removing that link restores the independent edit.

```python
from shared_vocab.library import Library

lib = Library()
z = {
    "vocabulary": lib.version,
    "instances": [],
    "structure": {"pieces": [
        {"role": "book", "form": "paper",
         "outline": [48,64,76,64,76,180,48,180]},
        {"role": "book", "form": "paper",
         "outline": [80,56,112,56,112,180,80,180]}
    ]}
}
before = lib.expand(z)
after = lib.expand(lib.edit(z, "left book", move=[24, 8]))
```

Six more tests move a single automatic book, banana or donut. All other instance transforms stayed fixed. The geometry decoder still draws plain shapes. Matching an object does not establish that the decoder can render it realistically.

## What is learned

The structural encoder combines programmed features and rules with detectors fitted in this project. For example, [the edge field](profile_shape.py) measures six gradient orientations and two signed directions. [A whole-person scanner](stroll_shape.py) correlates 1,080 fitted coefficients and adds a bias. The [original fit](MARKET.md) used 3,534 augmented positive windows from manual body marks on 331 photos and two rounds of hard negatives. Other branches use learned comparisons and threshold tables, including [torso measurements](FORUM.md). Fixed inference parameters still count as learned. This path has no external pretrained vision model.

A diagnostic removed entire searches that require fitted tables, including their dependent geometry checks. It retained the independent shoulder, outline, and object searches and used a file-open guard during inference. It also retained the raw sky proposal without its fitted verification stage. This is a branch removal experiment. It cannot assign credit to individual coefficients or prove all remaining thresholds independent of prior example inspection.

| Photos | Individual targets | Default hits | Fitted branches disabled |
| --- | ---: | ---: | ---: |
| Original 35 | 240 | 44 | 34 |
| 35 with low coverage | 762 | 4 | 4 |
| 100 sampled with seed 192 | 615 | 30 | 10 |
| Total | 1,617 | 78 of 115 predictions | 48 of 66 predictions |
| People only | 454 | 25 | 5 |

The earlier version scored 74 and 44 on these same 170 photos. The three new handwritten searches added the same four matches on both paths. These photo groups have different selection criteria. The difference is conditional on this sample.

## Feedback experiment

Run from `latent_programs/` with a new destination.

```sh
python3 -B -m shared_vocab.iterate photograph.jpg results --grammar voted
```

The [optional command](iterate.py) runs the structural branch directly. It saves separate editable latents, scenes and decodes in `initial/`, `neighbors/` and `verified/`. With `--grammar strict` or `--grammar voted`, it also processes the initial scene independently into `grammar/`. The [learned tables](../run/shared_vocab/grammar_segments.json) ship with the runtime. In `feedback.json`, the decision keys index the expanded scene. Pass zero retains the input outline. The grammar actions index the initial scene and record side number, chosen path and reductions. The decoder does not read the scores, trace or source photo.

1. [Search for another instance](repeat_feedback.py). Two initial oranges, bowls, donuts or clocks establish a median size and aspect ratio. Search around earlier centers for opposing edges at three scales. Reject existing claims, then insert qualifying shapes behind earlier foreground objects. A later round can use new detections as spatial support. Size stays tied to the initial detections. No class is introduced from an empty scene.
2. [Refine the outline](contour_feedback.py). The current vertices predict edge normals. A bounded search samples nearby gradients, ignores covered samples and jointly adjusts connected vertices. The next pass remeasures using those revised positions and directions. For people the head, attachment and vertical body levels remain fixed. Round objects keep convex outlines. The fit uses a small linear solve and has no parameter training.
3. [Check the alternatives](feedback_checks.py). Seven different sites per edge measure contrast between the two sides relative to variation inside each side. A displacement penalty and a minimum score improvement of 0.015 allow an unchanged result. Of 2,228 outlines with alternatives in the separate refinement trial, 1,034 stayed put. The check chose passes one, two and three for 224, 379 and 591 outlines. This is an image-based choice among computed states. It still pays for up to three passes.

### Separate controls

The neighbor experiment had 20 eligible photos and 73 initial matches. One pass gained 13 from 25 additions without losing any. Two and three passes gained the same 13 from 31 and 35 additions. Requiring two nearby witnesses gained 11 from 23. Searching three times as far on the first pass gained 11 from 41. Three passes with the image horizontally flipped under unchanged proposals gained one from 51. The active experiment uses one neighbor pass.

The outline experiment changed candidate geometry in 1,364 photos. The initial count there was 1,254. Passes one through three reached 1,260, 1,261 and 1,258. Three passes with mismatched flipped pixels reached 1,232. The check reached 1,261 with 23 gained and 16 lost, compared with 31 gained and 27 lost for a fixed three passes. The different sample sites share an image with the search and do not provide independent ground truth.

In 87504 the neighbor search raised the donut count from three to four. A revised mask recovered the fifth. In 97778 two initial donuts led to five matches among 13. Four additional bowls in 96973 failed. Photo 43133 retained a person mask over 0.50 but lost the box match. These examples explain why the experimental path stays opt-in.

### Results across 4,932 photos

The audit uses 2,000 reduced RGB images and 2,932 with native inputs. A joint match requires separate one-to-one box and visible mask assignments to pair the same prediction with the same individual at IoU ≥ 0.50. The 33,078 targets exclude crowds. Earlier work inspected the reserved split, and errors on that split informed the current rejection checks. All counts are development measurements. Small changes at a threshold are uncertain.

| Path | Predictions | Direct hits | Saved JSON hits |
| --- | ---: | ---: | ---: |
| Earlier structural encoder | 3,228 | 1,799 | 1,785 |
| With new object searches | 3,252 | 1,820 | 1,806 |
| Optional neighbor search and verified contours | 3,277 | 1,840 | 1,829 |

The combined experiment gained 36 and lost 16 before rounding. After rounding it gained 38 and lost 15. On the original 35 photos it dropped from 44 to 43 direct hits. On the priority 35 it rose from four to seven. It cannot yet address most of the 26,385 misses where no prediction of the correct class is present. The 441 manually reviewed regions are separate, with 61 direct visible matches and 60 saved. Of 331 crowd annotations, 89 had some same-class overlap and five reached half coverage. None received individual credit.

The [grammar study](GRAMMAR_SEGMENTS.md) used a different scope of 1,090 development photos. One extra control gave the same boundary check three alternatives per object. Using the strongest-edge outline and both learned outputs produced 429 direct and 421 saved hits. Replacing the two grammar outputs with half and three-quarter steps to the strongest edge gave 432 and 423. The strongest edge alone with verification got 431 and 422. The check uses the reduced image and one third of the shorter bounding dimension as a scale. These controls provide no evidence that adding grammar proposals improves that verifier.

## New default searches and costs

* [Book spines](spines_shape.py) use persistent vertical seams and irregular spacing on a common support. The initial search found 12 new outlines on three development shelves, with ten matches. It also labeled eleven strips in two reserved photos. The new test requires cropped seams to end at the inferred base. It rejected those strips and retained the development outlines.
* [Bananas](hands_shape.py) use a peel-color proposal, pairs of bowed edges and persistence over several thresholds. Six new outlines matched. In 95744, 13 tiny targets still go unresolved. In 57138 a single noncrowd reference spans multiple fruit. Distinguishing individual objects from annotated groups remains a limitation.
* [Filled donuts](baking_shape.py) use bright centers, radial transitions and supporting neighbors. Powdered pastries require four mutually supported candidates after pruning. This eliminated spurious detections on clock panes. Dimming the two development examples to 85% removed all six proposals in the pilot.

Putting new contours in front gained 21 joint matches from 24 additions on 11 photos, with no losses. Placing them behind earlier claims gained 16. None of the 21 gains was in the reserved group. No new fitted parameters entered these three detectors. The earlier 35 priority photos changed by two between rounds. The old split remains recorded.

The full study reused previous measurements and scanned all 4,932 frames for the three additions. Fresh replay matched all three study modes on 80 photos including every changed case and both focus groups. The live Observer matched the complete audit JSON in nine of 15 checks, selected geometry in 13 and matched IDs in 13. It missed one banana in 98478 and one book in 99539. The live encoder and audit use different earlier scene paths. Both JavaScript compilation checks covered 4,932 records.

The final book and pastry scans took 26 and 64 wall seconds on two local workers. The fruit scan took three seconds on three workers. The initial segmentation controls took 70 seconds, the neighbor study 11 seconds and the verification rerun nine seconds. These shared-CPU timings include different amounts of scoring. No paid compute or external model was used. The evidence bundle contains scripts, split IDs, controls, alternative latents for 834 changed scenes and source hashes. Recomputing the audit requires the local COCO files and earlier caches. The runtime can process a new RGB image directly.
