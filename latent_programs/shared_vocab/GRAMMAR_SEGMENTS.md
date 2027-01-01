# Learning which boundary to keep

An existing outline asks whether one side should move toward a nearby edge. The editor should still address the same object and its siblings. This [experimental pass](grammar_segments.py) changes existing vertices only. The default encoder remains unchanged.

## Adapting Cawl Inferior

In [RPP1011/cawl-inferior's rewrite learner](https://github.com/RPP1011/cawl-inferior/blob/main/src/rulelab/rewrite.py), `project` finds programs that can produce the demonstrated output from whole arguments. `Grammar` intersects programs across examples. Its reducer repeatedly chooses a compatible operation and substitutes its result.

Here each argument is a candidate boundary segment. The spatial grammar has two programs, keep the inner argument or keep the outer one. We programmed the candidate generator, allowable operations and feature tests. Which combinations of tests justify a production, its winning argument and its support come from examples. This first experiment restricts the language to projections. It cannot yet build new composite parts by concatenation or repetition.

* Generate five parallel paths around each eligible side. Each step is 6.5% of the shorter dimension of the outline, clipped to 0.9–3 pixels. Ignore small objects, short segments and paths crossing the frame. Measure nine sites per segment.
* Quantize five differences between the inner and outer paths. The differences measure contrast, persistence, contrast relative to adjacent parallel edges, polarity consistency and variation along the edge. Each uses bins 0–4 around neutral bin 2. The learner sees no identifier for the initial path.
* Compare each training side against four displaced alternatives. The existing automatic outline acts as a noisy demonstration. A production requires a unique winning expression supported by at least three distinct photos. The strict variant intersects every observation. The relaxed variant requires agreement across at least 70% of photos containing that pattern, retaining the within-photo intersection.
* On a new photograph, start at the predicted segment. Choose the best supported applicable production, favoring closer paths on ties. Reuse its winning path in the next competition. Stop after at most four reductions or when no rule applies. Reconcile shared corners with a regularized two-dimensional linear solve. Check orientation, area and edge lengths. Children, labels and ordering stay fixed.

In photo 87504 the production `inner (3,4,1,2,3) outer → inner` had three supporting training photos. The upper-right donut's ninth side chose path 0 over the original path 2, then retained 0 against 1 and 4. Its box IoU went from 0.5223 to 0.5410. Visible mask IoU barely cleared the threshold at 0.5014. The previous false person remains. The evidence bundle includes the two overlays in `example.jpg`.

## Comparison on development photos

Starting with the [Avenue](AVENUE.md) automatic rows, use every third development photo starting at index zero for the test and the rest for learning. This gives 2,180 learning and 1,090 disjoint test photos. Earlier work has seen this dataset. The 70% variant was added after seeing the strict result. No reserved photos entered this experiment. COCO boxes and masks entered scoring after all revisions were computed. Earlier detection errors can enter the demonstrations.

All methods use the same 722 scored predictions against 7,187 individual objects. A hit needs one prediction assigned to the same object at both box and visible-mask IoU ≥ 0.50. The edge control selects the strongest local gradient with a small distance penalty on the same five paths. The reversal controls exchange the two possible emissions while keeping the learned predicates.

| Method | Photos changed | Direct hits | Gained / lost | Saved hits | Gained / lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 0 | 425 | 0 / 0 | 421 | 0 / 0 |
| Strongest edge | 690 | 433 | 11 / 3 | 424 | 10 / 7 |
| Strict | 35 | 426 | 1 / 0 | 422 | 1 / 0 |
| Strict reversed | 129 | 425 | 0 / 0 | 421 | 0 / 0 |
| 70% agreement | 513 | 427 | 5 / 3 | 427 | 8 / 2 |
| 70% reversed | 652 | 414 | 4 / 15 | 409 | 6 / 18 |

The simple edge control won before rounding. After integer replay, 70% agreement had three more hits than the edge control. A paired bootstrap over photos with 20,000 draws gave a 95% interval of −3 to +8 direct hits and 0 to +12 saved hits for 70% agreement relative to unchanged. The small net gain is uncertain. An independent test would be needed to justify enabling this path.

The run produced 76,524 demonstrations and 999 distinct predicates. Strict intersection retained 76 rules (8,524 JSON bytes), and 70% agreement retained 350 (39,438 bytes). Both include support counts. No image samples are stored. One local CPU ran learning and both sets of controls including scoring in about 29 seconds. The diagnostic files under `cache/grammar_segments` include `study.py`, `inspect_case.py`, `uncertainty.py`, both rule tables, metrics and interval estimates. From `latent_programs`, the scripts require the local Avenue caches, project dependencies and `PYTHONPATH=.:cache/avenue`. The tests use synthetic boundaries alone.

```sh
python3 -B -m unittest shared_vocab.test_grammar_segments
```
