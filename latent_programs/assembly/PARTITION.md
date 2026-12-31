# Recut the decoded shape for an edit

## Decision recorded after validation and before rescoring the previous 128 cases

Keep the learned 20-byte programs, decoder, canonical axes and 2,048 sampled points fixed. Use the exact hex codes and HDF5 row IDs already recorded in [validation](../run/assembly_val.json) and [test](../run/assembly_test.json). Recompute the original four-group selection and require agreement within 1e−10 per identity. No new examples, fitting, category inputs or additional per-shape code bits. Reference segments enter only [click evaluation](EDITS.md) and validation selection.

Build a directed Euclidean 12-nearest-neighbor graph. The distance scale s is the median distance to neighbor 12. Each directed edge of length d contributes exp(−d²/(2s²)). Repeatedly bisect the largest point group. Keep edges whose two ends remain in that group. Sweep thresholds between distinct projected coordinates with at least 16% of the group's points on each side. Minimize (1 + crossing weight) × (1/left count + 1/right count). This favors weak connections without detaching tiny fragments. Split at the midpoint of the current index list if no threshold is admissible.

The 24 validation identities chose among twelve combinations by mean click IoU. Axis searches x,y,z. Fold adds absolute horizontal offsets from the middle of the 1st and 99th percentiles along x and z and distance from their vertical axis. Upright multiplies the y cost in Fold by .55. Height allows y thresholds only.

| Validation | Two groups | Three | Four |
|---|---:|---:|---:|
| Axis | .464 | .417 | .395 |
| Fold | .464 | .417 | .394 |
| Upright | .470 | .459 | .444 |
| Height | .531 | **.542** | .510 |

Freeze **Height with three groups**. Its validation score was .542 against .437 with the same number of predicted points selected by distance and .427 for the original four-group tree. The upright direction is supplied. The rule can select disconnected pieces together when they occupy similar heights.

**Screening gate.** Require an improvement of at least .03 mean click IoU and a positive lower paired 95% bootstrap endpoint over *each* of the original four-group tree and the equally sized nearest-point selection. Resample identities 10,000 times with seed 441. Credit the adaptive cut beyond the vertical prior only if the lower endpoint is also positive over three equal-count height bands. Also report a three-group version of the original tree (split the larger first-level child), and a four-group height cut. These are exploratory comparisons on identities already used for earlier tests. Fresh replication would be needed.

## Results on the reused cohort

**The cut passed both screening comparisons.** The selected groups covered 72.9% of the intended segment on average. Of the recolored reference points, 24.9% lay outside it. The equal-budget neighborhood covered 65.5% with 32.5% spill. All methods operate on the same frozen geometry.

| Selection | Mean click IoU | Three-band advantage | Paired 95% interval | Identities won / 128 |
|---|---:|---:|---:|---:|
| Three adaptive height bands | .5527 | — | — | — |
| Original four-group tree | .4470 | +.1057 | [.0752, .1368] | 88 |
| Nearest points, matched count per click | .4661 | +.0866 | [.0596, .1146] | 86 |
| Original tree cut to three | .5007 | +.0520 | [.0267, .0772] | 83 |
| Three equal-count height bands | .5122 | +.0405 | [.0142, .0674] | 77 |

Using four adaptive height bands scored .5126, up .0657 [.0385, .0930] over the original tree at the same group count. The three-band rule edited 36.8% of decoded points on average, very close to 37.0% for the three-group tree and above 29.5% for the original tree. Number of groups and canonical orientation both matter. Only the nearest-point comparison matches the exact budget on each click. Equal-count bands test a simple vertical prior, while adaptive bands also change the amount selected. These results do not isolate graph connectivity from every other adaptive placement rule.

Two extremes illustrate the tradeoff. Identity 7 improved from .171 to .626 IoU over the original tree, with no transferred spill. Identity 73 fell from .519 to .239, with half the selected reference points outside the intended segment. These examples were chosen after scoring. [All trials and comparisons](../run/assembly_partition.json) include the answer-assisted best union, .6750 on average for the three-band cut.

The method assumes a common upright frame. It cannot separate side-by-side structures at the same height. The result supports a useful geometric grouping for clicking on these shapes. It says little about object semantics or the plausibility of newly generated geometry.

## Use and reproduce

Once a program has been decoded, the cut needs only NumPy and SciPy. Point IDs 0, 1 and 2 run from low to high along the canonical y axis for ordinary, nondegenerate inputs. Compute the selection once and reuse the same mask across camera views.

```python
from assembly.partition import partition
from assembly.program import points
from assembly.render import view

xyz, _ = points(model.decode(code))
groups = partition(xyz)
paint = groups == groups[clicked_index]
images = [view(xyz, camera, paint)[0] for camera in range(3)]
```

Run from `latent_programs/` with the [assembly dependencies](requirements.txt), frozen weights, prior JSON traces, and the same validation and test HDF5 files as the [original experiment](README.md). These commands require no training or paid jobs. The first evaluation writes validation metrics to `cache/assembly/partition_val.json`. The second checks the winner and writes the final JSON report.

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest assembly.test_partition
python -m assembly.partition
python -m assembly.partition --confirm
```
