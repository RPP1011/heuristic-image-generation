# Can a pose move to another mechanism?

This exploratory test follows inspection of the earlier robot fits. Use KUKA and A1 as sources. Read the 11 observed poses from their six-view RGB records. Send each sequence to each of the six other calibrated robots. Use no target clip for inference. Pair controls by (number of ancestors, number of descendants) in the fitted parent graph. Refuse ambiguous matches. Set an unmatched target to zero and discard unmatched source inputs. Compare copying the same byte positions, ranking by size of the raw motion masks, replacing target transforms with source transforms after structural alignment, and staying at rest. Keep target surfaces and masks identical.

The simulation defines a normalized correspondence by the original control list order before anonymization, preserving the first three controls when switching family. This means equal fractions of each mechanism's own range. An arm and a leg are both three-joint chains by construction. This artificial cross-family test has no physical or semantic claim about what an arm action means on a leg. It tests the bookkeeping of positions in a chain. Compare 3D error over target points on all controllable links and control error over all 11 steps. Score RGB error and silhouette on three new views of frames 0, 5 and 10. Average within pair, then within family condition. The assets, topologies and chosen movements are familiar. Report individual results and failures.

## Results

| Rule | Same family mm ↓ | Same family RGB ↓ | Same family IoU ↑ | Across families mm ↓ | Across families RGB ↓ | Across families IoU ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Rest | 72.9 | 26.49 | .675 | 55.7 | 22.00 | .727 |
| Copy byte positions | 22.7 | 17.52 | .794 | 33.7 | 21.47 | .768 |
| Rank by raw mask size | 15.3 | 12.93 | .864 | 43.7 | 24.07 | .726 |
| Match roles and copy source transforms | 79.5 | 22.98 | .711 | 169.8 | 24.81 | .659 |
| Match roles and keep target transforms | **7.2** | **10.30** | **.899** | **8.2** | **11.37** | **.881** |

On the six same-family pairs, matching tree roles reduced point error versus copying slots on every pair. It tied area ranking on three. The largest gain over area ranking came on A1 to Vision 60, from 29.3 to 6.0 mm. Literal copying of rigid transforms often did worse than staying still. One exception was A1 to Mini Cheetah, where it gave 8.2 mm versus 9.2 with the target's transforms. For KUKA to xArm, send source B, A and C to target A, B and C. This gave 5.9 mm, versus 27.0 for direct slot copying and 173.8 for literal transforms.

**What transfers is a time sequence of fractions at corresponding positions in a chain.** The structural matching rule is written by hand. Topology and byte values are inferred. All targets have individual calibrations and the same deliberately chosen chain structure. Repeated indistinguishable branches would leave controls unmatched. Cross-family results reflect an imposed convention, with no test of equal end-effector position, force, function or intent. The same two source trajectories appear in all twelve pairs. These are descriptive results on reused mechanisms.

[Pairwise measurements and mappings](../run/pose_retarget.json) · [Matching](retarget.py) · [Reference generator](retarget_truth.py) · [Evaluation](retarget_score.py) · [Household objects](HOUSEHOLD.md)

After [calibration and fresh capture](README.md#reproduce), run the two evaluation modules.

```bash
cache/rigvenv/bin/python -m transfer_pose.retarget_truth
OPENBLAS_NUM_THREADS=1 python -m transfer_pose.retarget_score
```
