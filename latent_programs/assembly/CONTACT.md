# Do explicit attachment checks improve generation?

Protocol frozen after a 12-branch smoke test and before producing the confirmatory draws. Use only the previous [weights](../run/assembly.npz). No fitting, input image, exemplar layers or per-object geometry rules. All methods use the same decoder and 20 bytes per object.

1. Sample a random order of the 32 slots. Generate a common first 16 choices by the [context sampler](SAMPLING.md). Sample 64 independent completions in that order under the same conditional distribution. Retain the first eight distinct codes at exactly five mismatched slots from the nearest training code. Skip prefixes with fewer than eight. Keep the first 128 eligible prefixes from seed 39045. This intentionally limits conclusions to prefixes with several plausible alternatives at this distance. Check the number of different slots after collapsing identical density options as well.
2. **Context draw** keeps the first eligible completion. **Closest field** minimizes squared density-field distance to any training encoding. **Boundary match** minimizes the squared jumps across region faces divided by the sum of squared values on both sides. **Attachment** minimizes disconnected fourth-power mass as a fraction of active mass. Average over density thresholds .12, .22 and .32 with 18-neighbor voxel connectivity. Break ties by first appearance. This checks attachment in the complete volume using a fixed rule. It does not teach a concept like leg or wheel.
3. Independently measure disconnected foreground fractions in the 128² projections from three oblique cameras (eight-neighbor pixels), and disconnected point fractions in 3D (distance at most .12). Score 2,048 sampled points per object after decoding. Count the fraction outside the largest component. Check area, unique outputs, nearest training field distance and proximity to a fresh set of 128 objects (eligible test0 ranks 129–256 after the [original exclusions](PROTOCOL.md)). Average silhouette IoU across cameras **before** maximizing over candidate identities. Measure in both directions. This is a diagnostic of common shape coverage, with no true correspondence.
4. To retain attachment as an optional generation rule, require ≥20% relative reductions in mean pixel and point fragmentation against the context draw, with both 95% paired lower bounds positive (10,000 bootstrap samples of prefixes, seed 914). Require ≥95% retained mean foreground area and ≥90% retained mean distance to training fields. Neither direction of held-out proximity may drop by more than .01. For a comparative win, additionally require positive lower bounds on both fragmentation gains over both alternative selectors. Report every comparison. No paid scaling based on this diagnostic alone.

## Result

**Keep the attachment check as an option.** It reduced disconnected foreground pixels by 22% and disconnected points by 40% relative to the context draw. These are small absolute changes. Nothing here establishes realism or identifies which part should be attached.

| Completion | Disconnected pixels ↓ | Disconnected points ↓ | Frame occupied | Nearest field SSE | Draw → test IoU | Test → draw IoU |
|---|---:|---:|---:|---:|---:|---:|
| Context draw | 2.159% | 2.304% | 6.42% | 127.3 | .604 | .591 |
| Closest field | 2.199% | 2.027% | 6.26% | 100.4 | .604 | .595 |
| Boundary match | 2.019% | 1.943% | 6.36% | 114.5 | .610 | .598 |
| Attachment | **1.679%** | **1.391%** | 6.62% | 134.0 | .612 | .592 |

All prespecified checks passed. The paired reduction against context was 0.481 percentage points in 2D [0.134, 0.867] and 0.914 points in 3D [0.516, 1.373]. Positive lower bounds also held against closest field and boundary match on both measures. The first completion beat attachment on 37 of 128 image comparisons, tied on 36 and lost on 55. Median improvement was zero. The fraction with more than 5% detached 3D points fell from 19/128 to 7/128. A secondary benefit is limiting severe failures.

The pilot took 444 prefixes to obtain 128 qualifying draws. Each method had 128 distinct outputs and every output differed from all training encodings by at least five slots even after accounting for identical options. Same slot distance does not guarantee equal visual novelty. Nearest field SSE is measured before the fourth power and rendering. The reverse coverage column indexes the fresh identities, independently of the draw rows. Values in opposite directions do not imply correspondence. The first seven matches show the limitation of ranking existing candidates. The dangling structure in row 1 persists even in the winner, and a plausible connection in 3D can break in the rendered image.

![Four selection rules at fixed code distance](contact.png)

## Draw and inspect

From `latent_programs` with the [same dependencies](README.md), no input dataset is needed to generate or to replay a draw. The frozen [weights](../run/assembly.npz) are unchanged. These inference and evaluation experiments ran locally with **$0 incremental Runpod cost**.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m assembly.replay --attached 39045 --piece 2 --shift 0 6 0 --out cache/assembly/moved
python -m assembly.contact --confirm
python -m assembly.contact_sheet
python -m assembly.edit_sheet
# The following evaluation requires the reference data
python -m assembly.fetch
python -m assembly.contact_eval
```

See [candidate traces](../run/assembly_contact.json), [scores and gates](../run/assembly_contact_scores.json), [selector](contact.py) and [independent fragmentation metrics](coherence.py). The first command saves three views plus the eight candidates, their scores, decision order, group intervals and edit parameters in JSON. The seed reproduces the first accepted prefix. Sampling has a 50-attempt bound for one object. A winning code is sufficient for replay without the search.

The demonstration below uses draw 6, chosen because a chair-like shape is recognizable. The 839 orange points were selected once by the [adaptive upright cut](REPLICATION.md), then translated together by eight steps of 1/32. The other 1,209 points stayed put. This displacement is manually specified and deliberately reveals the selected group. The lower geometry still has an isolated fragment. Each command is additional to the 20-byte object. Positions outside the canonical cube are rejected.

```bash
python -m assembly.replay --hex 82c1e65413000006e800bdc00b00009ec0005b20 --piece 2 --shift 8 0 0
```

![One generated program with a group translated across views](move.png)
