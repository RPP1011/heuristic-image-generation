# When should a persistent edit disappear?

[Protocol and hashes](RETURN_PROTOCOL.md) · [Decisions and metrics](../run/motion_return.json) · [Leak analysis](../run/motion_return_checks.json) · [Reference position check](../run/motion_return_oracle.json) · [Replay](return_replay.py)

**A two-byte surface direction helps, but the tint still leaks.** On eight new uCO3D subjects the same 64 points can carry an edit around a turn. The renderer suppressed the tint in a hidden view and put it near the returning point in 59 of 181 transitions, up from 7 without the rule. The average success rate across subjects rose from 3.6% to 31.5%. The cost was a drop in visible hits from 85.8% to 81.0%.

![Visible hit, hidden suppression and consecutive success for each of eight subjects](return.png)

This is an optional visibility rule in the calibrated image editor. It changes only the edit. The underlying render, object geometry, sample membership and color increment are fixed. We tested a stationary scene observed by a moving camera. The new evidence concerns persistence of local color edits. It does not establish semantic part discovery, independent part motion or better unedited images.

## What the five bytes do

For the flowerpot, replay `8484686467`. The first three bytes address `!848468/64` in the [existing stereo representation](VIEW3D.md). The next two encode which way the surface appears to face. The cloud, cameras, 64-sample budget, tint command and diagnostic trace are separate. The edit remains tied to the same scene.

1. [Track](ORBIT.md) up to 29 points around a source click on the short grayscale video arc from frame 00 to 01. Store the estimated position once. Use its 64 nearest scene codes with deterministic ties.
2. [Estimate orientation](facing.py) from the observing camera directions, their relative support near the address, a plane fit to local stereo codes and the displacement away from their centroid. Add twice the position relative to the orbit center in radius units and half a reliability-weighted normal from the tracked points. That second fit requires at least five reliable samples. [Fold the unit direction onto an octahedron](sightline.py) and round to two signed bytes.
3. In a new camera, take the cosine between the stored direction and the ray from the address to the camera. [Estimate clear line of sight](blockers.py) from the depths of projected scene samples within six pixels. Votes depend on distance, confidence, agreement with the source ray and corroboration at similar depths. A nearer sample can block the edit. A lone noisy depth receives less weight.
4. Show the tint if `cosine + 0.30 × (2 × clear − 1) ≥ 0.04`. The score is a ranking, not a probability. The [renderer](locked.py) applies RGB5 increments (+20, −18, +6) to the selected samples when visible. When hidden it emits the exact base image. No point identities are discarded. The decision applies to the entire local edit, so it cannot express partial occlusion.

For the flowerpot in view 08 the cosine is −0.457 and the signed depth term before weighting is −0.888. The score of −0.724 removes a spurious peak RGB change of 248. In view 11 the score is +1.156 and the local change reaches 233. The [replay check](return_checks.py) recovered all 1,100 recorded decisions from quantized addresses, directions, scene codes and calibration. Replaying this flowerpot by code and by record produced identical PNG and JSON files.

## Held-out comparison

The prior 12 [orbit](ORBIT.md) videos became development data. We screened appearance, geometry and rule combinations there, choosing cutoffs using development visibility measurements. The [frozen procedure](RETURN_PROTOCOL.md) uses the next eight smallest remaining videos, excluding all 36 earlier sequence IDs and video hashes. No network or shared weights were trained. This is geometry-assisted inference using camera calibration. Camera annotations may reflect the entire recording.

Use eight 128² RGB source views and the calibrated 512² grayscale arc between the first two. Each of 36 clicks per subject is issued by an evaluation harness using a source-visible point from the segmented reference cloud. After the central click, prefer clicks far from those already selected. No future visibility filter is used. The editor receives pixel coordinates without reference depth, labels or target RGB. Of 1,152 possible projections into views 02, 05, 08 and 11, 1,100 were in frame. The [reference test](probes.py) counts 552 visible and 548 hidden. A point is hidden if it trails the closest reference depth in a rounded 3×3 neighborhood by at least 1.5% of the scene radius. This is approximate. Segmentation errors, sparse points and partly visible neighborhoods can disagree with the center label.

A **hit** needs a summed absolute RGB change of at least 8 within 8 pixels of the visible projection. **Quiet** requires less than 8 everywhere when hidden. **Balanced** averages hit and quiet rates. **Return** requires quiet followed by a hit on the first consecutive hidden-to-visible pair per click. Missing views break the sequence. AUROC ranks visible over hidden within a subject. All columns give each subject equal weight. Raw episode counts above weight each transition equally.

| Rule | AUROC | Visible hit | Hidden quiet | Balanced | Return |
|---|---:|---:|---:|---:|---:|
| Always apply | .500 | 85.8% | 2.8% | 44.3% | 3.6% |
| Original camera direction | .601 | 80.7% | 15.7% | 48.2% | 17.4% |
| Direction from orbit center | .738 | 83.7% | 15.1% | 49.4% | 15.4% |
| Original ray + 4× relative position | .746 | 80.8% | 20.7% | 50.8% | 24.8% |
| Stereo orientation | .742 | 78.9% | 32.4% | 55.6% | 30.0% |
| Full direction alone | .788 | 79.9% | 33.2% | 56.6% | 29.2% |
| Nearest depth in 3×3 | .648 | 28.9% | 87.1% | 58.0% | 25.4% |
| Weighted depth alone | .704 | 81.9% | 25.7% | 53.8% | 19.1% |
| Original ray + 4× relative position, with depth | .765 | 80.7% | 25.3% | 53.0% | 25.4% |
| **Full direction with depth** | **.794** | **81.0%** | **36.2%** | **58.6%** | **31.5%** |

**Both pilot gates passed.** The new rule opened on 93.0% of visible projections by subject average and retained 94.4% of the baseline hit rate. Strong hidden changes (peak ≥32) fell from 88.2% to 60.4%. Balanced performance improved by 14.3 percentage points [95% interval 8.0, 19.5] and return by 27.9 [12.5, 43.8]. The visible hit loss was 4.8 points [2.2, 7.6]. Among 313 stricter hidden cases with at least three reference samples ahead by more than 3% of radius, mean quiet rose from 3.3% to 54.0%.

AUROC gains over the original ray, weighted depth and the simpler direction with identical depth voting were .194 [.103, .272], .091 [.047, .144] and .029 [.004, .052]. Balanced performance improved against each. The return gain over the last control was uncertain at 6.1 points [−0.1, 12.0]. Adding depth to the full direction gave only .007 [−.004, .017] AUROC gain. Intervals resample eight paired subjects 10,000 times with seed 412. The sample is small, size-selected and without multiple-comparison correction. Do not scale up on these results.

## Why it still fails

The [episode audit](return_checks.py) counts the first failure in each pair. Of 181 pairs, 107 leaked in the hidden view. In another 10 cases even the original tint had insufficient signal near the returning point. The rule suppressed 5 otherwise detectable returns. The remaining 59 succeeded. The flowerpot passed 18 of 26 and the dustpan passed zero of 17.

* **The rule can overrule depth.** Since the depth contribution bottoms out at −0.30, a cosine of at least +0.34 always opens the gate. This guaranteed a leak in 58 of the 107 failures even with maximum obstruction. Only 7 of the 31 leaks with stricter reference support were in that group. Weak depth evidence and reference uncertainty also matter.
* **The renderer can miss a foreground surface.** For dustpan code `70836783a2` in view 05, 89 reference samples are substantially closer. The stereo depth vote is nearly neutral at −0.054. The cosine of +0.338 leaves the edit on at +0.322. Conversely, flashlight code `417d7d90b9` stays off in view 05 despite a reference-visible point and an ungated local peak of 256.
* **Placement alone has limited leverage here.** Separately, [substitute the quantized reference position](return_oracle.py), recompute the local stereo direction and radial term, and retain the original track normal. One of 288 addresses clips at the lattice boundary. Visibility AUROC rises from .794 to .818, but only 7 of the 107 original leaks switch off. This diagnostic uses evaluation geometry and measures decisions only. Changing the address changes the points a renderer would tint.

The next test should give corroborated foreground surfaces an independent veto and compare that with the same orientation rule at matched visible recall. Check the veto on partially visible neighborhoods before applying it to whole parts.

[Moving samples or hiding them](SHIELD.md) compares visibility rules and position corrections. On 15 new MOVi-E scenes, tracking reduced image error by 1.2% without adding codes. Sparse photo views yielded too few usable tracks.

## Reproduce

Use Python 3.12 and DejaVu Sans. Follow the [uCO3D terms](https://github.com/facebookresearch/uco3d) for the [pinned preview](https://huggingface.co/datasets/facebook/uco3d/tree/56f6662a6aada86f8da7a6087330ba46e7e48dd3). The chart uses the public measurements alone. Videos, clouds, scene codes and example photo renders stay in the local cache.

```bash
cd latent_programs
python -m pip install -r joints/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m motion.return_replay --chart
python -m unittest discover -s motion -t .
# Prepare the four prior source sets once if absent
python -m motion.real
python -m motion.probes
python -m motion.fresh
python -m motion.unseen
python -m motion.unseen --orbit
# New eight subjects
python -m motion.return_data
python -m motion.return_eval --confirm
python -m motion.return_checks
python -m motion.return_oracle
python -m motion.return_replay --gallery --scene 5 --code 8484686467
python -m motion.return_replay --scene 5 --query 0 --out cache/motion/return/pot
cmp cache/motion/return/{replay,pot}.png
cmp cache/motion/return/{replay,pot}.json
```

Omit `--confirm` to evaluate the fixed methods on the development videos. Use `--tint` with three signed RGB5 increments to change the action. The four gallery cases were chosen after scoring to show two successes and both kinds of failure. Downloading the eight additional videos and evaluation clouds used 874,271,594 archive bytes including headers within a 1.2 GB limit. Local CPU inference and evaluation incurred **$0 additional Runpod spend**.
