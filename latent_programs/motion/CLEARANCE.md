# Can an edit disappear and come back?

[Photo and transfer protocol](CLEARANCE_PROTOCOL.md) · [Scores and decisions](../run/motion_clearance.json) · [Reference audit](../run/motion_clearance_checks.json) · [Interactive replay source](clearance_replay.py)

**The new rule helped on real photo orbits and failed in simulated clutter.** Across 36 uCO3D subjects it completed 212 of 397 hide-and-return events, up from 165 with the old visibility rule on the same tracked scene. Visible hits fell from 88.3% to 85.7%, exceeding the planned two-point loss limit. The simpler absolute mass control also ranked hidden points slightly better at matched recall. Keep the experimental rules optional. Neither static rule handled any of 27 MOVi-E returns. A [second test](#eight-observations-of-a-click) isolated what temporal evidence can add.

![Change in hidden rejection, visible hits and returns](clearance.png)

## What the decoder reads

The [tracked photo scene](INTERVAL.md) stores 16,384 six-byte points with fixed identities. A source click compiles into three position bytes and two direction bytes. The same 64 IDs carry the tint across every query. The [decision](clearance.py) uses only these five bytes, the scene codes and camera calibration. It adds no per-view state. The editor keeps the shared [renderer](locked.py) and RGB5 increment (+20, −18, +6).

* Start with the [old score](RETURN.md) from surface direction and projected depth evidence.
* Count material along the segment from the address to the camera. Each point votes a Gaussian of perpendicular distance with width four lattice steps. Ignore the first 1.9 axial steps near the address and ramp to full weight over three steps. Nothing past the camera votes. Call the mass in the source camera M₀ and in the query camera M₁.
* The combined score adds twice the address distance from the orbit center in radius units and 0.6 × log((1 + M₀) / (1 + M₁)). The first camera is known to see the click. A larger mass on the new ray is evidence of an obstruction. The rule shows the edit at .32 or higher. The distance term favors points far from a single object center. That assumption can break in a scene with several objects.

**Trace example.** For the teddy bear in `orbit_10`, address `8269617683` selects the same 64 IDs at each camera. At frame 1217, the old score is .31 and would show the edit. Ray mass rises from 28.30 to 179.26, cutting the combined score to −.18. The tint disappears. At frame 1679 mass is 31.97, the score is 1.72 and the edit returns with a local peak of 168. Replaying by click index and by code produced identical PNGs and JSON. The same address is specific to this subject. The renders still lose fur texture and object boundaries.

## Evaluation

The eight return clips provided development data. The 36 test subjects appeared in earlier experiments. The [144 physical query frames](clearance_data.py) were newly sampled inside gaps between the previous held-out frames and the original tests. No target image entered tracking, point selection or scoring by the decoder. Each of 648 source-visible clicks comes from a separate reference harness. The [MOVi-E adapter](occlusion_movi.py) selects static interiors with a bound on pose drift. The editor gets RGB, 2D clicks and cameras. Segmentation, poses, object labels and ground-truth depth are evaluation-only. Both methods rely on calibration.

The harness scores 1,241 visible and 1,292 hidden photo projections. A visible hit needs at least eight summed RGB levels of absolute change within eight pixels. A quiet hidden view requires less than eight everywhere. Success requires quiet followed by a hit for the first consecutive hidden-to-visible pair per command. A gate can open and still fail to produce a hit. Rates average eligible subjects equally. Return counts pool events. The rank diagnostic compares hidden rejection at 93% visible recall within each eligible subject by interpolating through threshold ties. Intervals use 10,000 paired whole-subject bootstrap draws, seed 412, without multiplicity correction.

| Photo rule | Hidden rejection at 93% recall | Visible hit | Hidden quiet | Balanced | Returns / 397 |
|---|---:|---:|---:|---:|---:|
| Original stereo, nearest, previous gate | 47.5% | 87.0% | 40.4% | 63.7% | 153 |
| Original stereo, nearest, combined | 53.6% | 84.8% | 53.7% | 69.3% | 198 |
| Tracked, always show | 7.0% | 92.5% | 3.9% | 48.2% | 6 |
| Tracked, previous gate | 50.5% | 88.3% | 40.8% | 64.5% | 165 |
| Tracked, previous at .14 | 50.5% | 86.5% | 47.5% | 67.0% | 188 |
| Tracked, add radius only | 54.2% | 87.4% | 50.1% | 68.7% | 191 |
| Tracked, absolute mass and radius | 57.3% | 87.0% | 54.2% | 70.6% | 197 |
| Tracked, relative mass only | 55.3% | 87.0% | 49.9% | 68.4% | 199 |
| Tracked, combined | 56.4% | 85.7% | 57.2% | 71.5% | 212 |

The tracked rows use compact selection. Changing just the gate from previous to combined raised matched rejection by 5.95 percentage points [2.11, 9.59], balanced accuracy by 6.94 [5.54, 8.34] and per-subject return rate by 11.17 [6.99, 15.58]. The visible hit change was −2.57 [−4.23, −1.06]. At matched recall, the difference against radius alone was +2.29 [−1.12, 5.74] and against absolute mass −.80 [−5.04, 3.33]. The evidence does not isolate a benefit from source normalization. Returns rose from 100 to 138 of 267 on the first 24 subjects and from 65 to 74 of 130 on the other 12. With the combined gate fixed, changing the scene and selection raised the per-subject return rate by 3.19 points [−.12, 6.40]. Before edits, tracking and confidence refresh improved MAE from 24.47 to 24.14 and SSIM from .5842 to .5955.

**Reference sensitivity.** On a book, the reference called a spot hidden that looks visible in the image. The largest nearby depth gap was .0282 scene radii. The primary [test](probes.py) only requires one reference point at least .015 radii closer in a rounded 3 × 3 neighborhood. A [post hoc check](clearance_checks.py) removes ambiguous hidden projections and keeps all visible ones. Requiring three samples more than .03 radii closer leaves 804 hidden projections. Successful returns rise from 151 to 182 of 259. The per-subject change is +11.16 points [6.64, 15.87] across 35 eligible subjects. This is sensitivity analysis on the same approximate geometry.

**Transfer failed.** MOVi-E shard 8 supplied 15 scenes and 256 clicks with 862 visible and 66 hidden projections. Eleven scenes had both states. Matched rejection fell from 12.0% to 5.1% on tracked scenes. Neither fixed rule kept any of the 45 nearer-surface projections quiet, including the 18 with moving blockers. Both missed every return. Image error still improved from 10.59 to 10.47. A sharper static representation alone does not resolve transient occlusion.

## Eight observations of a click

[Follow-up protocol](APPEARANCE_PROTOCOL.md) · [Program bytes and scores](../run/motion_appearance.json) · [Visibility histories](../run/motion_appearance_checks.json)

Use shard 8 as development data after the failure. Test on 31 separate, previously studied scenes from shards 6 and 7. Reuse the exact [original stereo edits](SHIELD.md) and before/after measurements. This isolates the decision to display each tint. These scenes contain 1,941 visible and 209 hidden projections. The two MOVi-E experiments have different scene sets.

The [compiler](appearance.py) projects the source click at the estimated depth into each of eight source views. It searches shifts up to two pixels in each direction, minimizing 3 × 3 patch RGB error plus six levels per pixel of displacement. Store the rounded mismatch per time in **eight extra bytes per edit**. The program reads only those bytes and timestamps for visibility. The other byte arrays in the report are comparison methods. Linear interpolation uses the observations on either side. After the final observation the value stays fixed. This is interpolation with access to later sources for interior queries. It is unsuitable as a claim of future motion prediction.

| Visibility rule | Matched rejection | Visible hit | Hidden quiet | Balanced | Returns / 41 |
|---|---:|---:|---:|---:|---:|
| Original | 9.9% | 95.2% | 2.8% | 48.6% | 1 |
| Mean mismatch | 17.6% | 80.1% | 41.8% | 59.4% | 0 |
| Nearest time | 24.4% | 84.6% | 39.3% | 61.2% | 5 |
| Linear, rotate bytes by four positions | 7.8% | 85.1% | 8.0% | 45.3% | 1 |
| Linear without local search | 21.6% | 85.1% | 33.9% | 58.5% | 5 |
| Linear, cutoff 25 | 29.0% | 85.9% | 44.4% | 64.1% | 5 |
| Linear, cutoff 35 | 29.0% | 89.8% | 29.6% | 58.8% | 3 |

The primary cutoff 35 gained 19.0 points [1.8, 36.8] in matched rejection over the original and 21.2 [5.5, 37.5] over rotating the same bytes. Balanced performance rose by 10.1 [5.0, 15.9]. The loss of 5.4 visible hit points exceeded the planned five-point limit. All three successes came from scene 6_00. Of 181 nearer-surface projections, 122 were quiet, including 15 of 38 moving-blocker projections. Two scenes alone supplied 68 of those 122 successes. The mean per-scene hidden quiet rate is much lower than the pooled nearer-surface rate. We did not expand the test to a new shard.

![All 41 episodes with frame-level visibility and mismatches](appearance.png)

[Simulator audit](appearance_checks.py) using ground truth only after scoring. Both surrounding observations showed the point as visible for 12 of 41 hidden queries. The obstruction was absent at both observations. One neighbor was hidden for 15 events, and both were hidden for 14. Even in that last group the rule only completed two returns. Overall, 31 tints leaked in the hidden view and seven stayed suppressed upon return. A useful next test is to track the moving blocker independently and compare its predicted overlap with the fixed address against the photometric check.

For click 10 in scene 6_00, the eight bytes are `0, 63, 53, 12, 12, 11, 16, 13`. Frame 5 scores 58 and hides the tint. Frame 11 scores 12 and restores it. Frame 23 inherits 13 and leaks the tint on a hidden projection. The same example shows the underlying static renderer blurring moving objects.

## Reproduce

From `latent_programs`, complete the [interval evaluation](INTERVAL.md#reproduce) and [shield evaluation](SHIELD.md) to populate the local caches. Charts use only published traces. The interactive page switches between previously rendered before/after images, and the Python command renders arbitrary five-byte addresses from the saved scene. Source-derived examples stay local.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
grep '^    ' motion/CLEARANCE_PROTOCOL.md motion/APPEARANCE_PROTOCOL.md -h | sha256sum -c -
python -m motion.clearance_data
python -m motion.clearance_eval photo
python -m motion.clearance_eval movi
python -m motion.clearance_report
python -m motion.clearance_checks
python -m motion.clearance_replay --chart --gallery
python -m motion.clearance_replay --scene orbit_10 --query 0
python -m motion.clearance_replay --scene orbit_10 --code 8269617683 --out cache/motion/clearance/bycode
diff -rq cache/motion/clearance/{replay,bycode}
python -m motion.appearance_eval
python -m motion.appearance_checks
python -m motion.appearance_replay --chart --scene 6_00 --query 10
python -m unittest discover -s motion -t .
python -m unittest discover -s stills -t .
python -m unittest transfer_pose.test_video
```

Open `cache/motion/clearance/inspect.html` offline. The seven examples include a central and a strongly supported gain, an ambiguous reference, losses and failures. Changing the cutoff there is exploratory. The simulation replay is `cache/motion/shield/6_00_10_appearance.png`. The run used cached source data and parallel CPU inference. **No training, no new Runpod spend and no benchmark reruns.**

[Follow-up with moving points](CROSSING.md) tests whether local motion predicts blockers, improves held-out images and keeps edits on the same object.
