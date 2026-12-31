# Should a closer surface veto an edit?

[Plan and frozen files](SHIELD_PROTOCOL.md) · [55 scenes and decision traces](../run/motion_shield.json) · [Depth audit](../run/motion_shield_depth.json) · [Position audit](../run/motion_shield_position.json) · [Track corrections](../run/motion_refine.json)

**Keep the [previous renderer](RETURN.md). Work on placing samples before changing visibility weights.** In 220 withheld views the new per-point rule worsened whole-image error on both datasets. An independent foreground veto also failed at matched visibility recall. In a separate diagnosis, using measured depths to relocate the existing color samples improved 28 of 31 MOVi-E scenes. Discarding most of the weight behind measured surfaces hurt all 31. The source depth result uses simulator information and is unavailable to the RGB editor.

![Paired differences for point suppression and edit gates in both datasets](shield.png)

## What was tested

The eight [return subjects](RETURN.md) provided development data. On those scenes, the point rule lowered RGB error from 25.87 to 25.53 and raised SSIM from .5055 to .5106. Development comparisons covered several exponents, interpolation widths, veto strengths, orientation and position terms. We froze the [rules](shield.py) before these tests. No shared weights changed.

* **uCO3D.** Use [four new frames](shield_data.py) in each of the 24 earlier real, fresh and unseen sequences. The videos have appeared in other experiments. These 24 subjects were disjoint from the eight used to develop the revisions. Choose the annotated time closest to halfway from the preceding source to each old test view and check the new frame lies strictly between them. Keep the same eight source views and the short track interval for placing edits. The evaluation harness issues 18 clicks per subject from the source-visible segmented cloud. Among 1,707 in-frame projections, 874 passed the [reference visibility check](probes.py). Approximate camera calibration and sparse reference points can give incorrect labels.
* **MOVi-E.** Use all 31 new scenes in official test shards 6 and 7. The [adapter](occlusion_movi.py) was checked on shard 0. Eight source frames and frames 0–3 for click tracking supply RGB observations. The 512² grayscale tracking inputs are upsampled from 128². Hold out frames 5, 11, 17 and 23. Select source clicks on interiors of static objects with a half-pixel bound on pose drift, covering instances before filling additional clicks by separation. This defines a retrospective evaluation subset. The editor receives only 2D clicks, calibrated cameras and source images. Reference depth, poses, instance IDs and dynamic flags stay in the evaluation harness. A projection must match the same instance and agree with radial depth within 2%. Among 2,150 in-frame projections of 558 clicks across 164 scene-local instances, 1,941 pass. Of the other 209, 181 have a closer surface, including 38 with a moving blocker. The remaining 28 are ambiguous.
* **Comparisons.** Keep the same six-byte stereo codes and the [five-byte command](sightline.py) selecting 64 fixed codes per click. The gate opens when the original score reaches .04. The [independent veto](veto.py) accumulates evidence by source camera in overlapping depth bands. A layer needs support from distinct cameras. The revised score is the lower of the original and twice (.90 − obstruction), with a development cutoff of −.046. Lowering the base cutoff compensates for the extra veto. The exploratory radius rule adds the distance from the orbit center in scene-radius units to the original score and uses .31. It needs no extra stored bytes.
* **Rendering.** The [per-point test](partial.py) compares a projected code with at most 32 nearby samples within six pixels, omitting self votes. Weights reflect confidence, viewing direction, image distance, support from adjacent depths and a ramp one to five lattice steps ahead. Multiply each final sample weight by the fourth power of the estimated clear fraction. Recompute both color and normalization in the [shared renderer](locked.py), including its bilateral guide. The edit still uses the original gate. Depth controls multiply weights by exp(k × (1 − axial depth / radius)) for k = 2 or 4. The scramble permutes per-point gains. The three controls match the candidate's total projected weight. The original baseline is unchanged.

## Images before edits

Mean absolute error (MAE) uses RGB byte levels. Luminance SSIM measures local structure. The [scoring code](shield_report.py) averages the four views within each scene and weights scenes equally. All intervals use 10,000 paired scene bootstrap samples, seed 412, without correction for multiple comparisons.

| Method | uCO3D MAE ↓ | SSIM ↑ | MOVi-E MAE ↓ | SSIM ↑ |
|---|---:|---:|---:|---:|
| Previous | 21.612 | .6430 | 14.271 | .6150 |
| Near depth ×2 | 21.918 | .6443 | 14.292 | .6147 |
| Near depth ×4 | 22.238 | .6414 | 14.322 | .6138 |
| Shuffled weights | 22.037 | .6361 | 14.339 | .6132 |
| Per point | 22.214 | .6346 | 14.468 | .6108 |

Error increased in 20/24 photo subjects by a mean .601 [95% interval .375, .824] and 25/31 simulated scenes by .197 [.111, .316]. SSIM fell by .0084 [.0056, .0112] and .0042 [.0029, .0055]. The candidate also lost to the weaker near-depth control in both sets. It failed the image gate.

## Fixed edits

At **93% visible recall within each scene**, hidden rejection changed from 50.28% to 49.44% on photos with the camera veto, a difference of −.84 percentage points [−2.21, .29]. In 25 simulated scenes with both states it changed from 9.95% to 11.01% [+0.00, +2.41 points for the difference]. Only three improved. Neither lower bound was strictly positive. This ROC diagnostic interpolates through threshold ties and uses truth only at scoring time.

Below are actual fixed-cutoff renders. A visible hit needs at least 8 summed RGB levels of change within eight pixels. A hidden edit is quiet when the maximum change anywhere stays below 8. Return requires both quiet and a subsequent hit for the first consecutive hidden-to-visible pair per address. Return counts pool events. Rate columns average eligible scenes separately, including 31 with visible points and 25 with hidden points on MOVi-E. Balanced performance averages the two rates within scenes that have both states.

| Rule | Photo hit | Quiet | Return / 253 | MOVi-E hit | Quiet | Return / 41 |
|---|---:|---:|---:|---:|---:|---:|
| Always on | 93.8% | 2.2% | 2 | 97.0% | 0% | 0 |
| Previous | 90.2% | 33.4% | 82 | 95.2% | 2.8% | 1 |
| Camera veto | 90.8% | 29.1% | 72 | 95.6% | 1.6% | 0 |
| Per point | 91.3% | 34.1% | 81 | 95.3% | 3.1% | 1 |
| Radius, exploratory | 89.3% | 37.1% | 94 | 96.6% | .5% | 0 |

Per-point rendering passed the photo edit gate narrowly, gaining .87 balanced percentage points [.14, 1.72] with seven subjects improving. It failed the MOVi-E edit gate and both image gates. The exploratory radius adjustment gained 1.39 balanced points [.42, 2.32] on photos and lost .40 [−1.44, .41] in simulation. A distance to the orbit center can describe an isolated object better than multiple unrelated objects at different depths. This hypothesis remains unverified. The camera veto reduced photo balanced performance by 1.87 points.

The previous and per-point rules each kept just **5/38 moving-blocker projections** quiet. One scene contributed 20 of these projections. Of 181 nearer-surface cases, only 10 and 13 were quiet respectively. The five-byte rule ranks visibility with mean AUROC .826 on photos and .527 on MOVi-E. The weak simulation result limits any claim of transferable occlusion prediction. This representation assumes a fixed scene throughout the camera sweep.

## Is the geometry in the wrong place?

Two **post hoc simulator diagnostics** keep the original RGB5 values, confidence and source tags. Neither is available to the deployed decoder.

1. [Change weight at the target](shield_depth.py). Project the stereo codes into each test camera and use actual radial depth at the closest pixel. On average 51.0% of the original rendering weight fell behind the measured surface, 40.9% ahead and only 8.1% within a two-percent tolerance. Per-point weighting retained 66.1%, 70.2% and 71.9% of those groups respectively before normalization. In three diagnostic interventions, reduce the chosen group's weight to 2% and rescale to match total candidate weight. Reducing only the samples behind the surface raised MAE to 15.68, only those ahead to 15.73 and both to 15.08. All three worsened all 31 scenes. This tests a particular attenuation rule. Sparse interpolation can lose useful colors when their estimated depths are wrong.
2. [Change position at the source](shield_position.py). Project each code back to its originating camera, round to the nearest original odd pixel and verify RGB5 agreement. 492,685 of 493,678 codes matched, though repeated colors prevent a guarantee of exact correspondence. Move a matched code along that pixel ray using measured source depth and requantize. Preserve out-of-range and unverified codes unchanged. 82,346 verified source depths fell outside the lattice. Preserve duplicate positions to hold sample count fixed. Flat depth at the orbit center scored 14.89 MAE, and shuffled axial depths within each source scored 15.15. Correct source depths scored **13.26** versus **14.27** previously, a reduction of 1.01 [.48, 1.66]. SSIM rose from .6150 to .6412, a gain of .0263 [.0179, .0359]. Center-only error reduction remained uncertain. Even the corrected images lack detail.


## Can tracking recover some of the gain?

[Independent test plan](REFINE_PROTOCOL.md) · [Correction](refine_tracks.py) · [Fresh test code](refine_confirm.py) · [Per-scene results and traces](../run/motion_refine_confirm.json)

**Yes, on the short simulated sequences.** The [follow-up](refine_test_views.py) uses just the eight calibrated RGB sources, without the extra click-tracking frames. Start each point at its verified source pixel. Track in both temporal directions with an 11-pixel window for up to five steps in the ordered source list. For each valid prefix of at least three steps, use the [existing calibrated ray solver](arc_track.py). Choose the highest-quality prefix in either direction. A score of at least 10 and an in-range result permit replacing the three coordinate bytes. Retain the original RGB5 color, source tag, confidence, number of codes and renderer. The matched control permutes accepted axial depths within each source camera before applying the same bounds.

In the initial 31 MOVi-E scenes the rule moved 93,419 of 493,678 codes. Mean error fell from 14.271 to 14.163 and SSIM rose from .6150 to .6187. Shuffled depths scored 14.392 and .6101. **Transfer to uCO3D failed.** Only 25 of 393,216 points changed across 24 subjects. Mean RGB error moved by less than .0001. Sparse viewpoints rarely yielded three good tracking steps. This study does not isolate spacing from texture, resolution or camera calibration.

![Source-only track correction on the independent MOVi-E scenes](refine.png)

On **15 additional scenes** in test shard 8 the frozen correction passed the independent check. All four target frames per scene remained withheld. The correction moved 65,374 of 240,188 samples. Both primary measures improved on 12 scenes, tied on two and regressed on one.

| New MOVi-E test | MAE ↓ | Center MAE ↓ | SSIM ↑ |
|---|---:|---:|---:|
| Previous | 10.593 | 11.023 | .6733 |
| Corrected by tracks | **10.466** | **10.966** | **.6788** |
| Shuffled depths | 10.723 | 11.317 | .6682 |

Against the previous renderer, mean error decreased by .127 [.069, .207], about 1.2%, and SSIM increased by .0055 [.0034, .0081]. Against shuffled corrections, the gains were .257 [.138, .393] and .0106 [.0061, .0157]. These are small gains on a new sample. Scene 396 lost .0076 in mean error. Scenes 220 and 343 had no changed codes. Repositioning can change nearest-neighbor membership, so an edit must be compiled against the updated cloud. The test did not demonstrate better edits, moving-part recovery or generation of new objects.

For an example trace, in scene 261 the first source tracks pixel (91, 111) forward five steps. Quality 20.93 and estimated axial depth .815 scene radii change code 122 from (164, 103, 100) to (162, 92, 129). The report retains a representative accepted point and totals per source plus a digest of the resulting cloud.

**Next experiment.** Test shorter intervals from the original videos while keeping query frames withheld. Compare reliable coverage and projected error at the same number of stored samples before using updated positions to infer part boundaries. Keep the previous rendering weights.

## Reproduce

Run from `latent_programs` with Python 3.12, DejaVu Sans and the [pinned packages](../joints/requirements.txt). See the [photo setup](ANCHOR.md#replay-from-the-repository) for upstream terms. The quantitative charts need only the software and checked-in numbers. The photo and simulation galleries stay in the local cache.

```bash
python -m pip install -r joints/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m motion.shield_replay --chart
python -m motion.refine_figure
# Independent MOVi-E test alone, using checked-in prior IDs
python -m motion.refine_confirm
python -m motion.refine_figure --gallery
# Prepare the 24 videos once if absent
python -m motion.real
python -m motion.probes
python -m motion.fresh
python -m motion.unseen
# Main study and simulator diagnostics
python -m motion.shield_data
python -m motion.shield_eval
python -m motion.shield_report
python -m motion.shield_depth
python -m motion.shield_position
python -m motion.shield_examples
python -m motion.refine_test_views
python -m motion.shield_replay --gallery --scene photo_03 --query 0
python -m motion.shield_replay --scene photo_03 --code 7e857c877d --out cache/motion/shield/bycode
cmp cache/motion/shield/{bycode,replay}.png
cmp cache/motion/shield/{bycode,replay}.json
python -m unittest discover -s motion -t .
python -m unittest discover -s stills -t .
```

The replay by command and by saved query gave identical images and JSON decisions. Change `--gate` to `veto` or `radius`, or provide three signed `--tint` increments. The three example galleries and replay output are generated by the commands above. The image comparison gallery selects the largest improvement and regression per dataset among views with a reference-visible enabled edit. The simulator position and tracking galleries show best, median and worst scenes by mean error change.

The three new [official MOVi-E shards](source.py) totaled 387,827,785 bytes. The photo experiment reused cached videos. All runs were bounded CPU inference and evaluation, with **$0 new Runpod spending**, no model fitting and no benchmark reruns.

[Follow-up with short source intervals](INTERVAL.md) tests whether smaller camera steps recover enough tracks to improve real photo geometry and edits.
