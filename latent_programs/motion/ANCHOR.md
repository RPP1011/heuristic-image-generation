# How much does knowing a second pixel help?

[Fixed comparison](ANCHOR_PROTOCOL.md) · [Scene and click traces](../run/motion_anchor.json) · [One-click follow-up](../run/motion_anchor_followup.json) · [Two-click results](../run/motion_pair.json) · [Known-position check](../run/motion_anchor_probe.json) · [Replay](anchor_replay.py)

**A two-click edit located a tint to within 3.52 pixels on average, compared with 10.37 pixels from a single click.** These were simulated correspondences on static uCO3D scenes. Given a correct match, the existing quantized scene usually supports the intended edit. Finding the match automatically is still unreliable. The proposed automatic patch matcher failed its independent screen.

[Independent follow-up on 12 more subjects](ORBIT.md) tested automatic temporal placement and guidance for a second click without supplying annotated visibility to the camera selector.

## What the generator stores

The same [stereo reconstruction](VIEW3D.md) converts eight 128 × 128 RGB observations and calibrated cameras into at most 16,384 six-byte codes per scene. Each code has a 3D position, RGB5 color, source index and confidence. No annotated depth, masks, category names or reference clouds enter reconstruction. Camera calibration may depend on the whole video. The [renderer](resolve.py) draws from these codes and camera geometry alone. One cloud supplies every output image, including withheld views and edited states.

The command `!708795/64` means center the edit on grid position (112, 135, 149) and affect the 64 nearest samples. The three bytes locate a position in this scene. The count, action, scene and camera parameters cost extra. Unlike a point index this center can lie between observations. The [program](program.py) resolves it against the original codes with stable tie breaking. It retains those point IDs through subsequent edits. The measured action adds (+20, −18, +6) to RGB5, saturating each channel. The support may cross a part boundary.

## What generalized to new images?

The [new subjects](unseen.py) were the eight smallest remaining videos in the official example archive by compressed size, excluding the 16 used for development. Their IDs and video hashes are disjoint from the previous sets. Small files may favor simpler scenes. Each had four withheld views (02, 05, 08 and 11). We scored 32 images and 121 eligible projections from 48 simulated clicks, averaging within each scene first. The [separate annotated clouds](probes.py) supplied evaluation questions and reference projections. Visibility is approximate. A projected point can fall on apparent background in the render, particularly for the wineglass. Error here measures agreement with these probes, not human judgment.

### Unedited views

| Renderer on identical scene bytes | RGB MAE ↓ | Center MAE ↓ | SSIM ↑ | PSNR ↑ |
|---|---:|---:|---:|---:|
| Original | 27.85 | 23.76 | .556 | 17.00 dB |
| Depth and color consistency | 23.92 | 21.74 | .602 | 17.85 dB |

The [previously developed renderer](RESOLVE.md) passed this independent image comparison. Its improvements were 3.92 byte levels [95% interval 2.03, 5.66] for the full image, 2.03 [.19, 3.92] in the central 64 × 64 square and .0458 [.0264, .0653] in luminance SSIM. Rendered details remain blurry. This tests generating views of already observed objects. It does not show that new identities can be sampled from a shared prior.

### Where do automatic edits land?

Anchor error is the projection error of the stored 3D address. Edit error measures the centroid of absolute RGB change. Local share is the fraction of that change within eight pixels of the target. A peak summed RGB change under eight counts as invisible, scoring 128 px error and zero share. Invisible counts are totals over 121 projections. All intervals resample eight whole sequences 10,000 times with seed 412 without multiplicity correction.

| Address | Renderer | Anchor px ↓ | Edit px ↓ | Local share ↑ | Invisible ↓ |
|---|---|---:|---:|---:|---:|
| Nearest source sample | Original | 10.20 | 13.45 | 35.9% | 1 |
| Patch | Original | 10.40 | 14.17 | 34.1% | 0 |
| Nearest source sample | Dynamic | 10.20 | 14.22 | 54.5% | 5 |
| Patch | Dynamic | 10.40 | 16.93 | 52.3% | 7 |
| Nearest source sample | Fixed | 10.20 | 13.30 | 53.7% | 4 |
| Orbit center plane | Fixed | 11.36 | 19.49 | 36.9% | 8 |
| Median depth | Fixed | 7.43 | 11.30 | 57.8% | 4 |
| Near depth | Fixed | 6.18 | 10.37 | 58.9% | 3 |
| Patch, primary | Fixed | 10.40 | 14.62 | 51.6% | 4 |
| Patch plus short track | Fixed | 9.21 | 11.74 | 54.5% | 2 |

![Edit localization and errors on eight independent sequences](anchor.png)

**The main hypothesis failed.** The [patch matcher](ray_match.py) tries 201 depths along the click ray. For each source camera it projects a 7 × 7 neighborhood onto a plane facing both views and combines raw and mean-adjusted RGB differences. The score rewards agreement over other depths with a weak prior at orbit center. Error on the first two development sets averaged 8.80 px compared with 10.41 for nearest. On new scenes it increased by 1.32 px [−4.95, 7.17] relative to nearest. On the sharpener it scored 18.20 px versus 4.66. No automatic matching upgrade passed.

- [Temporal refinement](short_arc.py) follows the pixel with Lucas–Kanade flow between source frames 00 and 01 and stops on an unreliable forward or backward step. It checks parallax and reprojection along the track before substituting a new depth. It accepted 23 of 48 tracks. Its 2.89 px reduction [−.20, 7.31] over patch was inconclusive. The additional intermediate frames cost extra observations.
- [Fixed visibility](locked.py) holds the original depth and color weights and bilateral guide fixed while applying the RGB delta. Dynamic rendering recomputes them on the tinted scene. All 32 unedited images matched byte for byte. Fixed weights lowered patch error by 2.30 px [.02, 5.60], but local share fell .7 percentage points [−1.7, +.1]. This missed the joint criterion.
- [Near depth](anchor.py) takes the weighted 15th percentile instead of the median. It weights projected samples with a two-pixel Gaussian, squared confidence plus .08 and a 101-fold preference for the source camera. In an exploratory comparison to nearest with fixed visibility, anchor error fell 4.03 px [.80, 8.45] and local share rose 5.1 points [.6, 10.4]. Edit error fell 2.92 px [−2.04, 8.03]. Compared with the original system, local share rose on all eight sequences. Most of the mean difference already appears with only the renderer changed. Near depth beat the median by .92 px [−3.50, 5.50], too uncertain to prefer the 15th percentile generally.

## Follow-up after seeing the failures

To isolate placement from drawing, [supply the evaluation position](anchor_audit.py) that generated each click. Quantize the point and leave the scene, renderer and point count unchanged. For a second, [simulated manual test](pair_eval.py), use the evaluation cloud to determine where that same point is visible in other source images. Pick the camera with the largest sine of the angle between the two rays. Round both pixels to integers. The [two-click editor](pair_click.py) receives just those two coordinates and calibrated cameras with the scene frame. It uses the midpoint of the closest approach of the rays. Reject near-parallel rays, negative distances or a gap over .08 scene radii. The test found a second view for 45/48 clicks. For the other three it retained the original one-click address. Perturbations displace the second pixel two pixels left, right, up and down and average over all four trials.

| Additional information | Anchor px ↓ | Edit px ↓ | Local share ↑ |
|---|---:|---:|---:|
| One click, near depth | 6.18 | 10.37 | 58.9% |
| Two corresponding clicks | .66 | 3.52 | 70.9% |
| Two clicks with a 2 px displacement | 1.59 | 3.98 | 69.5% |
| Evaluation 3D point | .51 | 3.54 | 71.2% |

Two clicks reduced error on seven of eight objects by 6.85 px on average [1.63, 13.17]. Local share improved on eight of eight by 12.0 points [6.2, 18.2]. All three previously invisible edits passed the threshold, though one wineglass edit scored exactly eight. On battery click 4 in view 08 the second click increased error from 6.1 to 7.6 px. The reference point comparison is a diagnostic, not a strict upper bound. Slightly offset centers can compensate for asymmetric sampling.

These are post hoc comparisons on the same eight subjects. The extra correspondence and visibility came from evaluation data. This is neither autonomous correspondence discovery nor a study of human click precision. Even the known 3D point leaves 29% of the change outside the radius. A useful next experiment would predict which source view offers a reliable second observation and test that choice without access to annotated visibility, keeping the same scene codes. There is no evidence here for scaling training.

## Replay from the repository

From `latent_programs` use Python 3.12, DejaVu Sans, [numerical and video dependencies](../joints/requirements.txt), and the [official example archive](https://huggingface.co/datasets/facebook/uco3d/tree/56f6662a6aada86f8da7a6087330ba46e7e48dd3) under its [upstream terms](https://github.com/facebookresearch/uco3d). Scene codes, photos and generated photo sheets stay local. The chart requires only the saved measurements and software dependencies.

```bash
python -m pip install -r joints/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s motion -t .
python -m motion.anchor_replay --chart
# Prepare earlier source sets once if absent
python -m motion.real
python -m motion.probes
python -m motion.fresh
# New eight videos and evaluation clouds
python -m motion.unseen
python -m motion.anchor_eval --split unseen
python -m motion.anchor_audit
python -m motion.pair_eval
python -m motion.anchor_replay --gallery
python -m motion.pair_board
```

The [replay command](anchor_replay.py) uses only cached calibration, quantized codes and a command. It checks the scene hash before rendering. Each output includes the list of affected point indices. These two invocations on the sculpture gave identical PNGs across all four cameras.

```bash
python -m motion.anchor_replay --scene 6 --click 52 83 --second 7 61 107 --out cache/motion/anchor/paired
python -m motion.anchor_replay --scene 6 --path '!708795/64' --out cache/motion/anchor/address
cmp cache/motion/anchor/paired.png cache/motion/anchor/address.png
```

Omit `--second` for near depth. Replace the tint with `--tint -12 18 12` for a different RGB5 command. The [gallery](anchor_replay.py) shows the first and last eligible views of all eight central clicks and a failure on each affected object. The [two-click sheet](pair_board.py) includes all three previously invisible edits. Both recheck displayed measurements.

**Cost and integrity.** The incremental experiment used local CPU inference with frozen rules, no weight fitting and $0 additional Runpod cost. The staging script read 422,986,735 bytes within a 600 MB limit and validated member CRCs. A projection warning during the follow-up prompted masking invalid rays before integer conversion. All 48 clicks, their eligible views and the simulated pair commands were verified unchanged.
