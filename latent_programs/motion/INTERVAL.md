# Short camera tracks improve the persistent scene

The earlier [sparse test](SHIELD.md) moved just 25 of 393,216 codes on real photos. Giving the same estimator smaller camera steps moved 101,809 on the same 24 uCO3D subjects. Geometry and edit placement improved more than image sharpness. The renderer still blurs fine detail.

![Paired improvements on 24 and 12 subjects at the same scene size](interval.png)

## What changed

The [protocol and hashes](INTERVAL_PROTOCOL.md) fix the principal comparisons. Eight development clips informed the rules. Evaluation used 24 previously tested subjects and a separate group of 12 previously studied subjects with new query frames. All subject IDs and video hashes are disjoint across groups. Each video supplies eight source RGB images at 128 × 128 plus calibrated 256 × 256 grayscale samples inside four short source intervals. The four held-out images per subject lie between intervals or after the last interval. [Source checks](interval_data.py) use physical frame numbers, video digests and exact endpoint pixels. The two evaluation groups used 2,773 grayscale samples in total, including endpoints. This spends more observations and encoding time. It keeps the same decoder and scene storage.

1. Reconstruct the original stereo cloud. Each of 16,384 six-byte records contains three position bytes, RGB5 color and a byte for source ID and confidence. Point storage is 96 KiB plus scene and camera metadata.
2. [Track](interval.py) each point from its tagged endpoint toward the other endpoint. Check the source RGB5 value, track with a 15-pixel Lucas–Kanade window and stop after a failed forward/backward check. [Fit depth](arc_track.py) from calibrated rays. Require at least three steps, sufficient parallax, low residual and quality of at least 10. Update in-range positions on the same lattice. The source tag, ID and color stay fixed.
3. Optionally [refresh confidence](interval_confidence.py) on moved points. The five bits combine track quality, support from up to two other source cameras and a fading contribution from the old value. Render with the existing [photo decoder](resolve.py).
4. For edits, compile each source click on the original scene into a fixed position and direction. Compare the nearest 64 codes to [selection by projected spread](interval_select.py). Keep the nearest 16, then choose 48 from the next 368 using only source cameras, surface orientation and a 3D distance penalty. Select once per scene and retain those IDs across views.

For example, in `real_05` point 8706 tracks from source pixel (83, 83) over 19 steps. Its quality is 77.82 and its position changes from (139, 138, 101) to (138, 138, 98). Click 1 uses `!939a6f/64` with direction `3f79`. At view 02, the combined update places 87.0% of the tint near the target, up from 44.3%. This truck had the largest single-view error reduction in its group.

## Held-out views

| Method | MAE, 24 | SSIM, 24 | MAE, 12 | SSIM, 12 |
|---|---:|---:|---:|---:|
| Stereo | 21.612 | .6430 | 25.767 | .5120 |
| Permute accepted depths within source | 22.150 | .6285 | 26.508 | .4897 |
| Track every third sample | 21.563 | .6447 | 25.602 | .5181 |
| Track every sample | 21.444 | .6493 | 25.340 | .5254 |
| Also refresh confidence | **21.328** | **.6521** | **25.118** | **.5290** |

RGB mean absolute error uses 0–255 values. All means give each subject equal weight. Intervals resample whole subjects in pairs 10,000 times, seed 412, without multiplicity correction. Both groups cleared the image criteria. Relative to stereo the final MAE reduction was 0.284 [0.172, 0.407] and 0.650 [0.371, 0.947]. SSIM improved by .0091 [.0060, .0126] and .0170 [.0106, .0233]. Refreshing confidence alone added .0028 and .0037 SSIM over dense tracking. The shuffled control mildly differs in changed count because of quantization and bounds.

A separate diagnostic matches each estimated source pixel to the nearest visible segmented reference sample within one pixel. The same 54,000 and 38,486 matches are used across methods. Mean 3D distance as a fraction of orbit radius fell from .0625 to .0466 and from .0781 to .0518. The fraction within 3% of radius went from 49.4% to 57.9% and 41.0% to 57.2%. These are proxies subject to reference coverage and projection error. The reference points supply evaluation and simulated clicks only.

## Localized edits

Ten probes per subject produced 528 and 231 reference-visible projections. Force the tint on, change RGB5 by (+20, −18, +6), and keep the original weights fixed for each before/after pair. Score the share of absolute RGB change inside an eight-pixel disk around the projected target. Missing edits receive zero share and 128 pixels of centroid error.

| Selection and cloud | Local share, 24 | Error in pixels, 24 | Local share, 12 | Error in pixels, 12 |
|---|---:|---:|---:|---:|
| Nearest on stereo | 62.44% | 8.05 | 49.96% | 13.71 |
| Nearest after tracking | 63.78% | 7.21 | 54.28% | 12.16 |
| Projected spread after tracking | 66.13% | 6.61 | 56.62% | 10.76 |
| Also refresh confidence, follow-up | 66.12% | 7.05 | 56.64% | 10.78 |

Tracking added 1.35 [0.27, 2.50] and 4.31 [1.52, 7.74] percentage points of local share. Selection added 2.35 [1.68, 3.06] and 2.34 [1.09, 3.92] points. Both comparisons passed the planned edit criteria in both groups. The [combined follow-up](../run/motion_interval_combined.json) checks the actual image and edit settings together. Local share improved over stereo by 3.69 [2.32, 5.15] and 6.68 [3.85, 10.07] points. Confidence slightly worsened centroid error versus selection alone. The combined change in centroid error versus stereo for 12 subjects was −2.93 [−6.12, +0.53] pixels. The hit-rate intervals also include zero. The experiment leaves hidden-surface suppression, semantic part discovery and generating unseen objects unresolved.

The [full traces](../run/motion_interval.json) include frame indices, source examples, code hashes, selection decisions and per-view scores. The local gallery shows the best and worst changes in image MAE among views with visible probes per group, taking the first visible probe. The pacifier regressed by 1.36 MAE despite a slightly tighter edit. Even the improved truck loses wheel detail.

## How many points influence a pixel?

A separate [measurement](color_contributors.py) uses the original stereo scenes on the eight development subjects. A median 13,695 of 16,384 points project into a frame. Across 2,048 sampled pixels on a regular grid in 32 views, a median six codes supply half the direct weight and 33 supply 90%. The 10th to 90th percentile range for the latter is 14 to 728. The strongest 64 supply a median 95.5%, but a spatial edit of 64 nearby points can select a different set. This distinction matters in gaps where the renderer draws on a large area.

The [pixel audit](../run/motion_contributors.json) fixes color-dependent visibility and the bilateral guide, then propagates each pixel's weights back through 29 taps, six Gaussian scales and four splat corners. Maximum reconstruction discrepancy was below .0001 of an RGB byte. This measures direct contributions only. The [articulated video renderer](../transfer_pose/VIDEO.md#inspect-one-frame) uses a different filter.

## Reproduce

From `latent_programs`, use the [uCO3D setup](RETURN.md) and existing data access terms. The chart alone uses the published JSON. Source-derived images and point clouds remain local.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install -r joints/requirements.txt
grep '^    ' motion/INTERVAL_PROTOCOL.md | sha256sum -c -
python -m motion.interval_replay --chart
# Prepare the source caches if absent
python -m motion.real
python -m motion.probes
python -m motion.fresh
python -m motion.unseen
python -m motion.unseen --orbit
python -m motion.return_data
python -m motion.shield_data
python -m motion.interval_holdout
for split in return real fresh unseen orbit; do
  python -m motion.interval_data "$split" --workers 2
done
python -m motion.interval_eval real fresh unseen orbit
python -m motion.interval_report
python -m motion.interval_combined
python -m motion.interval_replay --chart --gallery
# Separate pixel audit
python -m motion.return_eval --confirm
python -m motion.color_contributors
python -m unittest discover -s motion -t .
```

The local gallery is `cache/motion/interval_views/gallery.png`. This round reused cached media and ran CPU inference and evaluation. No model training or additional Runpod spending.

[Follow-up on hidden surfaces](CLEARANCE.md) evaluates the same tracked codes on another 144 photo views and tests visibility changes in MOVi-E.
