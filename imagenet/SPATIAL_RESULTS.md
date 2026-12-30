# Spatial evidence on ImageNet-1K

The revised spatial model scored **66.366% top-1 and 83.568% top-5** on the 50,000 validation images. Relative to the classifier run on the same worker, there were 453 gains and 374 losses, a change of +0.158 points with an approximate paired 95% interval of +0.045 to +0.271 points.

| Validation method | Top-1 | Top-5 |
|---|---:|---:|
| Archived classifier | 66.208% (33,104) | 83.630% (41,815) |
| Recomputed classifier | 66.208% (33,104) | 83.630% (41,815) |
| First spatial correction | 66.286% (33,143) | 83.252% (41,626) |
| Revised spatial correction | 66.366% (33,183) | 83.568% (41,784) |

Top-5 accuracy moved the other way. The revised rule had 274 gains and 305 losses, a change of -0.062 points with an approximate paired 95% interval of -0.156 to +0.032 points on top-5. The first spatial correction had 705 gains and 666 losses, a change of +0.078 points with an approximate paired 95% interval of -0.067 to +0.223 points on top-1.

The recomputed baseline differed from the archived predictions on 0 first choices and 11 ordered top-five lists. Against that recomputed baseline, 265 classes improved, 524 tied and 211 declined. Each class has 50 examples. For a comparison to the archived scores, see spatial_audit.json.

The paired comparison favors the revised rule on this benchmark for top-1. The interval is unadjusted for the two comparisons and the model selection process. The interval reflects variation across matched images, conditional on the fitted models. It excludes variation across training runs and reuse of the benchmark. The 70% target requires 35,000 correct first choices.


## Revised experiment

The unordered control hurt the compact classifier, so we removed it. Using the same training split, we also tested four relative strengths for the spatial penalty. This second comparison was designed after inspecting the first confirmation results. The earlier full classifier and the choices for both spatial versions were fixed before measuring transfer.

| Revised model | Development top-1 | Development top-5 | Confirmation top-1 | Confirmation top-5 |
|---|---:|---:|---:|---:|
| Appearance alone | 41.782% (10,362) | 63.073% (15,642) | 41.841% (6,226) | 63.629% (9,468) |
| Add same-cell pairs | 43.020% (10,669) | 64.548% (16,008) | 43.138% (6,419) | 64.940% (9,663) |
| Add directional relationships | 44.282% (10,982) | 65.464% (16,235) | 44.261% (6,586) | 65.719% (9,779) |
| Selected half-strength correction, four-bit | 45.597% (11,308) | 66.730% (16,549) | 45.591% (6,784) | 67.023% (9,973) |

On confirmation, comparing the selected rule with appearance alone gave 958 gains and 400 losses, a change of +3.750 points with an approximate paired 95% interval of +3.268 to +4.232 points. The penalty factor was 0.16 for appearance, scaled by 0.3 on spatial groups. The score exponent was 1.3. The compact classifier used half of the coefficient difference. The transfer to the full model used 0.15 times that difference, computed on the original classifier's final score scale. See reduced_decision.json for the trials.

## Separating location from appearance

These measurements are for a smaller classifier trained on 1,241,487 images. The earlier full model cannot serve as a control for these holdouts because its final fit included them. We selected settings on 24,800 development images, then scored 14,880 additional training images for confirmation.

| Feature set | Development top-1 | Development top-5 | Confirmation top-1 | Confirmation top-5 |
|---|---:|---:|---:|---:|
| Appearance | 41.371% (10,260) | 62.169% (15,418) | 41.062% (6,110) | 62.809% (9,346) |
| Appearance and unordered pairs | 39.077% (9,691) | 61.923% (15,357) | 38.703% (5,759) | 62.224% (9,259) |
| Add same-cell pairs | 41.839% (10,376) | 64.129% (15,904) | 41.579% (6,187) | 64.341% (9,574) |
| Add vertical and horizontal relationships | 44.492% (11,034) | 66.185% (16,414) | 44.435% (6,612) | 66.304% (9,866) |
| Selected correction after four-bit packing | 44.371% (11,004) | 66.185% (16,414) | 44.274% (6,588) | 66.069% (9,831) |
| Directional classifier with above and below reversed | — | — | 38.017% (5,657) | 59.281% (8,821) |

Relative to the unordered control on confirmation, the selected correction had 1,256 gains and 427 losses, a change of +5.571 points with an approximate paired 95% interval of +5.038 to +6.104 points. The directional model changed top-1 accuracy by +2.856 points compared with the same-cell model. Those comparisons include a change in feature count. Holding the classifier and coordinate count fixed, comparing the normal vertical direction with the reversed direction yielded 1,392 gains and 437 losses, a change of +6.418 points with an approximate paired 95% interval of +5.864 to +6.972 points. Reversal is a diagnostic perturbation. It does not estimate the gain from training a new model with a different feature set.

## Selection

Nine combinations of the ridge penalty and the score normalization exponent were ranked on the unordered control. We chose 0.05 for the penalty factor and 1.6 for the exponent. Fourteen trials varied which spatial coefficients to use and how strongly to weight their difference from the control. The development choice used the directional model with a multiplier of 1.0. decisions.json preserves all settings and development counts. The correction was packed after choosing the settings.

We refitted on all 1,281,167 training images. The transfer multiplier was 0.300 on the original classifier's score scale, following the heuristic described in README.md. The correction was trained against the compact control. It can overlap with information already present in the original full model. A transfer result therefore tests this particular way of adding the new evidence. It cannot settle whether other representations of spatial structure could improve the benchmark.

## Verification

Run `python audit_layout.py` with NumPy from this folder. The complete top-five predictions are stored as zero-based class IDs. See README.md for input provenance, how the features are constructed, and commands for inference and retraining.
