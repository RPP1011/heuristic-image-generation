# Controlling the two recurring patches

The existing six-dimensional generator stays frozen. The caller supplies two geometry multipliers, an optional switch to the opposite appearance group at the left site, and the original six values. No neural model, source photo or scene assembly is used at generation time. This is a non-neural experiment inspired by [Latent Space Programming](https://latent-space-programming.github.io/). No pretrained diffusion model or attention layers are involved.

## Run a new edit

From the extracted part_discovery directory with Python 3.12, use the following commands. The default input reproduces the original first draw. The output pairs the original on the left with the edit on the right.

```sh
python -m pip install -r requirements.txt
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python round7/run.py --separation 1.20 --scale 1.15 --swap
python round7/run.py --seed 1357 --swap --out another.png
python round7/run.py --z 0 0 0 0 0 0 --scale 1.15 --skip-repair --out mean.png
python round7/verify.py
```

## What is learned and what is supplied

Previous work learned a dictionary on an image pool enriched for vehicles. Separate wheel annotations were used to choose cluster 104. Repeated occurrences supplied a common reference frame. The parent generator fit the appearance and deformation of 16 aligned wide views. Its six factors act globally. The two anchor locations are fixed by that alignment. No new detector finds wheels in arbitrary photos here.

1. Decode the six inputs to one intensity field and one two-dimensional displacement field. Each includes a learned mean. Retain these six inputs for every local intervention on a draw.
2. Specify the distance ratio and local scale around the two anchors. A smooth inverse coordinate map makes each site move or scale while tapering the adjustment outside. The patch span comes from the median projected proposal side of 22.58 pixels. The two locations, choice of transformations and falloff rule are supplied by code. Compose this map with the decoder's displacement field before sampling. Geometric control is programmed.
3. For a left appearance change, compare its decoded patch to the two earlier group means after contrast normalization. Move the parent intensity field along their local difference. Use up to five scalar feedback updates to reach a signed score of ±0.45 against the opposite group, with a bounded step. The right half stays identical for this edit alone. Swapping means directly without feedback was unreliable.
4. After rendering, optionally predict the square band just outside each affected feature using a 48 × 48 local view. A regularized linear regression uses the visible center and exterior. Cross-validation on 58 previous training crops chose a blend of 46.5% regression and 53.5% OpenCV inpainting. Feather the predicted change within the band. This is a local correction. There is no full body regeneration, guarantee of mechanical plausibility or independent vehicle grammar.

## What the tests showed

The original 16 draws were used during development. A further 64 draws from the same parent with seed 902341 were used to check the final variants. These are new random inputs to one fitted generator, not 64 new car photos. Each original patch is matched in the edited image over position and scale by normalized correlation. This measures local image motion. It cannot verify a physical wheel diameter or judge vehicle realism. A pass requires spacing within 0.02 of the requested ratio, both scales within 0.035 and both correlations above 0.80. Thresholds are engineering diagnostics.

| Fresh draw test | Median spacing ratio | Median scale ratio | Geometry passes |
|---|---:|---:|---:|
| Spacing only | 1.2000 | 1.0003 | 64/64 |
| Scale only | 1.0000 | 1.1498 | 64/64 |
| Appearance only | 1.0002 | 1.0000 | 60/64 |
| All three | 1.2002 | 1.1506 | 59/64 |

Applying the same transform to the final image also passed both individual geometry tests on 64/64. There is no demonstrated geometric advantage to intervening inside the generator. By comparison, fitting the six original parameters to the local outputs from two starting points passed neither individual geometry test on any of the 16 development draws. This is a numerical baseline, not an impossibility proof.

Changes spill beyond the part boundaries. The spacing edit changed about 50% of pixels and the scale edit about 57%, often slightly. Mean absolute changes at least 32 pixels from both initial centers in the maximum-coordinate distance were 1.11 and 1.01 on the 0–255 scale. Appearance alone changed 5.2% of pixels and altered no right-half pixels. The feedback objective reached the target side of the prototype boundary on 64/64, including the combined case. This is an internal score check. The two groups are extremely similar. A separate ridge classifier trained on central crop appearance predicted only 30/58 real training memberships by leave-one-out validation, below 33/58 for the majority label. It agreed with all final targets, including seven it already favored beforehand. These groups cannot support a claim of distinct semantic wheel styles. An exploratory interior-only clustering was also unstable across halves, with 0.32 correlation of contrast directions.

## Separate masked-context experiment

There is no ground truth for the edited draws. To test whether nearby structure is predictable, use the highest scoring eligible 104 proposal per held-out car photo with at least 0.20 wheel mask IoU, yielding 24 photos. In the resized 48 × 48 patch hide the 720 pixels between the central 24 × 24 and outer 36 × 36 squares. Verify that changing the hidden values leaves predictions identical. No outcome from this split sets the blend weight. Earlier work used these photos for evaluation. The experiment tests reconstruction in real images, not whether the edited vehicles look better.

| Method | RMSE | Mean absolute error |
|---|---:|---:|
| Learned mean with visible intensity calibration | 45.38 | 36.11 |
| Inpainting | 34.32 | 21.31 |
| Regression | 35.56 | 26.66 |
| Blend | 31.54 | 22.08 |

The blend reduced squared error in 19/24 photos. The paired photo bootstrap 95% interval for the RMSE difference was −4.30 to −1.24 grayscale levels. Mean absolute error worsened. Regression alone lost to inpainting on both metrics.

## Replay and file map

The archive contains saved coefficients, the two sets of images and measurements. Source photos are excluded. To refit the local model, retrieve the public photos and verify their hashes using the supplied script. For offline reproduction with saved coefficients, skip the first four commands below. The editor, measurement and holdout scripts regenerate their corresponding files in place.

```sh
python round6/fetch.py
python round7/context.py train
python round7/context.py test
python round7/interior.py
python round7/editor.py
python round7/measure.py
python round7/holdout.py
python round7/exhibit.py
node round7/plot.cjs
node round7/check.cjs
```

The last two commands require Node.js and @napi-rs/canvas. The viewer uses precomputed outputs and runs offline. The check exercises all 224 combinations with DOM stand-ins and validates their images. Browser layout was not checked.

- draws.npz, metrics.json and registrations.npz hold the development results. The viewer uses spacing, size, feedback and combined. Keys swap and joint are preliminary direct transfers. The same variant refits the original type. Raw variants omit context prediction.
- six.npz contains the fitted global inputs and resulting draws. The six-input optimizer sees each full target with added emphasis near both sites.
- fresh.npz and fresh.json hold the additional 64 inputs and results for the four final variants and output warp comparisons. The joint_pass field measures geometry only.
- cv.json, real.json and errors.npz contain the training checks and the real-photo test measurements. Local coefficients are in local.npz. The exploratory interior split is in interior.npz.
