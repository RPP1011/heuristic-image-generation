# Sampling whole feature grids

Three non-neural models learned color and texture statistics. Their unconditional samples lack reliable recognizable scenes. The raster model scored best on both evaluation groups. Its advantage is predictive accuracy on overlapping records. The diagnostic below shows a reason to avoid treating this as evidence of shape learning.

See round4/generation_results.png for the first four samples from each primary method. The separate offline gallery displays all 64 draws per method. Each sample starts from the fitted parameters and random numbers. All models share the same decoder. There is no retrieval, prompt, image input, candidate selection or generated image filtering. The reference and scrambling controls use real photos and are labeled separately.

## Experiment

Each group uses the same frozen 53 × 53 grid, with three patch mean color coordinates and nine signed low-frequency luminance coefficients. This is an experimental subset of the appearance features from round 3. It bypasses the discrete ImageNet IDs. Standardization uses discovery images only. The decoder takes four neighboring vectors, uses a 48 × 27 ridge map plus bias, and renders one 3 × 3 RGB block. On real grids, the resulting 168 px square image achieved 24.43 dB on the 80 validation images and 23.48 dB on 160 car scenes.

All models train on the 320 PACO-LVIS discovery images. The 80 validation images share the discovery selection criterion of no annotated car wheels. The additional 160 are the first 160 car scenes from the earlier supervised wheel training list. They were not used to train any of these priors or the decoder. The three sets have distinct image IDs and JPEG hashes. These are existing benchmark images. The car scenes are a different image mix from the training set.

| Prior | Validation | Car scenes | RGB clipping | Feature cycle RMS |
|---|---:|---:|---:|---:|
| Stabilized raster | −3.629 | −3.495 | 4.75% | 0.281 |
| Global spectrum mixture | −3.312 | −3.170 | 7.82% | 0.316 |
| Coarse to fine | −3.117 | −2.961 | 8.15% | 0.355 |
| Independent Gaussian sites | 1.952 | 1.994 | 2.06% | 1.467 |
| Real validation grids | — | — | 1.56% | 0.204 |

The first two columns average negative log base 2 continuous joint density divided by 33,708. Lower is better in these fixed standardized units. Negative scores are valid. These are neither compressed file sizes nor probabilities of discrete images. The last two columns use 64 samples at seed 41004 or the first 64 validation grids. Clipping counts raw decoder channel values outside the display interval. Feature cycle RMS measures the per-image root mean squared change after decoding, rounding and clipping to RGB, bilinear upsampling to 192 px and re-encoding. Real grids also change. Neither diagnostic measures object identity.

- The raster model conditions on up to 24 earlier neighbors and uses prediction errors to set the scale of subsequent errors. Its conditional mixtures lowered loss by 0.605 on the 160 car scenes versus matched Gaussian errors. The first weakly regularized model was unstable. It scored −4.325 yet 81.88% of RGB outputs needed clipping. The subagent used a discovery-only stability sweep and corrected the covariance calculation for the final model. Both fits and the original diagnostic scores are included. The original fit was scored before the repair. Its confirmation scores did not guide the repair.
- The global frequency model jointly draws low modes and high-band energies. Its single-component control narrowly beat the ten-component version on car scenes by 0.00091. Independent Gaussian modes scored −2.926.
- The hierarchical model starts with 16 sites and fills in finer grids over 12 phases. Its activity-dependent mixture improved loss by 0.737 on the 160 car scenes versus a Gaussian residual control.
- Compare the branch READMEs for equations, settings and individual tests. The data in controls.json include per-image scores and approximate paired 95% half-widths with model weights fixed.

## Equal-density diagnostic

This post hoc test probes two analytical invariances. For each validation image, the global test replaces directions inside whitened high-frequency bands while preserving every radius and the low modes. The raster test replaces directions of standardized prediction errors while preserving the per-site brightness and color error norms separately. It reconstructs the grid in raster order. Each procedure preserves all the quantities its own model uses to score a grid. Direct scores match to within 1e−7 per feature on all 80 images for each method. Many visible shapes disappear. The two manipulations differ. Other models can distinguish the changed grids, as probe.json records.

An arbitrary feature grid can be inconsistent with overlapping measurements of a physical image. To address this, both reference and altered grids were decoded to RGB and re-encoded identically. The raster model then preferred its own altered version in 57 of 80 comparisons and the global model preferred its own altered version in 9 of 80. This test only concerns those transformations. Equal density of any two individual high-dimensional points does not establish that their neighborhoods have equal mass. The unconditional draws are the direct evidence for the visual result.

For the next experiment, test a representation that gives relative positions and orientations of recurring parts explicit probability terms. Measure whether a model ranks intact parts above configurations with their geometry disrupted but local appearance preserved. Keep appearance reconstruction fixed and measure the sample quality separately.

## Offline synthesis

Run from the directory containing this README with Python 3.12. Install dependencies once. Only fitted weights and code are used for sampling. The default batch size of 64 and seed of 41004 reproduce the gallery. Changing batch size changes random-number consumption. Numerical libraries can affect exact replay.

```sh
python -m pip install -r requirements.txt
export PYTHONPATH=.:round2/inverse OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c SHA256SUMS
python round4/verify.py
python round4/generate.py ar out --seed 41004 --count 64
python round4/generate.py tree out --seed 210 --count 8
python round4/generate.py mixture out --seed 210 --count 8
```

## Training and scoring

Use a fresh copy to regenerate the data and fitted weights. Original photos and grid caches are omitted. The first command downloads 560 COCO photos using the manifest. JPEG digests are in source_sha256.json. Retain the thread and import settings above.

```sh
set -e
python sources.py round3/images.json
python round4/shared.py
python round4/decode.py
python round4/independent.py
python -m round4.ar.run --fit
python -m round4.ar.tests
python round4/tree/run.py fit
python round4/tree/run.py validate
python round4/tree/tests.py
python round4/mixture/run.py
python round4/mixture/test_mixture.py
python round4/evaluate.py
python round4/controls.py
python round4/scramble.py
python round4/probe.py
python round4/verify.py
python round4/report.py
# Optional PNG contact sheet requires Node.js and @napi-rs/canvas
node round4/plot.cjs
```

Report generation also works offline from the bundled predictions. The gallery contains these RGB samples and was supplied separately to avoid duplicating its size inside the archive. All checks and sampling used local CPU.
