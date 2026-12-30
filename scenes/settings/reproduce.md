# Reproduce the setting study

Use a fresh checkout of this branch. Work from this directory. Build the offline viewer with the Python standard library, version 3.10 or newer.

```sh
python build.py
```

Open `setting_studio.html` in your browser. It contains the generator, model, source credits, scores, programs and all 640 previews. The benchmark stores SHA-256 digests of full-resolution PNGs, with 256 px WebP strips in the repository. It does not bundle full-resolution draws or reference weights.

## Replay measurements

```sh
python -m pip install numpy==2.2.6
python analyze.py
```

The analysis reads `study.tgz` and `prompts.json`. It checks that changing the background method preserves every foreground program and reports how often the neutral PNGs coincide across each contrast. The model archive also contains the per-image validation scores, validation IDs, fitted coefficients and input list.

For a browser and pixel check, install Playwright. The system prefers an installed chromium-headless-shell. Otherwise Playwright supplies Chromium. Use the same rasterizer to reproduce exact bytes. The recorded host used Linux, Chromium 156.0.8078.159, Python 3.10.22 and DejaVu Sans.

```sh
python -m pip install playwright==1.66.1 psutil==7.2.2 pillow==12.3.0
python -m playwright install chromium
python smoke.py
```

The smoke test compares 28 generated PNGs against the benchmark hashes, changes the setting, verifies that the foreground stays fixed and tests the gallery and mobile width.

## Rerun with the included coefficients

```sh
python build.py --unpack
python ../relations/unpack.py
python batch.py
```

The last command writes 512 non-neural PNGs to `out/` and records the full programs in `traces.jsonl`. No GPU, network or external evaluator is needed for generation after dependency installation.

## Fit a new model

Use a separate working copy. The following commands overwrite working data and prompt files. Download annotation archives from [COCO](https://cocodataset.org/#download). This step does not fetch RGB photographs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install scikit-learn==1.7.2 opencv-python-headless==5.1.0.95 numpy==2.2.6
curl -fSL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o anno.zip
curl -fSL https://s3.amazonaws.com/images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip -o masks.zip
echo "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268  anno.zip" | sha256sum -c -
echo "c05f76d2129b6b561eb70efe16e7006df62f73fb92889132d373b9d90e31a370  masks.zip" | sha256sum -c -
python prompts.py
echo "0e39e1e68b999f911d94530582beba3fc522cdaad300c6e0e8ce504dcfdd8017  prompts.json" | sha256sum -c -
python prepare.py
python fit.py
tar czf model.tgz world.json validation.json per_image.npz prompts.json
```

## Fresh reference comparison

Run sequentially. Use the same isolated reference environment for evaluation only after generation is complete. The reference script pins the model revision. The benchmark used one inference step at 1024 × 1024 in bfloat16. The original browser run used two OpenMP threads. SANA-Sprint and external evaluation require network access, storage for weights and a CUDA GPU.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python -u ../context/reference_run.py > run.log 2>&1
python ../relations/unpack.py
python build.py --unpack
python batch.py > batch.log
sprint/bin/python ../relations/score.py
(cd out && sha256sum */*.png) > hashes.txt
python sheets.py
mv previews previews.previous
mkdir previews
gzip -n -c strips.tar | split -b 493000 -d --additional-suffix=.chunk - previews/p
tar czf study.tgz scores.json traces.jsonl reference_run.jsonl hashes.txt run.log batch.log
python analyze.py
python build.py
python smoke.py
```

Small numeric differences across GPU kernels, browser versions and BLAS implementations can affect scores and hashes. The archived measurements are independent of rerendering. The two earlier renderer checkpoints are described in [surface parts](../surface_parts) and [articulation](../articulation).
