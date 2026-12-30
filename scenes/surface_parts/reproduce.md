# Reproduction

Use this directory as the working directory for every command. For the bundled offline generator and the comparison viewer, a checkout plus Python 3.10 or newer is sufficient. The viewer contains precomputed results. The studio runs the model. It can export PNG, JSON, editable SVG in vector mode and SVG with embedded pixels in raster modes.

```sh
python build.py --extract
python viewer.py
```

Open `surface_studio.html` and `surface_study.html` locally. The first command also writes `textures.json` and `parts.json` for batch inference. To audit the published scores, install NumPy and run the analysis. It reads this study's archive and two earlier score archives from the repository. To check that prediction works with the fine detail codes removed, use Node 20+.

```sh
python -m pip install numpy==2.2.6
python analysis.py
node test_decoder.cjs
```

## Refit or rerun

Run in a fresh checkout to preserve any local results. The measured installation used Python 3.10.22, Debian, DejaVu Sans, system Chromium headless shell 156.0.8078.159 and Node 20.19.2. A Playwright-managed Chromium is also supported, with possible differences in rasterization. The external GenEval and SANA environments need an NVIDIA GPU. They are separate from training and generation.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install -r ../requirements.txt pillow==12.3.0 playwright==1.66.1 psutil==7.2.2
python -m playwright install chromium
python build.py --extract
python ../bank.py
python ../fit.py
python train.py
sha256sum parts.json
node source_audit.cjs
python reuse.py
python prompts.py
sha256sum prompts.json
```

The bank builder downloads 3,200 images and the COCO train/validation annotation archive. The fragment model must have the same identities and geometry as the stored vector model. Confirm the expected SHA-256 digests before reusing that model. The script uses the earlier checkpoint's credits. A different fit would need new credits.

| File | SHA-256 |
|---|---|
| parts.json | f7373cadd92d1c5052f67f6287a6e42c4c566341c7171d4ea0d506c10ffb4790 |
| prompts.json | 1076daa0365e98c77138a65510b9fddd9564f39277c1468dc34a1d9e8b0637f5 |

To replace the bundled surface checkpoint with the local textures, run `python build.py --pack`. The default build leaves the weights unchanged.

## External evaluation

Run the following in order. The preparation scripts fetch the public GenEval code and weights and install two independent evaluation environments. The download digests are in weights.log inside the result archive. The pinned one-step SANA-Sprint reference uses bfloat16. Caption scoring uses the same OpenCLIP and aesthetic predictor for every method. The scoring code expects all 3,200 bank images including unused sources. The reference command reads only the original prompt file and model weights.

```sh
bash ../prepare_judge.sh
bash ../evaluator.sh
bash run.sh
bash ../score.sh coarse coded scramble predict repeat full_coded
python check.py
python sample.py "A red bus left of a blue car" --mode predict --seed 41215
python captions.py
bash ../reference.sh
sprint/bin/pip install open-clip-torch==2.32.0
sprint/bin/python ../context/reference_run.py
python memory.py
sprint/bin/python judge.py
python sheets.py
python analysis.py --local
python viewer.py --local
python check_study.py
```

This order avoids GPU contention. In the recorded experiment some data preparation, UI tests, CPU rendering and GenEval scoring overlapped. The natural-language CPU and SANA timing runs were separate, after the first GenEval scoring job finished. CPU RSS is sampled during a separate replay. Runtime versions and logs are in the archive. Public downloads, hardware, browser builds and GPU kernels can change timings and individual results.
