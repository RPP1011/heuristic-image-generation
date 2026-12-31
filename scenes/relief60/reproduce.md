# Reproduction guide

Use [experiment/relief60](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/relief60), Linux, Bash and Python 3.10. Run in `scenes/relief60`. The [small kit](kit.zip) supports inference and editing. Use the full checkout for measurements and refitting.

## Offline checks

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95
source env.sh
bash checks.sh
python draw.py --case 0 --method etch --out scene.png
python draw.py --replay scene.json --layer 0 --ink 0 --out change.png
```

[checks.sh](checks.sh) verifies sources and fitted archives, regenerates the score tables, checks ZIP integrity, compares generated and replayed programs and verifies that an edit leaves the other side fixed. Different CPUs may produce different PNG hashes. Same-host replay must be exact. The offline test ran in a clean directory without the photo banks. The separate kit was tested in a folder without the repository on its Python path.

The default method is Relief. Use `--method print` to disable deformation, `--method clay` for base color only and `--method etch` to use strokes. For a selected layer, change `--tone`, `--light` or `--grain`. Relief accepts `--warp` from 0 to 1. Etch accepts `--ink` from 0 to 2. An Etch program can also be replayed as Print. A program without embedded strokes cannot be replayed as Etch.

## Recompile without downloading raw photos

Use a disposable checkout. These commands overwrite fitted archives, and the full run below overwrites scores.

```bash
source env.sh
bash fit.sh
python etch.py
bash checks.sh
```

The compiler uses the archived [Splice](../splice55/README.md) and [Graft](../graft58/README.md) object banks with the [Motif](../motif/README.md) planner. The training archives were rebuilt on the run host and matched the SHA-256 hashes recorded in [experiment 59](../contrast59/frozen.txt). For an optional refit of the earlier layers, follow the [earlier procedure](../contrast59/reproduce.md).

[compile.py](compile.py) simplifies paths with Douglas-Peucker tolerances of 1.05 grid units for outlines and 1.5 for markings. It finds contours at the 10th, 27th, 50th, 73rd and 90th percentiles of smoothed masked luminance, with small-region filters. Mean colors per band form the palette. The fitted archive retains lexical, view, geometry, pairing and attribution metadata. It omits the original raster surfaces. [etch.py](etch.py) traces two scales of positive and negative local contrast. It ranks paths by contrast and length with a complexity penalty. The extra fit contains 251,910 strokes. This step is an exploratory follow-up.

## Full development run

The archived Sprint results enter [results.py](results.py) as a fixed comparator. See the [Sprint configuration](../contrast59/reproduce.md) to rerun the reference separately. The prompts were held out in experiment 59 and reused here after seeing results. Do not treat this as a fresh confirmation set.

```bash
source env.sh
python -m pip install pillow==12.3.0 playwright==1.66.1
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash fit.sh
bash run.sh
bash score.sh
bash extra.sh
python results.py
python audit.py
python ink_audit.py
python latency.py
python pack.py
python kit.py
python viewer.py
bash checks.sh
```

For viewer tests install DejaVu fonts, `libatomic1` and Chromium's `chromium-headless-shell`. The offline viewers display every method and both seeds, check hashes before resizing and test navigation and controls at phone width. The sketches in the viewers use browser canvas rendering. The PNGs and scores use Python and OpenCV.

[run.sh](run.sh) runs the four initial methods concurrently, then [manifest.py](manifest.py) checks program matches, dimensions and hashes. The primary trial file was preserved as [original_trial.py](original_trial.py) after the follow-up added an optional renderer argument to [trial.py](trial.py). The original manifest still calls the primary file `trial.py`. The scripts translate the name when verifying it. [extra.sh](extra.sh) runs Etch separately with matching seeds and plans. GPU evaluators run after generation. They never propose or rank candidates for the renderer.

### Cross-host control check

The first raster check failed when the same settings produced a different PNG hash on a different CPU. We replaced that assertion with a record of cross-host hash matches and ran the original renderer on the new host. The three initial vector jobs continued with their existing plan checks. To repeat the direct comparison after the primary run, expose the previous pose assets and run

```bash
source env.sh
ln -sfn ../stencil/fabric.zip fabric.zip
ln -sfn ../stencil/outlines.zip outlines.zip
python validate.py
```

Of 480 outputs, two use poses in the earlier method. Their layout differs here, so they count in the benchmark but are excluded from the identity test. For the 478 eligible outputs, all matched the original code when rendered on this host. Only 77 also matched the old host's hashes. [Validation counts](validation.json) do not isolate the precise cause of the cross-host differences.

### Evaluation details

[results.py](results.py) joins saved image-level OpenCLIP scores, detection records and two-crop labels. It uses [10,000 paired bootstrap draws](../motif/report.py), seed 202651, preserving the two broad strata, both seeds per prompt and all eight outputs per controlled block. The resulting intervals do not include evaluator bias or adjust for multiple comparisons. The 24 blocks vary noun and color while keeping a gray neighbor. The [binding probe](../contrast59/binding.py) crops a 512 px square from each side, which can miss parts of an object. No human ratings were collected.

[audit.py](audit.py) and [ink_audit.py](ink_audit.py) use the red version of each of 48 controlled subjects at two seeds. They compare each normalized 192 px surface with the first bank sample, before recoloring, placement and rotation. Tile matches require a fully shared 8 × 8 interior patch with RGB RMS error below 5. Detail similarity is cosine similarity after subtracting Gaussian blur with sigma 2. The no-grain pass isolates the effect of adding sampled noise. This checks local resemblance to a known input, not global novelty. The earlier experiment used registered sources, so its values are not directly comparable.

[latency.py](latency.py) runs one warm-up per method and then 24 broad prompts in shuffled order, permuting the methods within each prompt. Timing includes planning, rasterization, encoding and file creation. Loading, fitting and evaluation are excluded. Every timed image must match the corresponding primary or follow-up result. Raw logs include different concurrency conditions across methods. The interleaved measurements provide the closer comparison. The host used a Threadripper PRO 5955WX and an RTX A4500 for evaluation at $0.19/hour. The approximately 22-minute rental cost about $0.07 including setup.
