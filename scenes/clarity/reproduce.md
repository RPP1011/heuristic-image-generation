# Reproduce Clarity

Use a fresh checkout of [experiment/clarity](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/clarity) and work in `scenes/clarity`. Keep the adjacent experiment folders. Regeneration writes files locally.

## Run offline

Extract [clarity.zip](clarity.zip) or [gallery.zip](gallery.zip) and open the HTML in a modern browser. You can build the studio with Python 3.10 and the standard library. The build uses the verified [Anchor studio archive](../anchor/anchor_studio.zip) plus the fitted rank fields. No training photos or neural weights are needed to run it.

```sh
python build.py
sha256sum clarity.html
```

| Extracted file | Tested SHA-256 |
|---|---|
| clarity.html | `d49c6a055f6432d01e7611c7b179a4e937a13354d709ad0c4a9af7e6490e4229` |
| gallery.html | `c0e251bb60d82652a87bb439a1fcecca434e00371fc90aaece14241fd94390c5` |

The tested host used Python 3.10.22, Debian, DejaVu fonts, Chromium Headless Shell 156.0.8078.159 and the following packages. A different canvas implementation can change exact PNG hashes.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 scipy==1.15.3 opencv-python-headless==5.1.0.95 pillow==12.3.0 playwright==1.66.1 psutil==7.2.2 requests
# If chromium-headless-shell is missing from PATH
python -m playwright install chromium --only-shell
python sample.py "A purple bus can't be missed on the city streets." --seed 1853196807 --out bus.png
python test.py
```

The sample command writes a PNG plus a JSON program. To reproduce holdout case 52 use the default `--style chroma`. For the prior renderer use `--style anchor`. The development code `--style clarity` selects full palette transfer and 0.65 shape mixing. See the [style table](README.md) for other variants. The UI test checks the final defaults, appearance variants, isolation controls, reset, export hashes and mobile width.

## Check the committed evidence on CPU

```sh
python report.py
python factor.py
python fidelity.py
python bench.py --report
python final.py
git diff --exit-code -- report.json factor.json final.json
```

These scripts recalculate statistics from the stored measurements. The development [hashes](hashes.json), [additional variants](more_hashes.json) and [isolated layers](layers.json) identify the images used for scoring. The first four characters of a layer key are the zero-based prompt index and seed index, followed by the COCO class ID. In the fresh study, [hash records](fresh_hashes.json) hold the PNG digest and number of ordinal objects. The second field is always zero for the reference. [Time records](fresh_time.json) hold milliseconds, host RSS bytes and allocated CUDA bytes. The gallery contains reduced previews. To obtain full-resolution images, repeat the runs below.

## Refit or regenerate the split

The optional refit downloads verified COCO annotations and the same 336 attributed training crops as Fusion. The fidelity audit uses those same sources. The frozen exclusion list contains the union of earlier Ink through Gather broad prompt IDs and text, prior COCO case IDs and text including Habitat and Gather holdouts, and both portions of Anchor. The selector also excludes exact COCO training captions and verifies the PartiPrompts TSV checksum.

```sh
python ../anchor/coco.py
python holdout.py
python targets.py
python fit.py
python fidelity.py --measure
git diff --exit-code -- ranks holdout.json fresh_targets.json fidelity.json
```

## Repeat the fresh comparison

Keep the working directory at `scenes/clarity`. Start with the built studio and the saved holdout manifest. Rebuild targets with the annotation archive if desired. Run in sequence on a CUDA host. Separate environments keep neural scoring and the reference out of rendering.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash fresh.sh
gpu/bin/python -u reference.py
python trial.py
gpu/bin/python judge.py clip --fresh
gpu/bin/python judge.py detect --fresh
python final.py --pixels
python gallery.py
```

[Setup](fresh.sh) pins the SANA-Sprint revision, diffusers, transformers and Hugging Face Hub. The reference uses one step, BF16 and synchronized CUDA timing. The two heuristic variants run in one offline browser, alternating order. Neural evaluation is a separate pass over completed images. [The trial](trial.py) checks seeds, the baseline scene plan, the inactive subset and previously rendered reference hashes. The gallery builder checks all 576 image digests and exercises navigation offline.

## Repeat the development sweep

Use the same environments. This sweep compares against the [previous manifest and archived SANA-Sprint results](../anchor). It requires no additional reference inference. The central report compares re-rendered baseline hashes and detector labels with the archive. Low-order differences in GPU floating point scores are possible.

```sh
python render.py
python render.py --isolate
python render.py --extra
gpu/bin/python judge.py clip
gpu/bin/python judge.py detect
gpu/bin/python judge.py layers
gpu/bin/python judge.py clip --extra
gpu/bin/python judge.py detect --extra
python report.py
python factor.py
python bench.py
python visual.py
```

The [development benchmark](bench.py) checks all 384 baseline and full-transfer replays. Its latency excludes file writing. Use the fresh trial for the three-way comparison. The development gallery and fresh generator are independent of any human preference labels.
