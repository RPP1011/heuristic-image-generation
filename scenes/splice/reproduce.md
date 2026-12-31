# Reproduce Splice

Use a fresh checkout of [experiment/splice](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/splice) and work in `scenes/splice`. Keep the adjacent experiment folders. Regeneration writes files locally.

## Run offline

Extract [splice.zip](splice.zip) or [gallery.zip](gallery.zip) and open the HTML in a modern browser. You can build the studio with Python 3.10 and the standard library. The build uses the verified [Clarity archive](../clarity/clarity.zip) and [fitted paths](cuts.json.gz). No training photos or neural weights are needed to run it.

```sh
python build.py
sha256sum splice.html
```

| Extracted file | Tested SHA-256 |
|---|---|
| splice.html | `2b65f2b3c2a1056afe0a730448935186440addceb85096a117073a78933757db` |
| gallery.html | `8276a7cdb1ae89ed037eae0293a440a2de931a280df0025bf511b0d7f19f3fc8` |

The tested host used Python 3.10.22, Debian, DejaVu fonts, Chromium Headless Shell 156.0.8078.159 and the following packages. A different canvas implementation can change exact PNG hashes.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 scipy==1.15.3 opencv-python-headless==5.1.0.95 pillow==12.3.0 playwright==1.66.1 psutil==7.2.2 requests
# If chromium-headless-shell is missing from PATH
python -m playwright install chromium --only-shell
python sample.py "The brown cat is lying on a luggage bag." --seed 1786956566 --out cat.png
python test.py
```

The command writes a PNG and its JSON program. The example is index 48, seed A, and the default is `--style splice`. Other modes are `chroma`, `straight` and `triple`. The UI test exercises the four modes, checks the source map, reset and mobile layout, replays 13 prompts in the previous studio and verifies every rank and source index for 1,008 joins against separate NumPy code.

## Recompute statistics without a GPU

```sh
python final.py
python counts.py
python paired.py
python audit.py
python parts.py
git diff --exit-code -- final.json audit.json
```

[Hashes](fresh_hashes.json) contain SHA-256 and the number of subjects with ordinal fields, recorded as zero for SANA. Keys use zero-based prompt and seed indices. [Time records](fresh_time.json) contain wall milliseconds, host RSS bytes and CUDA allocated bytes. [Source indices](trace.json) list each subject’s class, view and primary index in render order. [Reference logs](reference.jsonl) include the model-only time alongside total time. [Scores](fresh_scores.json), [detector confidences](fresh_presence.json) and [count boxes](boxes.json) support the analyses without model weights. The gallery provides reduced previews. Use the commands below to regenerate the full-resolution PNGs.

## Refit and rebuild the split

Only the last three commands need network downloads or COCO annotations. The first command uses the frozen fields in Clarity. See [Clarity](../clarity/reproduce.md) for fitting those fields from training photographs. The SHA-256 of the decompressed seam JSON was `da9bbf5d4eec5e0237d7383fcabd898dc4e410b3feb7e8c0fb9cfaf1adfae825`. Compression can vary with zlib.

```sh
python fit.py
python build.py
python ../anchor/coco.py
python holdout.py
python targets.py
```

The fixed [exclusions](exclude.json) are applied before drawing new prompts. The final [manifest](holdout.json) SHA-256 is `b8fa4ff50b87e6a776d07111758af3049744a585b89e7dfe07ebcdd54da41cee`. The sampler checks an existing manifest byte for byte.

## Repeat the fresh comparison

Keep the working directory at `scenes/splice`. Start with the built studio and the saved holdout manifest. Rebuild targets with the annotation archive if desired. Run in sequence on a CUDA host. Separate environments keep neural scoring and the reference out of rendering.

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
gpu/bin/python counts.py --measure
python paired.py
python audit.py
python gallery.py
python test.py
```

[Setup](fresh.sh) pins the SANA-Sprint revision, diffusers, transformers and Hugging Face Hub. The reference uses one step, BF16 and synchronized CUDA timing. The four heuristic modes use one offline browser and rotate first position every seed. The trial checks the reference hashes, identical input scene plans and byte-identical outputs in the inactive subset. Neural evaluation runs after rendering. The gallery checks all 960 PNG hashes and exercises offline navigation. GPU versions, font packages and browser revisions can change generated pixels. The archived scores describe this exact run.
