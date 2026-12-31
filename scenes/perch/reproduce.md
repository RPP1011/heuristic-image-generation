# Reproduce Perch

Check out [experiment/perch](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/perch) with its sibling experiments and work from `scenes/perch`. Regeneration writes local files. The offline browser editor only needs the extracted [perch.zip](perch.zip). To rebuild it with the Python standard library, use the pinned [Clarity](../clarity/clarity.zip) archive and the fitted [model](model.json).

```sh
python build.py
sha256sum perch.html
```

Expected extracted HTML SHA-256 is `e91e829367f3fc8e75655c5d9fa5301d3aab932aff59e703a75e2b36ce2a9b17`. The trial used Python 3.10, Debian, DejaVu fonts and Chromium Headless Shell 156.0.8078.159. Browser revisions and font changes can affect exact PNG hashes.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install numpy==2.2.6 pillow==12.3.0 opencv-python-headless==5.1.0.95 playwright==1.66.1 psutil==7.2.2
# When chromium-headless-shell is missing from PATH
python -m playwright install chromium --only-shell
python sample.py "A cat on top of a suitcase." --seed 395600507 --out cat.png
python test.py
```

The sample is challenge index 00, first seed. It exports PNG and JSON. The default style is `perch`. Use `--style off` for Clarity or `--style box` to align rectangular bounds. The UI tests use the committed challenge hashes. Test mode exercises role reversal and verifies the same subject programs, background, guides, reset, inverse words and mobile layout.

## Recompute the evidence without neural models

```sh
python geometry.py
python diagnose.py
python sensitivity.py
python coverage.py
python masks.py
python relations.py
python final.py
git diff --exit-code -- final.json relations.json
```

The scripts use the committed per-image records. In each of the three sets, keys identify zero-based prompt and seed indices. The files ending in `_hashes.json` store the SHA-256 digest and activation flag, zero for the reference and original layout. Time arrays give milliseconds, process RSS in bytes, and peak CUDA allocation in bytes. The reference JSONL logs separate model timing from PNG writing. The trace offsets apply to each bounding box. The binding names the actual roles. All data needed to recompute the aggregate scores are included.

## Optional refit and prompt sampling

```sh
python ../anchor/coco.py
python fit.py
python holdout.py
python targets.py
python pairs.py
python natural.py
python build.py
git diff --exit-code -- model.json holdout.json fresh_targets.json pairs.json natural.json
```

The annotation downloader verifies the train/validation archive. The fit uses only training annotations and captions. The general draw checks the PartiPrompts source digest, [prior exclusions](exclude.json) and existing manifest. The resulting [holdout.json](holdout.json) SHA-256 is `84b380189455519e8985de5f566dcd3b465293c452b90a23b81a6a002253db9e`. The natural subset uses separate validation images, excludes exact training captions and retains the two COCO categories matched by a caption pattern. The reviewed support indices are explicit in [relations.py](relations.py).

## Repeat image generation and scoring

The CUDA environment is separate. The evaluator and reference never provide features or feedback to the heuristic renderer. Start with the built studio. The shell commands assume the thread limits from the first example.

```sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash fresh.sh
gpu/bin/python -u reference.py
gpu/bin/python -u reference.py --pairs
gpu/bin/python -u reference.py --natural
python trial.py --pairs
python trial.py --natural
python trial.py
for setname in paired natural fresh
do
    gpu/bin/python judge.py clip "$setname"
    gpu/bin/python judge.py detect "$setname"
done
python final.py --pixels
python relations.py
python masks.py --measure
python coverage.py --measure
python geometry.py
python gallery.py
python examples.py
python diagnose.py --draw
python review.py
```

[Setup](fresh.sh) fixes the reference revision and main inference libraries. SANA-Sprint uses one step, BF16 and synchronized CUDA timing. Each trial uses one offline Chromium session, rotates method order, and checks matching seeds, unchanged source objects and backgrounds, inactive images and reference hashes. The gallery checks the PNG hashes before downsampling. The extracted gallery HTML digest is `af7bcfbc62ae97e9118e78428c4198da5587b293f34b0ec1c77094d0e6210a4b`. Full images require regeneration except for the ten included in the five [edit archives](README.md).

## Blind review

Unzip [review.zip](review.zip) and open `review.html` offline for the reduced preview study. For a full-resolution study run `python review.py --full` after generation, then extract `full.zip` and open its HTML with the images folder in place. The study uses both seeds for each of 96 prompts. A new session randomizes order and balances left/right assignment within each corpus. A saved JSON file can be loaded to continue. Keep preview and full-resolution responses separate.

```sh
python review.py --score ratings.json
```

The score command requires a complete session and summarizes each question separately, counting ties as half a vote and omitting unsure answers. Intervals resample prompts within corpora for a single reviewer. They do not measure disagreement among reviewers. The hidden labels limit presentation bias, but style differences may make the source apparent. No human responses are included.
