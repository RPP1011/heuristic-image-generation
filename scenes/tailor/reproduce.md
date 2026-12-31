# Reproducing Tailor

Check out [experiment/tailor](https://github.com/RPP1011/Heuristic-Learning/tree/experiment/tailor) with the sibling experiments. Run commands from `scenes/tailor` in a disposable checkout. The benchmark writes local files.

## Editor

The [offline download](costume.zip) includes all four non-neural policies. Extract the file and open `costume.html`. The selector starts in Costume mode. Switch it to Tailor to try the main comparison. The generator is offline, including the image decoder.

The Python standard library is sufficient to rebuild both editions. [Perch](../perch/perch.zip) contains the original studio and scene planner. [Actors](../actors/reproduce.md) documents the two compressed chunks and image credits. The builder checks hashes for both inputs.

```sh
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python build.py
python costume.py
sha256sum tailor.html costume.html
```

| File | SHA-256 |
|---|---|
| tailor.html | `776033b7165f49d919ede2d7e92cf46799a07c198ca8674ffc8bc8d133127a5a` |
| costume.html | `3e15ba17ef3d07624d214507f8ab23a278dbbc2996affe854c29f6e11666337c` |

## Render a prompt

The study used Python 3.10 on Debian 12, Chromium Headless Shell 156.0.8078.159, libatomic1 and DejaVu fonts. Pixel hashes can change with the browser or fonts. If `chromium-headless-shell` is absent from PATH, install the Playwright browser with `python -m playwright install chromium --only-shell`.

```sh
python -m pip install numpy==2.2.6 pillow==12.3.0 playwright==1.66.1 psutil==7.2.2 opencv-python-headless==5.1.0.95
python sample.py 'A man standing beside a bicycle.' --seed 874 --out drawing.png
python sample.py 'A woman sitting on a bench.' --style words --seed 874 --out bench.png
python test.py
python prior.py
python examples.py
```

The CLI writes an image and a program. The modes are `perch`, `whole`, `tailor` (default) and `words` (Costume). The JSON includes the source credits and global and local pose controls. The [example archive](example.zip) contains the full-size bicycle result and credits. The [test](test.py) checks eleven original Perch replays, zero adjustment equivalence to Whole, five adjustment values, reset, mobile layout and three prompts without people. The [retrospective check](prior.py) tests the original 40 person cases against the previous study's stored hashes.

## Audit the measurements without a GPU

```sh
python final.py
python analysis.py
python contrast.py
python broad.py
git diff --exit-code -- final.json analysis.json contrast.json broad.json
```

Broad files use the prefix `fresh`. The person-focused set uses `focus` and the follow-up uses `words` with the same focused prompts. Image keys give the prompt index and seed index starting from zero. Each hash record has a PNG SHA-256 and the number of planned figures, zero for the reference. Timings store wall milliseconds, host RSS bytes and peak CUDA allocation. The reference JSONL files also record seconds before PNG export. The image scores, detector confidences, boxes, keypoints and subject selections are provided. Use [report.py](report.py) for the paired cluster bootstrap.

## Recover training terms and test prompts

```sh
python ../anchor/coco.py
python costume.py --fit
python holdout.py
python targets.py
python focus.py
git diff --exit-code -- terms.json holdout.json fresh_targets.json focus.json
```

The [broad sampler](holdout.py) verifies the PartiPrompts source and draws 48 prompts across categories plus 48 COCO validation captions. The expected broad file SHA-256 is `fe933feb8dff1f57393c8db1cc1270690ae5a0b780d16edf703adf7c965fa423`. The [exclusions](exclude.json) extend the previous study with its broad and focused sets. COCO rows exclude exact training captions. Image IDs and text are disjoint across the two new sets. Person prompts require a person label and a matching word, plus an annotated named object for the first 64. The selector never receives the validation image or labels.

## Regenerate all images at 1024 × 1024

SANA-Sprint and the evaluators use a separate environment. A GPU with at least the measured memory plus headroom is needed. The first run fetches model weights.

```sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0
bash fresh.sh
gpu/bin/python -u reference.py
gpu/bin/python -u reference.py --focus
bash run.sh
bash words.sh
python broad.py --sheet
python gallery.py
python check_review.py
```

[fresh.sh](fresh.sh) pins the reference revision and inference stack. The commands above run sequentially. In the recorded run the three-worker focused CPU trial, editor tests and replay audit overlapped the focused reference run. To mimic that schedule, launch `python -u trial.py --focus > focus-running.log 2>&1 &` alongside the second reference after the first finishes. The driver recognizes the log and waits for completion. Use a clean directory without a stale log. The follow-up CPU generation overlapped primary GPU evaluation. Only broad generation timings are used to compare methods. All heuristic methods render on CPU.

The [gallery builder](gallery.py) checks all 1,536 original hashes and packs 256 px previews. Original PNGs beyond the example are regenerated locally. [review.py](review.py) builds a separate pairwise review, using only the 96 broad prompts and two seeds. Each side is a different method, position is balanced per corpus and prompt order is shuffled. Keep the seed with the exported ratings. Use a distinct seed for each reviewer.

```sh
# Use the included gallery for a 256 px preview
python review.py --seed 740325
# After regenerating the original PNGs, prefer full resolution
python review.py --seed 740325 --full
# Open review.html, save the ratings file and pass its path here
python review.py --tally votes-740325.json
```

The page hides method labels in its interface. Styles and source inspection can reveal identity. Ties count as half, skipped and missing items are omitted. The tally reports each criterion separately and accepts partial sessions. Keep low-resolution and full-resolution sessions separate. The UI test checks both resolutions and discards its temporary download. No human judgments are included.