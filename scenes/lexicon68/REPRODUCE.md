# Reproduce Lexicon

Use Linux and Python 3.10 with the other experiments in the same checkout. Start in `scenes/lexicon68` and work in a disposable checkout if rebuilding the model or archives. Reruns write into the current directory.

## Verify saved results on CPU

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
source env.sh
python -m zipfile -e logs.zip .
mkdir -p probe
python -m zipfile -e probe.zip probe
bash checks.sh
python route.py --report
python backtest.py --report
mkdir -p oracle
python -m zipfile -e oracle.zip oracle
python oracle.py report
```

`env.sh` extracts the frozen [Vista kit](../vista65/kit.zip), adds the dictionaries and links the five earlier asset banks. No neural dependencies enter the renderer. The checks validate input hashes, rebuild results from image-level logs, check 72 CPU renders against the recorded PNG hashes and exercise all six portable examples. A second working directory reproduced both trained dictionaries and the prompt hashes, regenerated the summary tables from logs and passed the playback checks. Library and platform differences can affect byte identity. Rebuilding `routes.json` by running `python route.py` also verifies each of the 384 selective renders against one of the two source arms.

## Fit the dictionaries and render new images

```bash
source env.sh
python data.py
python sample.py
python ../motif/targets.py
python fit.py
python taxonomy.py
python language.py
sha256sum -c frozen.txt
python support.py
bash benchmark.sh
python pack.py
for m in vista ancestry caption lexicon;do python latency.py "$m";done
python route.py
```

The data script checks SHA-256 digests of COCO's 2017 train and validation annotations, WordNet 3.0 and a human-readable copy of the LVIS v1 category list. The taxonomy builder parses the category list as literal data. It never imports the downloaded module. The caption learner uses only training captions and non-crowd instances covering at least 0.25% of their source image. It counts each phrase at most once per image, requires at least nine images per phrase and six joint occurrences, and keeps candidates with score ≥ 0.22. The full score and activation criteria are in [fit.py](fit.py) and [lexicon.py](lexicon.py).

The [sampler](sample.py) verifies the upstream [PartiPrompts](https://github.com/google-research/parti) TSV, excludes earlier recorded rows and COCO image IDs, excludes exact COCO training captions, and rejects near-duplicates of recorded tests by token-set Jaccard similarity. It uses seed 6808597. Prompt selection is separate from image generation. Training exposure for the reference model is unknown.

- **Broad** uses 48 PartiPrompts and 48 COCO validation captions. The target-label test covers only COCO captions where a named object or an alias is also annotated.
- **Pairs** uses 48 further COCO captions with two explicitly named classes and one qualifying instance per class. Half include a person. References are the original validation boxes.
- **Implicit** uses 48 further COCO captions that contain no recognized literal COCO class or base alias. One object occupies at least 5% of the original image by bounding box, and at least two other captions name it. At most five prompts share a target class. That target can be incidental or omitted from the supplied caption. It measures consistency with the source scene. A miss does not necessarily violate the prompt.

## Run the separate neural reference and evaluators

Install DejaVu Sans, libatomic1 and chromium-headless-shell for the gallery tests. Use a separate GPU venv with CUDA 12.4 compatible drivers.

```bash
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 numpy==2.2.6 pillow==12.3.0
python -m pip install playwright==1.66.1
bash ../motif/fresh.sh
bash refs.sh
bash score.sh
source env.sh
python results.py
python compare.py
python route.py --report
python metadata.py
python repeat.py
python view.py
python changes.py
bash probe.sh
bash oracle.sh
bash checks.sh
```

The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) uses one step, BF16, no prompt edits and the same seed integers. The CPU pipeline receives the original caption and performs its own internal rewriting. All scores use 1024×1024 outputs, without reranking. `manifest.py` checks seeds, dimensions, hashes and exact equality with the baseline where no rewrite applied. Allow about 45 GB of disk space.

## Separate diagnostics

- The selective policy was introduced after examining phrase traces from the benchmark. Its acceptance rule is fixed across sentences. With no eligible change it keeps Vista. Otherwise it uses the complete Lexicon program only when all proposals pass the rule. `route.py` verifies the equivalence by rerendering, then reads the corresponding image scores. It never chooses an image by evaluation score.
- `probe.sh` revisits the [44 background-only images](../contour67/coverage.json) from the previous experiment. OpenCLIP still ranks each against all 96 original prompts. These cases informed development. They are kept separate from the new samples.
- `oracle.sh` deliberately supplies information withheld from the benchmark. It runs Vista on each implicit caption with either the annotated category appended or a different category from a fixed permutation. The permutation preserves the frequency of every category, with zero correct labels. Both images are scored against the original captions and original target classes. Appending a noun can change scale, spacing, poses and backgrounds. This measures one specific intervention. It is neither a fair generation setting nor an upper bound on achievable accuracy.

## Interpretation

OpenCLIP ViT-B/32 ranks all candidate captions within each set. The aesthetic proxy uses the LAION linear head, and diversity is one minus cosine similarity between that prompt's two image embeddings. Faster R-CNN ResNet-50 FPN v2 checks requested categories at confidence ≥ 0.5. The geometry test requires both detections. It permits horizontal reflection, an error up to 0.35 of the larger object's extent in each normalized separation and up to a factor of two in the size ratio. The original photograph is one possible arrangement. A detector trained on photographs may miss drawn objects.

[results.py](results.py) reports paired differences and 95% percentile intervals from 10,000 prompt-cluster bootstrap draws. Broad and pair estimates preserve source and person groups respectively, except broad detection uses only its eligible subset. [support.py](support.py) resamples annotated images and compares the proposed COCO categories to non-crowd class presence in the source photograph. It excludes all current benchmark image IDs. Some validation captions here may have appeared in older experiments. The LVIS-only proposals have no equivalent labels in that test and are omitted from its fractions. The intervals are exploratory, without multiple-comparison adjustment.

The single-worker timing check includes program planning, PNG encoding and writing, and excludes initialization and a warmup. It checks every fourth broad prompt at the first seed. The Sprint sample uses the corresponding synchronized wall times including its first broad image. There was concurrent host work. See [compare.py](compare.py) and individual latency logs. Low-resolution duplicate detection uses all within-method image pairs, with 32×32 RGB root mean squared error below 0.05 on a 0–1 scale. It cannot establish training-set originality.
