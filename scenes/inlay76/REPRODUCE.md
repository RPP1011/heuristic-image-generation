# Reproduce Inlay

Use a disposable Linux checkout of this branch, with Python 3.10.22 and the sibling scene experiments intact. Commands start inside `scenes/inlay76`. A complete rerun writes new timing, log and result files. Keep an untouched checkout for comparison.

## CPU verification

```bash
python -m pip install numpy==2.2.6 opencv-python-headless==5.1.0.95 pillow==12.3.0
bash checks.sh
```

[Environment](env.sh) extracts the Vista runtime, installs the existing surface dispatch in a local copy and links the earlier learned banks. [Archives](archives.sh) assembles the split files and checks their digests. [Checks](checks.sh) verifies frozen hashes, rebuilds five summaries, exercises the kit outside the repository, verifies that a part edit preserves other part records, and regenerates 112 primary and 32 follow-up CPU outputs against recorded SHA-256 hashes. It also checks that neural libraries were never imported by the scene generator. In a separate directory on the same host, training from the downloaded archives also reproduced the three collection hashes and the sampled prompts. PNG bytes can vary by native library and platform.

## Optional training from the original illustrations

The committed inputs suffice for rendering. For training, first install the CPU dependencies above. Download the original drawings and prompts, then rebuild all three collections. Use a fresh shell with the same working directory for each command block.

```bash
source env.sh
python -m pip install scikit-learn==1.7.2 scipy==1.15.3 resvg-py==0.6.0
python fetch.py
python data.py
python sample.py
python confirm_sample.py
python ../motif/targets.py
python fit.py
python learn.py
sha256sum -c frozen.txt
git diff --exit-code -- holdout.json natural.json confirm.json fresh_targets.json views.json learning.json
```

[Data](data.py) pins [Microsoft Fluent Emoji](https://github.com/microsoft/fluentui-emoji/tree/1ffb34c752ecf5d402f04cfb4b392c77f57c54bc), [Twemoji](https://github.com/jdecked/twemoji/tree/b6b55fef1e8636b540a6d016a4729ca8cdf2e60b) and [Noto Emoji](https://github.com/googlefonts/noto-emoji/tree/3f09871afd5de7289104b2feb6192f5c196af32a). The [download hashes](data.json) record the original archives. Twemoji and Noto came from the default branches. Fetching by commit changes the enclosing directory. The downloader checks their ZIP revision comments and the final check covers the raster and program data. [Fit](fit.py) retrains the shading forests from [Glaze](../glaze75/REPRODUCE.md). It also produces the flat Fluent illustrations. [Learn](learn.py) matches Unicode sequences across styles, excluding variation selectors. The raster archive for the Catalog control is included in two chunks. Only that control and the isolated-source audit require the two additional styles as pixels.

Each drawing uses up to ten palette clusters followed by connected components. Large concave regions split at thin bridges. Small marks are discarded. Up to 64 components survive per drawing. MiniBatchKMeans learns 128 soft 24 × 24 masks using the other families, with 24 maximum passes. Each held-out component selects the least squared error among eight orientations of every prototype. Larger components are composited first. The decoder applies a fixed alpha transfer function. Cross compares location, log dimensions and color, optionally reflects the second layout, greedily matches nearby regions once, and interpolates their boxes, masks and colors. The standalone kit contains only mask banks, programs, credits, browser code and decoding scripts.

[Sampling](sample.py) uses seed 7610513. It excludes exact previous captions and high token overlap with the stored history and sampled prompts. It excludes COCO training captions by exact text and prior COCO evaluation IDs. The broad sources are [DrawBench](https://huggingface.co/datasets/sayakpaul/drawbench/tree/9a5650ef674fce263b4217a2a523c4f64abc1ef8) and COCO 2017 validation. Spatial prompts come from [T2I-CompBench spatial validation](https://github.com/Karine-Huang/T2I-CompBench/blob/main/examples/dataset/spatial_val.txt), with 12 per direction in the main study. The [follow-up sampler](confirm_sample.py) uses seed 761103, excluding the main prompts and taking eight per direction. These are held out from the current generators' fitting and distinct from prior registered prompts. They share nouns, templates and sometimes near-equivalent meanings. Pretraining exposure for the reference and judges is unknown.

## Generate all images and measure time

```bash
source env.sh
bash archives.sh
python smoke.py
bash benchmark.sh
for method in joint glaze align catalog blocks inlay cross
do
  python latency.py "$method"
done
python isolate.py bake
```

The full CPU run launches one process per method. Latency uses separate sequential single-worker passes on the matched subset with an unmeasured CPU warmup. The reference times use corresponding calls during its original full run, including its first broad call, synchronized on CUDA. Both include PNG encoding and writing. Other host activity, CPU quota, different warmup conditions and a small timing sample limit precision. [Compare](compare.py) gives the observed host rate and timings. Changing hosts requires updating that metadata. Peak GPU bytes are PyTorch allocated bytes, excluding non-framework allocations.

## External reference and scoring

Use a separate CUDA virtual environment. Allow about 45 GB of working disk. Install DejaVu Sans, libatomic1 and chromium-headless-shell for the galleries. The [SANA-Sprint 1.6B 1024 checkpoint](https://huggingface.co/Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers/tree/19683c58b7ea290e55cedd8950ae1d86ada7ef96) runs at one step in BF16. Prompt text, image size and seed integers match the CPU requests. There is one reference image per prompt and seed. The models use different sources of randomness.

```bash
source env.sh
python -m venv gpu
gpu/bin/pip install -U pip
gpu/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
gpu/bin/pip install open-clip-torch==2.32.0 numpy==2.2.6 pillow==12.3.0
python -m pip install playwright==1.66.1
bash ../motif/fresh.sh
bash refs.sh
bash score.sh
python metadata.py
python compare.py
python results.py
python repeat.py
gpu/bin/python isolate.py judge
python isolate.py report
python studio.py
python view.py
python panel.py
python panel.py --report
bash confirm_ref.sh
bash confirm_run.sh
python follow.py --gallery
bash checks.sh
```

[Manifest](manifest.py) verifies dimensions, seeds, hashes, common background records and matched geometry for controlled variants. The separate [judge](judge.py) uses OpenCLIP ViT-B/32 with OpenAI weights. It ranks each correct caption within its own set and computes a LAION linear aesthetic proxy. Spatial scoring crops the two requested halves from the actual canvas, centers each on neutral gray, and tests the requested nouns. Order uses a positive sum of correct-minus-swapped margins. Both requires each margin above zero. Named requires both nouns ranked first in the test vocabulary. These metrics reward separation and can penalize genuine interactions. Faster R-CNN ResNet50 FPN v2 checks named COCO categories on the broad set. [Results](results.py) uses 10,000 percentile bootstrap draws clustered by prompt, stratifying broad retrieval by source. Intervals are descriptive and unadjusted for multiple comparisons.

[Isolation](isolate.py) bakes 4,260 unshaded object portraits on a common background. The recorded order is Fluent, Catalog, Blocks, Inlay, Cross. Each label uses seed 760113 plus its alphabetical index. The classifier ranks 852 texts of the form “a drawing of a …”. Its paired intervals resample labels. IoU compares thresholded alpha to the sampled design. Nearest-drawing RMSE uses 24 × 24 RGB in [0,1] against all 2,556 drawings and their reflections. The [duplicate check](repeat.py) uses 32 × 32 RGB over the 288 primary scenes for each method, counting distances below .05. It tests internal repetition. Neither check establishes absence of training-image memorization.

[Panel](panel.py) shuffles five columns separately on each first-seed spatial row with seed 76717. To repeat the review, score all six sheets before reading the key. Record five letters per row from left to right. Use M for a missing or unrecognizable subject, U for recognizable subjects in a wrong or ambiguous relation, C for recognizable subjects clearly placed in the requested direction. Treat people as a single class without grading age or gender. Ignore extra instances and aesthetic quality. The saved [ratings](ratings.txt) are the assistant's visual assessment. The report command tabulates those judgments. For an independent study collect new ratings from multiple reviewers.

The separate confirmation experiment compares Glaze, Align, Reflow, Pair and a new reference run on the 32 additional prompts. Reflow modifies existing two-layer plans when Align did not already intervene. Pair compiles the two phrases independently and uses the first named layer from each when possible. Both retain the earlier output on fallback. [Raw records](confirm_rows.json) and [independent scores](confirm_scores.json) support [the follow-up summary](follow.json).
