# DPG-Bench preparation and audit

**Generation complete. No judge score yet.** The harness uses [ELLA revision 3c228f1](https://github.com/TencentQQGYLab/ELLA/tree/3c228f1dc6c4d3cad0a47493816151a419f14db3/dpg_bench) and checks SHA-256 hashes of the prompt mapping, CSV, README, evaluator and launcher. All 1,065 official prompt filenames match CSV item IDs. Thirteen prompt texts differ byte-for-byte from the CSV text field, so only the official prompt files supply generation text. Questions, keywords and dependencies never enter the generator.

The [generation manifest](manifest.json) and [programs](programs.jsonl) cover all 1,065 grids. An independent replay checked 4,260 tiles and every saved RGB grid. All four outputs were empty backgrounds for 460 prompts. There were 1,659 distinct RGB tile hashes. All duplicates and empty images are retained. These observations do not measure DPG-Bench accuracy. The [verified evaluator](JUDGE.md) completed one archived grid on an A40 and reproduced four crop scores from 40 answers. This only checks the environment and transcript. The full benchmark remains unscored.

## Generation

Run from `latent_programs/`. The first command verifies the pinned inputs and caches them in `cache/dpg/`. It requires Pillow. The unit tests use synthetic data only.

```sh
python -m benchmarks.dpg.prepare
python -m unittest -v benchmarks.dpg.test_dpg
```

To generate later, first restore the [frozen region assets](../geneval/regions01/manifest.json) in the recorded environment. Start with no existing `cache/dpg/images/` or program log.

```sh
export OPENBLAS_NUM_THREADS=1
python -m benchmarks.dpg.prepare --generate
python -m benchmarks.dpg.prepare --verify
```

The candidate receives just the original prompt and seeds 42 through 45. These seeds are a local reproducibility choice. All 4,260 native RGB views are retained. Each 2048 × 2048 PNG contains four 1024 × 1024 crops in row-major order, without gutters or resampling. The program log and manifest sit outside the image folder. Replay checks every RGB byte, per-tile program and hash.

## Scoring separately

In a compatible environment with Accelerate, Torch, ModelScope, pandas, NumPy, Pillow and tqdm, use the pinned ELLA evaluator and the upstream mPLUG VQA model. Record package versions and the exact mPLUG checkpoint revision. Upstream names the model `damo/mplug_visual-question-answering_coco_large_en` but does not pin its weights. Keep the result path outside the image folder. The supplied launcher enables four views, whereas the Python evaluator alone defaults to one.

```sh
cd cache/dpg
accelerate launch --num_machines 1 --num_processes 8 --multi_gpu --mixed_precision fp16 \
  dpg_bench/compute_dpg_bench.py --image-root-path "$PWD/images" --resolution 1024 \
  --pic-num 4 --vqa-model mplug --res-path "$PWD/results.txt"
cd ../..
python -m benchmarks.dpg.audit cache/dpg/results.txt
```

The audit checks question order, repeated question strings, exact lowercase `yes`, single-pass dependency gating, every crop score, grid mean and final mean × 100. It cannot authenticate the judge. The evaluator reports category diagnostics using only the final crop's ungated answers. Do not average those categories to reconstruct the headline result.

## Upstream omission

The CSV has 14,392 questions. The pinned script consumes the header and then skips the first data row. For `partiprompts97`, proposition 1 disappears. After writing the first crop's 18 answers, the scorer tries to access the missing parent, catches the exception and skips the grid. Expect **1,064 scored grids and 57,510 detail records** on an otherwise complete stock run. The audit requires those partial records and rejects any other omission.

For a separate diagnostic only, the audit accepts `--all-rows` if the judge was explicitly modified to remove the first-row skip. That variant would require 1,065 grids and 57,568 answers. Label it separately from the upstream score. The archived evaluator is never patched by this harness.
