# DPG mPLUG judge preflight

**One official grid passed the runtime audit. Full result pending.** [ELLA’s scorer](https://github.com/TencentQQGYLab/ELLA/blob/3c228f1dc6c4d3cad0a47493816151a419f14db3/dpg_bench/compute_dpg_bench.py) calls the ModelScope visual-question-answering pipeline with `damo/mplug_visual-question-answering_coco_large_en`. It does not pin the checkpoint or library revision. The following pins make a future run auditable, without claiming to reproduce an undisclosed paper environment.

## Verified Runpod trial

On 2026-12-31 an NVIDIA A40 processed the first eligible archived grid, ID 0, under the pinned upstream evaluator. This is the earlier frozen region generator. The DPG judge is a separate neural model. The image passed the archived RGB hash check. The checkpoint loaded from the requested local path with all keys matched. The judge gave zero on each crop. The [independent audit](smoke/audit.json) reproduced all four scores and the mean from [40 answers](smoke/results_detail.txt). The [summary](smoke/results.txt) covers this single grid only. The full benchmark remains unscored.

[Runtime checks](smoke/runtime.txt) · [Scorer log with normalized line endings](smoke/judge.txt) · [Package versions](smoke/installed.txt). The first installation tried compiling bitarray 3.13.0 without a system C compiler. Pinning the 2.9.2 wheel fixed it. The job used a Python 3.11 slim controller and CPython 3.8.20 in the isolated judge environment. The controller staged only grid 0 plus the original complete program manifest, pinned questions and prompts. The checkpoint download and environment installation ran in parallel with verification before inference.

Runpod worker 46q6jtr74n7wvw started at 01:53:23.595 UTC and reported EXITED at 01:59:36 UTC. The 38 GB scratch worker cost $0.59 per hour, giving $0.0610 estimated compute including startup, installation, verification and transfer. Observed account balance decreased by $0.05213. Per-pod billing returned no records at shutdown. The balance delta may include other activity or delayed billing.

Recheck the committed transcript with `python -m benchmarks.dpg.judge replay` from `latent_programs/`. This loads only the pinned prompts, questions and audit records. It does not require a GPU or model weights.

## Model files

The [international repository listing](https://modelscope.ai/api/v1/models/damo/mplug_visual-question-answering_coco_large_en/repo/files?Revision=d4017fd3d07468f4bd07a55c5c87ebee72876452&Recursive=true) and [Chinese repository listing](https://modelscope.cn/api/v1/models/damo/mplug_visual-question-answering_coco_large_en/repo/files?Revision=daafdd491bff674bd55183c9be43e56abc4f4ac1&Recursive=true) report identical hashes for all five runtime files. The older Chinese tag `v1.0.0` also agrees. Use the following pinned international URL with `FILE` replaced by the filename.

```text
https://modelscope.ai/api/v1/models/damo/mplug_visual-question-answering_coco_large_en/repo?Revision=d4017fd3d07468f4bd07a55c5c87ebee72876452&FilePath=FILE
```

| File | SHA-256 |
|---|---|
| config.yaml | `ee1ca8b27e5e94b6b3a24d6101c9f9670e30e1808028de9f7fb66eedacfac9bc` |
| config_bert.json | `1d4d732051a51834b335cbb84ba8ecb809d4db8206facef1e1a8a114cea4433d` |
| configuration.json | `d4fd409ce7a5982ae7abdc80b04316734d5d95b7edfb898d6bf19f371d22a29b` |
| vocab.txt | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |
| pytorch_model.bin | `702b1fcb760b1a2bb4ab7f7b0d6f540aad438716f9fdb602f85e121d5a371332` |

The A40 run independently verified all five sizes and hashes, including the international checkpoint. The weight file is 2,989,186,229 bytes. A local directory named exactly `damo/mplug_visual-question-answering_coco_large_en` under the scorer's working directory can pin the files without editing ELLA. Confirm the logged checkpoint path and inspect missing/unexpected keys because [ModelScope loads with strict=False](https://github.com/modelscope/modelscope/blob/b36da6591e34eae5a1b6ea46188bf0c86bc854e1/modelscope/models/multi_modal/mplug/modeling_mplug.py#L1856-L1886).

## One-GPU runbook

The [controller](judge.py) uses the existing Python 3.10+ preparation environment. Only the evaluator and [runtime probe](check_runtime.py) use the legacy venv. The ModelScope [path check](https://github.com/modelscope/modelscope/blob/b36da6591e34eae5a1b6ea46188bf0c86bc854e1/modelscope/pipelines/util.py#L23-L42) recognizes a local directory containing `configuration.json`. The [pipeline builder](https://github.com/modelscope/modelscope/blob/b36da6591e34eae5a1b6ea46188bf0c86bc854e1/modelscope/pipelines/builder.py#L22-L40) skips the hub download for that directory. The controller stages this exact path under `cache/dpg/`.

Use an isolated Linux x86-64 pod with one GPU supported by [Torch 2.1.2](https://pypi.org/pypi/torch/2.1.2/json) and a CUDA 12.1-compatible driver, for example an A100. The [fairseq wheel](https://pypi.org/pypi/fairseq/0.12.2/json) exists for CPython 3.8 Linux x86-64. CPython 3.10 would require building fairseq from source. Python 3.8 has reached end of support. Keep the judge isolated from credentials and untrusted files. These [pins](requirements-judge.txt) cover direct requirements and compatibility-sensitive dependencies. Save the full resolved environment on the pod.

Run from `latent_programs/` with the [verified grids](README.md#generation) already in `cache/dpg/images/`. These commands assume `uv` is available to obtain the legacy interpreter. A system `python3.8 -m venv cache/dpg/venv` also works in place of the first command. Use pip 24.0 to accept the legacy [OmegaConf metadata](https://pypi.org/pypi/omegaconf/2.0.6/json). Keep the original Python active for the controller.

```sh
set -eu
uv venv --python 3.8 --seed cache/dpg/venv
J="$PWD/cache/dpg/venv/bin/python"
"$J" -m pip install pip==24.0 setuptools==69.5.1 wheel==0.43.0
"$J" -m pip install -r benchmarks/dpg/requirements-judge.txt
"$J" -m pip check
"$J" -m pip freeze --all > cache/dpg/installed.txt
"$J" benchmarks/dpg/check_runtime.py
```

The probe checks installed versions, imports the actual [VQA pipeline](https://github.com/modelscope/modelscope/blob/b36da6591e34eae5a1b6ea46188bf0c86bc854e1/modelscope/pipelines/multi_modal/visual_question_answering_pipeline.py), mPLUG and its CLIP module, and executes a CUDA kernel. The VQA entry point eagerly imports OFA and [speech dependencies](https://github.com/modelscope/modelscope/blob/b36da6591e34eae5a1b6ea46188bf0c86bc854e1/modelscope/preprocessors/ofa/asr.py), even for still images.

After that check passes, explicitly fetch the five pinned files (about 3 GB) and run one complete grid through the original scorer. Downloads are streamed to temporary files, checked for size and SHA-256, then hard-linked into the model directory. Use a local filesystem supporting hard links and symlinks. A retry reuses verified files. A corrupt existing file or extra model file causes an error.

```sh
python -m benchmarks.dpg.judge fetch
python -m benchmarks.dpg.judge smoke --python "$J"
grep -E 'checkpoint|IncompatibleKeys|matched successfully|Failed filename' cache/dpg/smoke/judge.log
```

The smoke run uses the first lexicographically complete grid, checks its saved RGB hash, requires the logged checkpoint path to match and audits all four crops. Inspect missing or unexpected model keys before spending time on the full run. Treat the smoke result only as a runtime check. Each run needs a fresh output directory. Preserve previous logs by moving the directory aside before a retry.

```sh
python -m benchmarks.dpg.judge score --python "$J"
cat cache/dpg/judge/audit.json
```

The controller launches the pinned script directly on one GPU with Accelerate mixed precision set to fp16. This is a local choice of process count. All four crops, question order, dependency handling and the [known upstream omission](README.md#upstream-omission) are unchanged. It verifies checkpoint bytes and archived grid hashes before scoring and checks the transcript after scoring because ELLA can swallow per-grid errors. Preserve `installed.txt`, the runtime output and both result directories. For a CPU-only check of this harness, run `python -m unittest benchmarks.dpg.test_judge benchmarks.dpg.test_dpg`. These tests do not establish compatibility of the judge environment or provide a benchmark score.
