# DPG mPLUG judge preflight

**Public files located. Runtime unverified.** [ELLA’s scorer](https://github.com/TencentQQGYLab/ELLA/blob/3c228f1dc6c4d3cad0a47493816151a419f14db3/dpg_bench/compute_dpg_bench.py) calls the ModelScope visual-question-answering pipeline with `damo/mplug_visual-question-answering_coco_large_en`. It does not pin the checkpoint or library revision. The following pins make a future run auditable, without claiming to reproduce an undisclosed paper environment.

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

The four small files were independently hashed. The weight hash is from repository metadata only. A header request to the international endpoint returned HTTP 200 and 2,989,186,229 bytes. The equivalent Chinese API request timed out. The same-name Hugging Face API returned 401. No weights were downloaded. Verify all hashes before loading. A local directory named exactly `damo/mplug_visual-question-answering_coco_large_en` under the scorer's working directory can pin the files without editing ELLA. Confirm the logged checkpoint path and inspect missing/unexpected keys because [ModelScope loads with strict=False](https://github.com/modelscope/modelscope/blob/b36da6591e34eae5a1b6ea46188bf0c86bc854e1/modelscope/models/multi_modal/mplug/modeling_mplug.py#L1856-L1886).

## Candidate constraints for a separate judge environment

Source and PyPI metadata checks only. Use isolated Linux x86-64 CPython 3.8 for the published [fairseq wheel](https://pypi.org/project/fairseq/0.12.2/#files), or 3.10 with a C++ toolchain for a source build. Use matched CUDA Torch packages. Keep the generator and audit in their own Python 3.10+ environment.

```text
pip==24.0 setuptools==69.5.1 wheel==0.43.0
torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2
modelscope==1.13.3 accelerate==0.28.0 transformers==4.37.2 timm==0.9.16
datasets==2.18.0 huggingface-hub==0.21.4 pyarrow==15.0.2 fsspec==2024.2.0
numpy==1.23.5 scipy==1.10.1 pandas==2.0.3 Pillow==10.2.0 yapf==0.40.1
fairseq==0.12.2 hydra-core==1.0.7 omegaconf==2.0.6 decord==0.6.0
librosa==0.10.1 numba==0.58.1 soundfile==0.12.1 opencv-python-headless==4.9.0.80
unicodedata2==15.1.0 zhconv==1.4.3 rapidfuzz==3.6.2
```

Install the packaging tools first. pip 24.1+ rejects the old [OmegaConf dependency syntax](https://pypi.org/pypi/omegaconf/2.0.6/json). The [VQA entry point](https://github.com/modelscope/modelscope/blob/b36da6591e34eae5a1b6ea46188bf0c86bc854e1/modelscope/pipelines/multi_modal/visual_question_answering_pipeline.py) eagerly imports OFA, including [speech dependencies](https://github.com/modelscope/modelscope/blob/b36da6591e34eae5a1b6ea46188bf0c86bc854e1/modelscope/preprocessors/ofa/asr.py), even though this is a still-image task. Newer Transformers and Datasets releases may drop private imports this implementation uses. Check `pip check`, actual pipeline imports and a one-grid smoke test before a full run. Save the resolved dependency lock and judge log. See [coverage caveats](README.md#upstream-omission).
