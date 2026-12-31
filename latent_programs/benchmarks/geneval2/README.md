# GenEval 2 preparation

**No score yet.** This is the same [region atlas](../../regions/README.md) and pinned 1024 × 1024 generator used on GenEval. GenEval 2 has a different distribution and judge. It asks 6,012 questions about 800 images. A prompt may contain no supported noun, yielding a plain background. Every output stays in the image set.

[Official data and scorer](https://github.com/facebookresearch/GenEval2/tree/a6e82d2289e8d418f27f0adee77908b07060eea3) are pinned by SHA-256 in [prepare.py](prepare.py). From `latent_programs/`, first materialize the region cache with the versions in the training notes. The generator gets the prompt and seed 42 only. All question and answer content is excluded. Use a fresh output directory for the first invocation.

```sh
export OPENBLAS_NUM_THREADS=1
python -m benchmarks.geneval2.prepare
python -m benchmarks.geneval2.prepare --verify
```

For the external judge, the upstream README specifies Torch, Transformers 4.57.0, Pillow, tqdm and SciPy. The scorer uses automatic device mapping, which requires Accelerate. Use a separate CUDA environment. The image paths in the map are relative to `latent_programs/`.

```sh
python cache/geneval2/evaluation.py \
  --benchmark_data cache/geneval2/geneval2_data.jsonl \
  --image_filepath_data cache/geneval2/image_paths.json \
  --method soft_tifa_gm --output_file cache/geneval2/scores.json
python -m benchmarks.geneval2.audit
```

The official Soft-TIFA AM and GM branches write the same per-question probability lists. Their aggregations differ. [audit.py](audit.py) requires a list per prompt and an entry per question and derives both aggregates from those values, without clipping. Keep the official score, environment, model revision, raw lists and coverage report together. The [DreamLite2 protocol notes](../PROTOCOLS.md) explain the remaining ambiguity around the published target.

## Saved outputs

The [programs and RGB digests](programs.jsonl) cover 800 of 800 prompts. Of these, 148 programs have zero layers and only the background. Each PNG was opened and checked against its generated RGB bytes. Program log SHA-256 was `03ff1ab4db281eabebf18b9403410dbc89604781a07a80c539ce12e30f1e38ea`. The image path JSON digest was `5866f46aaa2f0a2ecad8d08b647d21c2fe1436ac15eebeb02ce90f3e8e3f0d5a`. This is a generation record only.

An independent program replay matched all 800 logged PNGs byte for byte in RGB. The external [Qwen3-VL-8B-Instruct judge](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) is public and has 8,767,123,696 BF16 parameters. To pin it without changing the upstream evaluator, use a fresh cache for the judge. The snapshot downloaded from the default branch must resolve to the revision below. Set offline mode before launching evaluation so the branch pointer cannot advance.

```sh
export HF_HOME="$PWD/cache/geneval2/hf"
python - <<'PY'
from pathlib import Path
from huggingface_hub import snapshot_download
snapshot = snapshot_download("Qwen/Qwen3-VL-8B-Instruct")
assert Path(snapshot).name == "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
PY
export HF_HUB_OFFLINE=1
```
