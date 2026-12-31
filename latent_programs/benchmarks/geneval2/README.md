# GenEval 2 on the original region model

**Soft-TIFA AM 39.64 · Soft-TIFA GM 6.81 · Target 66.3.** Both are below the reference. DreamLite2 Table 1 does not identify its aggregation. These are two summaries of the same frozen outputs. Neither result establishes an exact reproduction of the DreamLite2 evaluation environment.

[All 6,012 raw question scores](scores.json) · [Coverage and diagnostics](breakdown.json) · [Shards, official scores and hashes](judge_manifest.json) · [Image programs](programs.jsonl)

All three unmodified evaluator processes exited successfully. A separate local replay checked the image hashes, shard order, question counts and each official group result. The raw lists preserve 408 values slightly above 1. The largest was 1.000000089401255, consistent with floating-point rounding in the sum of token scores. There was no clipping.

### Why the averages differ

For 608 of 800 images the judge gave at least one expected answer a score above 0.90 and another below 0.01. For example, a model can show an object but miss its action. The geometric mean penalizes that combination strongly. Its mean fell from 20.26 for three concepts to 0.91 for ten. Even the 652 images with at least one layer scored only 47.96 AM and 8.36 GM. All 148 empty backgrounds remain in the reported overall scores.

| Diagnostic question type | Questions | Mean score × 100 |
|---|---:|---:|
| Object | 2,025 | 48.31 |
| Count | 2,025 | 44.27 |
| Attribute | 1,214 | 28.48 |
| Position | 662 | 15.83 |
| Verb | 86 | 0.0013 |

The external judge can also be overconfident. On zero-based prompt 234 the output places a pink suitcase in the upper-left grid cell with five separate bicycle regions. The suitcase rests on none of them, yet the question about being on top of the bicycles scored 0.99929. The official result retains this verdict.

The model has no action representation. Adding nouns alone cannot fix the problem. Further development should test whether changing a relation or verb reliably changes who acts on whom while preserving identity. Use separate development data before paying for another full comparison.

### Runpod cost

The H100 was allocated at 00:32:15 UTC on 2026-12-31 and confirmed stopped by 00:47:38. At $4.39/hour the elapsed-rate estimate is **$1.13**. The three scorer processes took 480.4 seconds together on one GPU, approximately $0.59 of that estimate. The session included runtime startup, image replay and a separate [LVIS training fit](../../regions/EXPANDED.md) on the CPU. The prepaid balance changed by $1.03984 across the session. Another worker was active on the account, and per-pod billing returned no posted records when checked. The balance change cannot be assigned to this job. No DPG judge was launched.

### Method

This is the same [region atlas](../../regions/README.md) and pinned 1024 × 1024 generator used on GenEval. GenEval 2 has a different distribution and judge. It asks 6,012 questions about 800 images. A prompt may contain no supported noun, yielding a plain background. Every output stays in the image set.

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

The [programs and RGB digests](programs.jsonl) cover 800 of 800 prompts. Of these, 148 programs have zero layers and only the background. Each PNG was opened and checked against its generated RGB bytes. Program log SHA-256 was `03ff1ab4db281eabebf18b9403410dbc89604781a07a80c539ce12e30f1e38ea`. The image path JSON digest was `5866f46aaa2f0a2ecad8d08b647d21c2fe1436ac15eebeb02ce90f3e8e3f0d5a`.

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

## Reproduce the measured three-process run

We used one H100 SXM with 80 GB and the image `pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime` (image digest `sha256:f894dae26e1ee8557c544f9cfdb9dc011b1552bf3c1e656b422f2e221d380e40`). This separates the generation environment from the external judge. See the [package inventory](versions.txt). Use the pinned Hugging Face snapshot above after installing the following in the scoring environment.

```sh
python -m pip install transformers==4.57.0 accelerate==1.11.0 huggingface_hub==0.36.0 scipy==1.15.3 pillow==11.3.0
# Set HF_HOME and cache the snapshot as shown above before this step.
python -m benchmarks.geneval2.judge --workers 3
python -m benchmarks.geneval2.audit
python -m benchmarks.geneval2.report --viewer
# Open cache/geneval2/review.html
```

The [wrapper](judge.py) checks every 1024 × 1024 RGB hash against the published program log before invoking the original `evaluation.py` in three processes. It partitions by cumulative question count and checks each prompt's order, question count and score list. The contiguous prompt intervals are 0–364, 365–601 and 602–799, with 2,006, 2,003 and 2,003 questions respectively. The official GM of each group is independently checked. Scores are concatenated in original order and averaged across prompts. The three group averages have different denominators.

To audit a published score file without running the GPU judge, copy [scores.json](scores.json) to `cache/geneval2/scores.json` and run `python -m benchmarks.geneval2.report` from this repository's `latent_programs/` directory. This checks coverage against the pinned dataset. The optional viewer requires all replayed images. The table by skill in [breakdown.json](breakdown.json) weights questions equally and is a failure diagnostic only. The two overall metrics weight prompts equally.
