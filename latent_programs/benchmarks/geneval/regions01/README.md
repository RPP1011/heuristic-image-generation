# Region atlas 01 on GenEval

This is the [supervised COCO region model](../../../regions/README.md). The [frozen index](../../../run/region_atlas.json) came from COCO training annotations. The 80 labels overlap the categories targeted by GenEval. This is a strong in-domain advantage. No evaluation prompts, condition lists, detector outputs or test examples are used to fit the index. The English parser takes its label list from the index. Only the prompt string and seed reach generation. The earlier tiny sampler did not have these masks, labels, layout rules or the larger output canvas. The difference in scores cannot isolate an effect of any one change.

## Reproduction

Use a fresh Runpod environment with `pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime` and run from `latent_programs`. Follow the [earlier setup notes](../README.md) for checkpoint hashes. Scratch disk on the measured run was 56 GB. The GenEval revision and SHA-256 checks are in [prepare_judge.sh](../prepare_judge.sh).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
bash benchmarks/geneval/prepare_judge.sh
python -m pip install pyarrow==15.0.2
python benchmarks/geneval/weights.py
python -m regions.sources
python -m regions.fit --materialize
mkdir -p cache/trial1
cp geneval/prompts/evaluation_metadata.jsonl cache/trial1/
python benchmarks/geneval/sample_regions.py
python benchmarks/geneval/sample_regions.py --verify
cmp cache/trial1/programs.jsonl benchmarks/geneval/regions01/programs.jsonl
bash benchmarks/geneval/judge_regions.sh
python benchmarks/geneval/report_regions.py cache/trial1
```

The [manifest](manifest.json) fixes generator files, dictionary, index, appearance cache, input metadata, environment and seeds. The program log has SHA-256 `ea4c6f791d28f6a94c0d60f6344b75f2deaa8a8d97a059bd4ea9d8b09089f803`. [Every program and RGB hash](programs.jsonl) was replayed on the worker. All RGB hashes also matched an independent CPU replay with Python 3.10.22, NumPy 1.23.5 and Pillow 9.5.0. A change of Pillow or numerical libraries can alter pixels.

The harness used all 553 prompts and seeds 42–45 for each. Native 1024 × 1024 RGB images were saved once and read back exactly. No reranking, duplicate removal or sample selection. Two processes ran the same unmodified evaluator on disjoint prompt folders on one RTX A6000. The combined path suffixes and metadata are checked against the original prompt sequence. External Mask2Former and OpenCLIP supply the judgments. The [reference protocol](../../PROTOCOLS.md) does not specify DreamLite2's exact seeds or judge builds.

To browse every verdict locally, materialize the private bank as above and run the following. The browser embeds downsampled JPEG previews. Only full-resolution PNGs were scored.

```sh
python -m regions.replay benchmarks/geneval/regions01
python -m regions.review benchmarks/geneval/regions01
# Open cache/region-review.html
```
