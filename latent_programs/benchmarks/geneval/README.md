# Frozen sampler on GenEval

Use the [official GenEval prompts](https://github.com/djghosh13/geneval/blob/af4902f24d3ca90ebbb446dd9891a59e0f82725f/prompts/evaluation_metadata.jsonl). The harness verifies their SHA-256 digest before using them. Only the prompt text and a fixed seed enter `Model.generate`. Native 128 × 128 RGB outputs come directly from `Model.decode`. There is no prompt rewriting, semantic template library, postprocessing, best-of selection, or training.

## First complete evaluation

The unmodified official scorer reported **0.00245** against 0.75 for DreamLite2. The [full verdicts](baseline/results.jsonl) cover all 2,212 automatic samples from all 553 prompts. [Official output](baseline/summary.txt) and an [independent completeness audit](baseline/audit.json) agree. The positives were three of 320 single-object images and two of 376 color images. Two-object, counting, position and attribute-binding scores were zero. The [manifest](baseline/manifest.json) records the generation phase before the judge was invoked. The ordered RGB digest matched the local run byte for byte.

This run used the public evaluation settings, original prompts, native 128px generation and no selection. The [DreamLite2 protocol notes](../PROTOCOLS.md) document the gap to 1024px and remaining differences in reproducibility. The temporary 32 GB Runpod worker ran about 11 minutes 41 seconds at $0.69/hour, an estimated $0.13 of compute before disk and billing adjustments. This includes setup and diagnostic checks. The worker was stopped after results were verified.

## Generate and verify

Run from `latent_programs/` with Python 3.10+, NumPy and Pillow. The first command fetches the pinned metadata once. For offline use, put the same file at `cache/geneval/evaluation_metadata.jsonl`.

```sh
OPENBLAS_NUM_THREADS=1 python benchmarks/geneval/generate.py
OPENBLAS_NUM_THREADS=1 python benchmarks/geneval/generate.py --verify
python benchmarks/geneval/collisions.py
```

The output folder defaults to `cache/geneval`. Use `--out DIR` with any of these commands to isolate another run. Generation requires a fresh `images/` subdirectory. Verification replays the frozen model and compares every RGB byte. Both modes verify all directory names, prompt metadata lines and samples. The manifest records code and checkpoint hashes, library versions, prompt provenance, task counts, and a SHA-256 digest of the concatenated RGB bytes in prompt and then seed order.

Each prompt receives the same four NumPy seeds, 42 through 45. This controls random variation across prompts. The upstream example seeds its own generator at 42 for each prompt and produces a batch. These RNG streams differ. The collision diagnostic counts distinct token sets and distinct outputs without consulting detector labels. None of the commands above measures GenEval alignment.

## Run the actual judge

Use the [official setup](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f#setup) in a separate CUDA environment, including MMDetection 2.x, Mask2Former and OpenCLIP. Set `GENEVAL` to that checkout at the revision above and `DETECTOR` to the checkpoint folder. Run these commands from `latent_programs/`.

```sh
python "$GENEVAL/evaluation/evaluate_images.py" "$PWD/cache/geneval/images" \
    --model-path "$DETECTOR" --outfile "$PWD/cache/geneval/results.jsonl"
python "$GENEVAL/evaluation/summary_scores.py" cache/geneval/results.jsonl
python benchmarks/geneval/check_results.py cache/geneval/results.jsonl
```

The last command checks the official output for full coverage, duplicates, metadata mismatches and boolean verdicts. It recomputes the macro average across six tasks from those verdicts. It cannot certify the origin or quality of the judgments.

## Local generation diagnostic

With NumPy 2.3.5 and Pillow 13.0.0, 553 prompts produced 2,212 images. The ordered RGB digest was `2f56c48c5c5c8356dd1008b2f368479de8a36c774c62941458c95c35d277b4ac`. Recheck the manifest if the sampler runs with another numerical environment.

The 553 prompts produced 543 distinct recognized token sets and 541 distinct groups of four ordered images. Only 390 individual images were unique. This is a limitation of the shared seeds, the finite layout bank and word lookup. For example, “a photo of four handbags” and “a photo of four microwaves” both reduce to the recognized words “four”, “of” and “photo”. They necessarily produce the same outputs for the same seeds. Every image stays in the evaluation set, including duplicates.

## Reproduce the Runpod evaluation

The reference run used an RTX A6000 and the image `pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime`. Start with a fresh scratch copy of `latent_programs/`. The first two commands install the judge and obtain the official checkpoints. The setup pins the evaluator source and checks the CUDA operators. The version of MMDetection comes from a wheel with the config in its `.mim` folder. The command passes that path explicitly.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MPLBACKEND=Agg
bash benchmarks/geneval/prepare_judge.sh
python benchmarks/geneval/weights.py
python benchmarks/geneval/generate.py
python geneval/evaluation/evaluate_images.py cache/geneval/images \
  --outfile cache/geneval/results.jsonl \
  --model-config "$(cat geneval/config_path.txt)" --model-path models
python geneval/evaluation/summary_scores.py cache/geneval/results.jsonl
python benchmarks/geneval/check_results.py cache/geneval/results.jsonl
```

The separately downloadable detector has SHA-256 `743b7d99015f1224c6d57fd4b14d04b15cc8ec72ae7ee7831e7c71d8873b7a54`. On slow connections `range_detector.py` can download this same file in ranges. The OpenAI CLIP archive is checked against the digest in its release URL. These neural networks serve only as external judges.

## What is failing?

![All four seeds for the matching object categories compared with hand-written programs](baseline/comparison.png)

The left examples are the separate hand-authored [decoder experiment](../../OBJECTS.md). The four columns on the right show automatic generation for the matching single-object prompts. They share the underlying learned 4 × 4 vocabulary, but use different program formats. The comparison illustrates what the current sampler fails to arrange. It does not isolate the contribution of a specific architectural change. Rebuild the figure after generation with `python benchmarks/geneval/compare.py` and Playwright with Chromium.

[Paired prompt checks](baseline/binding.json) show a structural limitation. Swapping the colors of the car and bus, the order of a dog and a chair, or which animal chases the other leaves the entire layout distribution unchanged. Removing word order during tokenization makes these pairs indistinguishable. Replacing one color or noun changed the distribution in the control pairs. Run `python benchmarks/geneval/binding.py` to replay them.

## Separate controls

These checks use independent folders. Neither contributes any images to GenEval.

- `controls.py` uses the four overlapping gallery examples and the bear photograph from the [earlier codec experiment](../../EVOLUTION.md), COCO 285. The photo is a positive control. The detector found the bear but missed the intended category of all four stylized examples. The bus was labeled as a train. A recognizability claim for a person viewing the gallery is different from detection by a model trained on photographs.
- `retention.py` loads the first 96 photos from the first validation shard of the pinned COCO mirror. For each image it uses the class of the largest annotation by area as the test label. It generates a pair consisting of the 128px RGB input and a reconstruction at the same resolution using the original frozen 4 × 4 codec. Labels never enter the encoder or decoder. This measures whether the default detector finds at least one instance of the requested class anywhere in the image. It does not check localization. The sample is small and includes repeated classes. It is neither an upper bound on generation nor an official benchmark.

To reproduce in the judge environment, keep the weights and the evaluator from above. The first diagnostic also requires `cache/examples.npz` from `measure_vocabulary.py`. The second needs PyArrow (15.0.2 in the recorded run).

```sh
python benchmarks/geneval/controls.py
python benchmarks/geneval/retention.py
for task in control_inputs retention; do
  python geneval/evaluation/evaluate_images.py "cache/$task" \
    --outfile "cache/$task.jsonl" \
    --model-config "$(cat geneval/config_path.txt)" --model-path models
done
python benchmarks/geneval/paired_results.py cache/retention.jsonl
```

The [96-photo diagnostic](baseline/retention.json) retained detection in 80 of the 94 photographs where the detector initially found the largest annotated category. It lost 14 and gained none. Two photos failed both checks. The detector can respond to structure preserved by this codec, while the coding loss is also measurable. Raw [paired verdicts](baseline/retention.jsonl) and [five separate controls](baseline/controls.jsonl) are included. These are validation fixtures only.
