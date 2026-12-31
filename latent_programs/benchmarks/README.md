# DreamLite2 comparison

The goal is to match or exceed all eight **base** quality scores from [DreamLite2 Table 1](https://arxiv.org/abs/2612.12225v3) with the same frozen candidate. [Protocol notes](PROTOCOLS.md) and [machine-readable targets](targets.json) distinguish the base model from its mobile variant. The phone latency and memory results are separate measures. The eight scores have different units and are never averaged together.

## Scorecard

| Benchmark | DreamLite2 | Original sampler | Region atlas 01 |
|---|---:|---:|---:|
| GenEval | 0.75 | 0.00245 | **[0.58589](geneval/regions01/README.md)** |
| GenEval2 | 66.3 | Unmeasured | [39.64 AM / 6.81 GM](geneval2/README.md) |
| DPG-Bench | 85.1 | Unmeasured | [Generated, unscored](dpg/README.md) |
| Qwen-Image-Bench | 46.0 | Unmeasured | Unmeasured |
| ImgEdit-Bench | 4.05 | Unmeasured | Unmeasured |
| GEdit-Bench | 7.40 | Unmeasured | Unmeasured |
| REDEdit-Bench | 3.29 | Unmeasured | Unmeasured |
| MoI-Bench | 0.72 | Unmeasured | Unmeasured |

The goal remains open. The latest [region dictionary](../regions/README.md) uses COCO training labels and masks, a small English grammar and quantized photo regions. It creates a 1024 px canvas. The comparison changes supervision, geometry, resolution and appearance together. The gap to 0.75 is 0.16411 on GenEval. Both GenEval 2 aggregates are below 66.3. Six other scores are unknown. The [failure analysis](geneval/regions01/README.md) includes all 2,212 verdicts and replayable programs. The same frozen generator rendered all 800 GenEval 2 prompts, including 148 empty programs. The full [GenEval 2 analysis](geneval2/README.md) shows weak action and relation binding. A [separate LVIS development model](../regions/EXPANDED.md) has no benchmark scores.

The third column is the original [automatic sampler](../program.py) with the [frozen grammar](../run/grammar.npz), evaluated separately from the hand-programmed decoder. The [official GenEval summary](geneval/baseline/summary.txt) shows 5 correct images out of 2,212. GenEval equally weights the six category accuracies. The five matches came from three prompts. Detector matches in coarse textures can be false positives.

![Hand-authored programs beside four automatic samples](geneval/baseline/comparison.png)

A separate [paired reconstruction test](geneval/baseline/retention.json) found that 80 of 94 detectable target categories were still detected after coding actual 128px validation photographs. This is evidence that useful visual structure can survive the codec. It does not imply the sampler knows which codes to emit. The region experiment supplies labeled training masks to test one way to choose those codes.

## Original baseline

The initial run used all 553 official GenEval prompts, four outputs per prompt and an external detector. The evaluation retained every output, including duplicates. The generator uses the project's original 128px grammar. DreamLite2 reports 1024px. This measures the starting point with the public GenEval protocol. The reference's exact evaluation environment and seeds are not public in Table 1.

[Reproduction and controls](geneval/README.md) include a contrast with manually composed programs. Neither manual bits nor evaluation metadata, class labels or detector outputs are available to the automatic sampler. The deep models used by the scorer play no role in image generation.

## What remains

1. **Go beyond named cutouts.** The [cell transfer probe](../regions/README.md) copies parts from a second training image and preserves the host silhouette. It has no semantic part labels. Compare the current global layout lookup against region proposals from training photographs, retaining their shape, color, texture and surrounding context as inspectable fields. Measure natural-image reconstruction and detection separately. Check whether unseen instances can be assembled from reusable subregions instead of copying whole training examples.
2. **Test binding under realistic appearance.** The new parser handles simple counts and modifiers. In 288 of 297 color-binding failures the judge lacked at least one required detection. Test pairs of descriptions where only a single attribute or relation moves. Verify the intended regional change and stability elsewhere. Changing a random seed or producing any different output does not establish binding.
3. **Evaluate transfer before scaling.** Use disjoint development prompts and independent images. Freeze the generator, editor and sampling configuration before a full benchmark run. Preserve every prompt and seed. Check image editing on unchanged regions as well as target changes.

The current model has no general multi-reference generation interface. A missing modality, unavailable judge, different language split or different protocol must be reported alongside the affected result. Only full comparable scores count toward the goal.
