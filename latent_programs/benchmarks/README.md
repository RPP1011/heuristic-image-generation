# DreamLite2 comparison

The goal is to match or exceed all eight **base** quality scores from [DreamLite2 Table 1](https://arxiv.org/abs/2612.12225v3) with the same frozen candidate. [Protocol notes](PROTOCOLS.md) and [machine-readable targets](targets.json) distinguish the base model from its mobile variant. The phone latency and memory results are separate measures. The eight scores have different units and are never averaged together.

## Starting scorecard

| Benchmark | DreamLite2 | Frozen sampler |
|---|---:|---:|
| GenEval | 0.75 | **0.00245** |
| GenEval2 | 66.3 | Unmeasured |
| DPG-Bench | 85.1 | Unmeasured |
| Qwen-Image-Bench | 46.0 | Unmeasured |
| ImgEdit-Bench | 4.05 | Unmeasured |
| GEdit-Bench | 7.40 | Unmeasured |
| REDEdit-Bench | 3.29 | Unmeasured |
| MoI-Bench | 0.72 | Unmeasured |

The goal remains open. This is the original [automatic sampler](../program.py) with the [frozen grammar](../run/grammar.npz), evaluated separately from the hand-programmed decoder. The [official GenEval summary](geneval/baseline/summary.txt) shows 5 correct images out of 2,212. GenEval equally weights the six category accuracies. The five matches came from three prompts. Detector matches in coarse textures can be false positives.

![Hand-authored programs beside four automatic samples](geneval/baseline/comparison.png)

A separate [paired reconstruction test](geneval/baseline/retention.json) found that 80 of 94 detectable target categories were still detected after coding actual 128px validation photographs. This is evidence that useful visual structure can survive the codec. It does not imply the sampler knows which codes to emit. The first research priority is to learn reusable object-scale codes and bind each modifier to the correct object.

## First milestone

Run the unchanged automatic sampler with all 553 official GenEval prompts, four outputs per prompt and an external detector. Preserve every output, including duplicates. The generator uses the project's original 128px grammar. DreamLite2 reports 1024px. This measures the starting point with the public GenEval protocol. The reference's exact evaluation environment and seeds are not public in Table 1.

[Reproduction and controls](geneval/README.md) include a contrast with manually composed programs. Neither manual bits nor evaluation metadata, class labels or detector outputs are available to the automatic sampler. The deep models used by the scorer play no role in image generation.

## Next experiments

1. **Learn an object representation.** Compare the current global layout lookup against region proposals from training photographs, retaining their shape, color, texture and surrounding context as inspectable fields. Measure natural-image reconstruction and detection separately. Check whether unseen instances can be assembled from reusable subregions instead of copying whole training examples.
2. **Bind words to regions.** Preserve token order, plurals, counts and attachment of modifiers. Test pairs of descriptions where only a single attribute or relation moves. Verify the intended regional change and stability elsewhere. Changing a random seed or producing any different output does not establish binding.
3. **Evaluate transfer before scaling.** Use disjoint development prompts and independent images. Freeze the generator, editor and sampling configuration before a full benchmark run. Preserve every prompt and seed. Check image editing on unchanged regions as well as target changes.

The current model has no general multi-reference generation interface. A missing modality, unavailable judge, different language split or different protocol must be reported alongside the affected result. Only full comparable scores count toward the goal.
