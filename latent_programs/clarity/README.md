# Can a different framing make the same object recognizable?

On a fresh development draw the external detector matched all requested instances in **116 of 240** revised renders, up from **97 of 240**. The change kept the appearance references, centers, flips, target colors and seeds fixed. It capped long sides at 45% of the canvas and used the [local shading rule](../regions/material.py). This reuses the original [3.01 MB model files](../run/model_size.json). The separate attempt to fit a less cluttered atlas did worse and is excluded from the revised candidate.

This is a diagnostic on the same 80 COCO labels with a new schedule of prompts and seeds. It does **not** count toward the eight benchmarks. The scored model and [benchmark scorecard](../benchmarks/README.md) are unchanged.

## What the test can tell us

The [development reader](readout.py) uses an external Faster R-CNN ResNet-50 FPN v2 trained on COCO, distinct from the GenEval judge. The generator never calls the reader or receives its predictions. Both the atlas and the reader use COCO training images, so they can share instances. The evaluator may be sensitive to object size, background and other nuisance features.

A hit requires a detection at confidence ≥ 0.50 with matching label and center inside the **generated** layer rectangle. Maximum-cardinality matching assigns a detection at most once. A scene passes if every target matches and no extra detections of requested classes remain. Other labels are ignored. This checks recognition under a supplied layout. It cannot establish correct interpretation of a prompt, color fidelity, realism or generalization beyond the atlas.

[Fresh results](../run/clarity_fresh.json) · [All 480 fresh programs, hashes and verdicts](../run/clarity_fresh.jsonl) · [Drawing protocol](confirm.py)

| Fresh draws | Original passes | Revised passes | Original hits | Revised hits |
|---|---:|---:|---:|---:|
| One object | 50 / 80 | 59 / 80 | 50 / 80 | 59 / 80 |
| Two objects | 37 / 80 | 42 / 80 | 112 / 160 | 122 / 160 |
| Colored pairs | 10 / 80 | 15 / 80 | 62 / 160 | 81 / 160 |
| Total | 97 / 240 | 116 / 240 | 224 / 400 | 262 / 400 |

The [revised model](framed.py) gained 25 passes and lost six. The mean paired change was +7.92 percentage points. A descriptive 8,000-draw scene bootstrap gave a 95% interval of +3.75 to +12.50 points. Prompts reuse object categories, seeds come from one fixed schedule and the detector was used for development. This interval does not account for those dependencies or model selection.

Smaller subjects leave more empty space. Mean absolute deviation of the coverage-weighted grid color from the target palette increased from 1.476 to 1.523 in 0–31 RGB units. This cannot establish whether a person would name the intended color. In scene 236 the sign's lettering is reversed. The revised program passes even though that error remains.

### A successful detection can hide a layout error

The two-object prompts use “beside.” The original parser left this relation unspecified, so the grid optimizer sometimes stacked the pair. Only 32 of 80 scenes had a larger horizontal than vertical center separation in both versions. **26 of the 42 revised passes** in this group were stacked. The gallery keeps those mistakes visible.

After scoring we added a separate [adjacency rule](adjacent.py) for two singular mentions linked by “beside,” “alongside,” “adjacent to” or “next to.” It keeps the original appearance codes, sizes and colors and sets a horizontal gap of 4% in mention order. Explicit directions take precedence. A [program check](../run/clarity_adjacency.json) found disjoint horizontal boxes in all 80 pairs and no layer changes on the other 160 scenes. These revised positions have **no** detector result and were not substituted into the tables.

## Earlier trials and failures

[Fit](fit.py) · [Isolation rule](isolation.py) · [Revised index](../run/isolated_atlas.json) · [Training diagnostics](../run/isolation.json) · [Initial readouts](../run/clarity.json) · [800 original comparisons](../run/clarity_scenes.jsonl)

We fit the alternative index on Runpod. Use the original training split, rights filter, 40 pinned image shards and [shape clustering procedure](../regions/README.md). Intersect with actual shard IDs. Score eligible regions using area, polygon count, image margins, the fraction of the box covered by the union of neighboring boxes and proximity of similarly sized instances of the same class. Reduce the penalty on slender outlines. No benchmark prompts, detections or masks enter the fit.

The fit kept 77,106 candidates and 640 final representatives, including 151 shared with the baseline. Average box overlap fell from 40.46% to 9.48%. Median foreground area fell from 42,247 to 26,701 pixels. Near-edge instances rose from five to 13 and multiple-polygon instances from 15 to 25. Overlap does not determine occlusion depth.

The initial [schedule](draw.py) uses 80 draws per group. Exact scene passes fell from 129 to 117 of 320, with 46 gains and 58 losses. The 95% paired interval was −10.0 to +2.5 percentage points. A separate [dominant material tint](tint.py) changed colored-pair passes from 14 to 13 of 80 on the original bank and 15 to 16 on the alternative. In both banks the mean color error increased.

[Same-draw interventions](../run/clarity_controls.json) · [320 additional programs and verdicts](../run/clarity_controls.jsonl)

* Scaling the original single-object sizes by 0.72 raised passes from 47 to 59 of 80. Halving them gave 63. This motivated the 45% cap.
* On the original 80 tinted pairs, disabling tint gave 45 passes compared with 14. This deliberately drops a requirement and serves only as a control.
* Keeping the requested colors but using [local shading](../regions/material.py) gave 17 passes. Mean color error fell from 1.642 to 1.435. The fresh comparisons did not reproduce the color-error gain.

## Reproduction

Use the [COCO source and license notes](../regions/DATA.md) and run from `latent_programs/`. The measured Runpod image was `pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime` with Python 3.10.11, Torch 2.0.1 and torchvision 0.15.2. The GPU was an A40, with 56 GB of scratch disk. Use a compatible x86 CPU for the pinned OpenBLAS setting. External detector weights are downloaded by torchvision. Detection uses CUDA, 640 × 640 images and batches of six.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m pip install numpy==1.23.5 scipy==1.10.1 Pillow==9.5.0 pyarrow==15.0.2 requests
python -m regions.sources
python -m clarity.fit --original
python -m clarity.draw
python -m clarity.readout
python -m clarity.controls
python -c 'from clarity.readout import main; main("controls.json","controlled.json")'
python -m clarity.confirm
python -c 'from clarity.readout import main; main("confirm.json","confirmed.json")'
python -m clarity.analyze
python -m clarity.contrast
python -m clarity.adjacent
```

To **replay the published programs** without fitting or judging, use `python -m clarity.fit --materialize --original` after downloading the sources. In the pinned environment, run the following. The gallery requires DejaVu Sans.

```sh
OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=1 python -m clarity.replay
python -m clarity.gallery
python -m unittest discover -s clarity
```

Open `cache/clarity/gallery.html` to filter all 240 fresh comparisons and inspect detector boxes, editable fields and exact scores. The [comparison figure](gallery.py) highlights two gains and two regressions selected after scoring. Previews are downsampled and stored locally. Appearance banks are rebuilt from the original licensed data.

The first draw stopped at a NumPy 1.23 weighted-average shape error. We flattened spatial dimensions and repeated the draw from the saved fit. An independent CPU replay on Python 3.10.22 initially differed on six shaded renders. Setting the OpenBLAS kernel to SkylakeX on the AVX-512 replay host reproduced all 1,600 RGB hashes, including 320 direct comparisons to the original renderer. Other CPU kernels can round differently. The original bank rebuilt in annotation order has a different ZIP digest from the previous image-order archive. The keys, shapes, dtypes and values match after sorting.

| Artifact | SHA-256 |
|---|---|
| Revised index | `b986685d6f30cfe05e98344f7db9981cdabe2c522617692fd5a600a4f27620bd` |
| Alternative private bank | `40da582d56c74bc4b548b45bc92764406fd8f6cd636f1ce7a14897c96b48919c` |
| External detector | `dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf` |

## Cost

The A40 was created at 01:19:02.738 UTC on 2026-12-31 and confirmed stopped by 01:28:01 UTC. At $0.59 per hour, 538 seconds corresponds to approximately **$0.088** compute. The observed account balance decreased by **$0.108210** during the interval. Another pod was active, so this account-wide change is not an itemized charge for the experiment. The per-pod billing query returned no records at publication.
