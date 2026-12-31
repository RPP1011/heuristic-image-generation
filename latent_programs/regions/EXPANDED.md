# Development model with a wider vocabulary

The [region dictionary](README.md) depends on supervised segmentations. The new branch uses more named regions and a different color transfer. It has **no benchmark score**. The reported GenEval and GenEval 2 runs both use the original 80-category model. This branch continues to reuse transformed photo fragments. It does not learn object definitions from pixels.

## What fit on Runpod

The [LVIS index](../run/lvis_atlas.json) records all 1,203 classes, including those lacking enough usable photographs. [Source study](VOCABULARY.md) · [Fit](lvis.py) · [Text and rendering](expanded.py)

Start with LVIS v1 training masks. Require the matching COCO train2017 photo ID, filename and dimensions. Use the same project holdout and license filter as the COCO model. Check for actual image bytes before selecting representatives. Require at least two photos with acceptable instances per class. Use the same quality criteria and shape clustering as the earlier fit with up to eight representatives per class.

| LVIS tier | Total classes | At least two eligible photos | At least eight eligible photos |
|---|---:|---:|---:|
| Frequent | 405 | 402 | 365 |
| Common | 461 | 345 | 72 |
| Rare | 337 | 31 | 0 |
| All | 1,203 | 778 | 437 |

The initial attempt used official annotation IDs only. It selected 3,834 photos, of which 18 were absent from the pinned Parquet shards. Refitting after joining the 117,266 available image IDs reduced the eligible pool from 15,209 to 15,111. Padlock dropped below the two-photo minimum. The corrected fit found 71,540 eligible instances. The 4,787 resulting representatives use 3,823 distinct photos. The image join finished with zero missing IDs. One category may have fewer modes than source images.

The [expanded compiler](expanded.py) gives literal COCO class names priority and namespaces new annotation references. It adds 1,238 candidate surface forms covering 727 LVIS categories, some overlapping COCO. This is a lexicon size, not a count of reliably parsed objects. It withholds eight ambiguous surface forms including “bow” and “pan” from the LVIS alias table. The English parser still guesses inflections and does not infer word senses from a scene. Program layers record source image, dataset and original class. LVIS layers also record the WordNet sense ID.

## Color transfer

[Local shading](material.py) moves the median masked brightness toward the requested color. It estimates lost contrast with a five-cell neighborhood, restores some of that contrast and reduces chroma near clipped highlights and shadows. The learned detail index and gain in every cell stay fixed.

A [development check](material_probe.py) applied eight tints to all 640 original COCO regions, for 5,120 edits. The [results](material_summary.json) store pairs of errors in 5-bit grid units. The first is the mean absolute change in adjacent-cell brightness differences, weighted by the lesser coverage of each pair. The second is the mean absolute RGB difference between the masked average and the target palette entry. Both average edits equally.

| Mean error | Original tint | Local shading |
|---|---:|---:|
| Brightness difference change | 0.946 | 0.624 |
| Distance from requested RGB | 1.761 | 1.565 |

The averages hide a tradeoff. Navy's distance from the target increased from 1.261 to 1.767. Some pale tints still wash out structure. This check uses fitted regions. It cannot establish perceived quality, recognition, generalization or benchmark progress.

## Reproduce

Use the [region environment](README.md) with Python 3.10.22, NumPy 1.23.5, SciPy 1.10.1, PyArrow 15.0.2 and Pillow 9.5.0. Work from `latent_programs/`. The first two commands need the original sources. The LVIS command uses a distinct index and appearance file. Run without `--materialize` to fit the index again. Figure generation also needs DejaVu Sans.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m regions.sources
python -m regions.fit --materialize
python -m regions.lvis --materialize
python -m regions.material_probe
python -m regions.demo_expanded
```

The LVIS training ZIP SHA-256 is `334a4caa374030a7817cf050364525e910f7960f9b6968cef47cffbf3893f8ba`. Index SHA-256 is `76afc4a4e816f54a27c6ff2d0c34403dbcb10af77ddef5d42c22dc9b93203ef6`. The 18,069,412-byte private bank SHA-256 is `1bfe2f2ae1785673ed64b2d05bfb3d6b719a6a9b4f76dc8bf32daaa39e9f9e4f`.

LVIS v1 annotation data from the [LVIS project](https://www.lvisdataset.org/) and COCO annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes include filtering, clustering and rasterizing masks. Photographs have their own [source terms](DATA.md). The additional index contains 3,742 photos carrying license ID 4 and 81 carrying ID 7. Private pixel caches remain outside the repository. The earlier pattern dictionary uses COCO training photos that may overlap LVIS validation. No claim of independent LVIS validation is made.

## Inspect the edit

The [example programs](example_edits.json) log four illustrative two-object cases at seed 17. Run `python -m regions.demo_expanded` for the local comparison figure. The first column uses the original model and the middle uses the larger dictionary. The right column changes the first layer's tint. In all four, the edit changed pixels inside its target rectangle and zero pixels outside. This is a deterministic edit-locality check. An incomplete violin, the rear view of an owl and an unusually colored lemon show why an extra class entry alone is insufficient. None of these examples contribute to the benchmark results.
