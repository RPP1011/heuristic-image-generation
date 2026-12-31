# Which part of the latent space needs work?

The most useful next step is to **select a small set of regions that belong together**. A single reference point and a fixed size worked poorly. With the correct regions supplied, a few edits cover much of a subject and the decoder respects the selected boundary. A second detail code is useful for fidelity when extra storage is acceptable.

This is an exploratory study on 128 × 128 COCO photos. The generator, text model and official benchmark results are unchanged. These measurements concern reconstruction and local edits. They cannot tell us whether a short program can generate an unfamiliar scene from scratch.

## Try it

From `latent_programs/` with NumPy and Pillow installed, use your own photo and the checked-in [dictionary](../run/book.npy) and [affinities](../run/branch_affinity.npz). No dataset download is needed for this example.

```python
import numpy as np
from PIL import Image
from branches.editor import Edit

rgb = np.asarray(Image.open("input.jpg").convert("RGB").resize((128, 128)))
state = Edit.encode(rgb, second=True)
node = state.at(64, 64, cells=64)  # pixel coordinates and requested area in cells
state.shift(node, [10, -7, 7])     # signed steps in five-bit RGB
state.save("edit.npz")
Image.fromarray(state.render()).save("edited.png")

again = Edit.load("edit.npz")
assert np.array_equal(again.render(), state.render())
again.undo()
Image.fromarray(again.render()).save("before.png")
```

The [offline viewer](viewer.html) is a template. Build it with the instructions below. Click a cell, grow its region, then use **Keep region** to include it while selecting another. Adjust the color and inspect the underlying IDs. The slider preview uses one detail slot. **Copy JSON** exports the union once per cell. To replay a copied program saved as `program.json` on the same example, use the following code.

```python
import json
from pathlib import Path
import numpy as np
from branches.editor import Edit

program = json.loads(Path("program.json").read_text())
with np.load("cache/branches/display.npz") as examples:
    i, = np.flatnonzero(examples["ids"] == program["image"])
    state = Edit.encode(examples["rgb"][i])
state.apply(program)
state.save("edit.npz")
```

The source fingerprint binds the program to its original grid, tree, dictionary and optional residual. A saved session keeps the starting codes and merge order along with the signed deltas. Each undo removes one region shift. The node ID alone has no stable meaning across trees.

## Can the decoder express the image?

We measured the [decoder](decoder.py) on 1,942 internally held-out photos. Each 4 × 4 cell uses three five-bit means, an eight-bit pattern ID and a four-bit gain. A pattern adds the same spatial detail to all three channels. A second slot fits the residual with the same dictionary and can be disabled if it increases squared error. Rates count fixed-width code fields, excluding the shared dictionary, tree, history and container overhead.

| Encoding | Bits/cell | Pooled RGB PSNR ↑ | Mean absolute error ↓ | Mean luma SSIM ↑ |
|---|---:|---:|---:|---:|
| Existing dense grid | 27 | 26.71 dB | 7.18 | 0.916 |
| Local search after clipping | 27 | 26.79 dB | 7.10 | 0.917 |
| Two detail slots | 39 | 28.40 dB | 5.97 | 0.950 |
| Exact gray detail from source | — | 31.38 dB | 4.05 | 0.987 |
| Exact chromatic detail plus one slot | — | 28.29 dB | 6.03 | 0.922 |

The last two rows require source pixels and isolate types of error. The [per-photo results](../run/branch_decoder.json) show improvements in PSNR and luma SSIM for every photo with two slots. The 10th, 50th and 90th PSNR percentiles move from 24.26, 27.29 and 30.82 dB to 25.82, 29.08 and 32.84 dB. Outputs are rounded bytes. SSIM uses 7 × 7 valid windows on BT.601 luma. The local search examines the top three correlations, adjacent gains and nearby means. It cannot bound every possible encoder. Before clipping, correlation and nearest gain already minimize squared error under centered unit-RMS atoms.

How much of this depends on dense input? In the [sparsity check](../run/branch_sparse.json), keeping every color but only the strongest 512, 256 or 64 detail slots gave 26.24, 24.91 or 22.46 dB. Dropping all detail gave 20.79 dB. Keeping all detail and reducing color to 64 rectangular regions gave 17.92 dB with a fixed partition or 18.73 dB with adaptive splits. This separate experiment counts support or tree bits. It exposes the information carried by the 1,024 color triples.

## Can we specify a subject concisely?

[Affinity fitting](affinity.py) compares 2,853,920 four-neighbor pairs with an equal number of same-photo pairs displaced by 6–26 cells along one axis with wraparound. The color model bins RMS differences of the three means. The richer model adds reconstructed seam error, gain magnitude and gain ratio, smoothing each bin with 64 observations from the color estimate. [Grouping](tree.py) repeatedly merges adjoining regions according to mean negative log neighbor probability plus 0.01, multiplied by the square root of their reduced area. All 1,024 leaves and 1,023 merges are addressable. Fitting used no categories, masks or captions.

For [evaluation](study.py), 1,567 photos had a qualifying noncrowd instance. We took the largest by annotated area whose rasterized mask covered 4–65% of the grid. Eight of 16 pixels suffice to include a cell. Scores below are mean pixel intersection over union (IoU) with the polygon mask rendered at 128 × 128. Higher is better.

| Tree | Point | Point + true area | ≤1 region | ≤2 | ≤4 | ≤8 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed rectangles | .250 | .331 | .341 | .488 | .628 | .737 |
| Ward on adjacent colors | .292 | .431 | .475 | .613 | .725 | .803 |
| Learned color | .292 | .452 | .502 | .638 | .741 | .814 |
| Learned color, seam and texture | .246 | .352 | .397 | .545 | .675 | .775 |

The point is the deepest interior cell of the reference mask, a favorable simulated click. We take its ancestor closest to 64 cells in log area, or to the true size in column two. **All four budget columns use the answer mask** to [minimize cell classification errors](budget.py) with disjoint subtrees. This is a capacity test. It neither optimizes pixel IoU directly nor measures automatic selection. The original thresholded grid gives .893 IoU. Selecting every occurrence of the clicked pattern ID gives .018.

At a descriptive threshold of .70 IoU, the color hierarchy reached 51/1,567 from the point, 277/1,567 with one mask-assisted region, 1,023/1,567 with up to four and 1,398/1,567 with up to eight. Four regions recovered 81.1% of target pixels on average. Of selected pixels, 10.3% were outside the subject on average. See [aggregate metrics](../run/branch_study.json) and [individual trials](../run/branch_trials.jsonl). We selected color for the editor after this comparison. Future model selection needs a fresh split.

## Do repeated primitives have distinguishable roles?

We chose an anchor inside the subject and two other occurrences of the **same active pattern**, one on the subject and one outside. Their distances from the anchor differ by at most half a cell. The tree votes for the occurrence whose smallest shared ancestor with the anchor has fewer leaves. Ties receive half credit. The question is which occurrence belongs with the anchor.

On 49,945 triplets from 1,479 photos, averaging within each photo first, the [color tree](../run/branch_reuse_color.json) scored 64.2%, direct color proximity 62.5%, spatial proximity 52.6% and the [richer tree](../run/branch_reuse.json) 57.4%. Restricting to 4,567 triplets from 1,054 photos where the two RGB5 distances also differ by at most one unit gave 59.6% for the color tree and 50.1% for color proximity. The paired difference was +9.4 percentage points (95% photo bootstrap interval +6.8 to +11.8). This follow-up on the same split shows useful spatial context. It leaves substantial ambiguity and cannot establish that the primitive has a unique semantic role.

## Can we trust an edit?

[Tree coordinates](coordinates.py) store the root mean and the difference between child means at each split. Leaf counts determine the inverse. This reversible change of coordinates preserves every quantized color, pattern and gain. A shift updates the root and ancestor contrasts. The tree adds storage. It does not compress the grid by itself.

The [stability experiment](../run/branch_stability.json) changed a central 16 × 16 cell square across all 1,942 images. No direct edit changed pixels outside the chosen cells. The selected cells can still contain unwanted background.

| Operation | Exact cells after rendering and re-encoding | Exact undo from signed state | From clipped code | From re-encoded RGB |
|---|---:|---:|---:|---:|
| No edit | 95.7% | 100% | 100% | 95.7% |
| RGB5 shift (+6, −3, +4) | 82.0% | 100% | 85.2% | 75.4% |
| Raise active gains by two levels | 85.0% | 100% | 99.6% | 84.9% |

Agreement includes all five fields in the central square. Ignoring meaningless pattern differences at zero gain raises color round-trip agreement to 84.1%. Undo here means subtracting the requested edit and comparing with the original codes.

In a separate check on eight random photos from each of the [24 earlier visual groups](../scenery/README.md), we shifted the center region, rendered it, encoded it again and rebuilt the tree. With the [color tree](../run/branch_rediscover_color.json), 72/192 original node numbers now selected a completely disjoint region. Mean overlap was .585. Reusing the original point and area gave .933. With the [richer tree](../run/branch_rediscover.json), the corresponding values were 117/192, .347 and .888. Retaining the original tree preserves membership exactly by construction.

## Next experiment

Freeze the dictionary and score candidate unions of one to four regions from a click. Try persistence under resizing and color changes, contour continuity and recurring relative placements of adjacent parts. Fit from pairs of transformed photos with known correspondence. Compare against fixed area, color distance and Ward grouping on fresh photos, reserving human masks for scoring. Report subject overlap, off-subject edits, edit length and whether the same parts survive a second edit. Also check examples where the anchor and background share a pattern and nearly the same color.

## Reproduce

Run in `latent_programs/` using Python 3.11 and DejaVu Sans. This downloads 40 COCO training shards and the annotation archive, and rewrites the experiment outputs. The earlier scenery discovery is needed only to regenerate the 192-photo stability sample.

```sh
export OPENBLAS_NUM_THREADS=1
python -m pip install numpy==1.26.4 scipy==1.15.3 Pillow==11.3.0 pyarrow==15.0.2 requests==2.32.5
python -m regions.sources
python -m scenery.extract
python -m branches.raw
python -m branches.affinity
python -m branches.decoder
python -m branches.sparse
python -m branches.stability
python -m branches.study
python -m branches.reuse --limit 0
python -m branches.reuse --limit 0 --mode color
python -m scenery.discover
python -m scenery.samples
python -m branches.rediscover
python -m branches.gallery
python -m unittest discover
```

The COCO license filter (IDs 4, 7, 9, 10) and existing image-ID split gave 17,837 fit and 1,942 held-out photos. The RGB recovery step verifies every grid against the first encoding. Numerical library and image decoding differences may affect exact tree IDs. The viewer uses 36 random examples. The comparison sheet selects the 90th, 60th, 30th and 10th percentiles of four-region IoU among eligible viewer examples. Open `cache/branches/editor.html` and `cache/branches/comparison.png` locally.

[COCO 2017](https://cocodataset.org/) annotations © COCO Consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We resized polygons, rasterized them and derived selection and reuse measurements. See [photo rights and pinned sources](../regions/DATA.md). Photos, per-image grids and previews stay out of Git.

Runpod CPU worker `nz4fohyaz4gpon` ran 02:04:33–02:12:17 UTC on 2026-12-31 at $0.24/hour, including downloads, fitting and evaluation. The earlier A40 `j4t41taubjo8ug` ran 02:03:48–02:04:01 at $0.59/hour without training. Both reported EXITED. Combined compute is estimated at $0.033. Per-pod billing was still empty at verification. The CPU-window account change of $0.049 cannot be attributed entirely to this run. The 192-photo re-selection check and viewer validation ran locally.
