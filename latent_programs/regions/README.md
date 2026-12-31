# A supervised region dictionary

This experiment asks how far an explicit program can go if it has access to segmented examples. It makes a large concession to supervision. A COCO annotator supplies the object outline and name. The model fits a distribution over shapes for each name, looks up a quantized training example and renders a transformed version. It can combine objects in new ways. It does not discover the classes, synthesize new anatomy or infer which visual rules define a class.

The neural networks used for evaluation are external. The image path uses NumPy and Pillow. The fitted [index](../run/region_atlas.json) and the shared [256-pattern dictionary](../run/book.npy) are public. Rebuild the private appearance cache from the original sources. See [dataset and rights](DATA.md) before sharing any output.

## Fit and replay

Run from `latent_programs/` in Python 3.10. The reference used NumPy 1.23.5, Pillow 9.5.0, SciPy 1.10.1 and PyArrow 15.0.2. Use a separate environment from the other experiments. Allow about 20 GB for the training data plus working space.

```sh
python -m pip install numpy==1.23.5 Pillow==9.5.0 scipy==1.10.1 pyarrow==15.0.2 requests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m regions.sources
python -m regions.fit --materialize
python -m unittest discover -s regions
```

To refit the index as well, replace the materialization command with `python -m regions.fit`. That overwrites the index in the current checkout. The S3 URL in the downloader avoids a certificate hostname mismatch for the COCO vanity domain. The fit checks the official archive digest and reads only the training JSON.

1. Start from 118,287 COCO training records. Apply the project's deterministic image-ID holdout and a license filter (IDs 4, 7, 9 or 10). There were 17,973 eligible photos. Exclude crowds, missing polygons, sides below 21 pixels and areas below 900. This left 77,113 instances.
2. For each category, rank examples by visible area, box fill, fragmentation and contact with the frame. Keep up to 120 from distinct photos. Fit eight modes to 12 × 12 mask occupancies and log aspect using deterministic farthest-first seeds and 12 Lloyd iterations. Choose a representative near each center with a penalty for low quality. Cluster mass measures the shortlist, not prevalence in nature.
3. Join 640 chosen annotations to 628 photos across 40 pinned training shards. Check dimensions. Scale each crop to a 192-pixel long edge and round the short edge to a multiple of four. Extend foreground colors at the boundary, encode the crop with the earlier 4 × 4 codec and zero hidden cells. Store a packed binary silhouette. The cache used 2,630,278 bytes. Its SHA-256 is in the [manifest](../benchmarks/geneval/regions01/manifest.json).
4. Parse the prompt with [a small English grammar](language.py). Draw regions without replacement per mention, weighted by mass times quality. Fit a regular grid, handle a single directional relation for two layers, apply optional flips and adjust 5-bit RGB means. Keep the learned detail IDs and gains fixed during a tint. A gray background and soft shadows are procedural. Final 1024 × 1024 output includes resampling of the much smaller regions.

Unknowns can disappear or leave an empty background. The compiler caps a scene at 64 layers. Occlusions, coarse edges, grouped instances, mismatched lighting, missing parts, and scale errors are visible. The vocabulary is limited to 80 training categories and common aliases. A clear program does not imply that any stored region has just one meaning.

## Change an image program

```python
from regions.model import RegionModel

model = RegionModel()
image, p = model.generate("a blue vase to the right of a bird", seed=55)
image.save("cache/before.png")
p["layers"][0]["color"] = "amber"
model.render(p).save("cache/after.png")
```

The order of layers controls occlusion. Each has a source annotation, center and size in normalized canvas coordinates, color and horizontal flip. The label records the compiler's choice. To replace an object change its annotation too. [Control tests](test_model.py) cover exact replay, spatial relations, out-of-selection stability in an isolated color edit and unsupported nouns.

## Two independent experiments

These paths are excluded from the scored generator.

- [Photo editing](photo.py) selects a connected component by hue and optional side. `edit_photo(rgb_uint8, "make the left red region blue")` returns pixels, a mask and a trace. Only masked pixels receive shifts from the quantized color grid. It rejects ambiguous requests and cannot identify objects by name. Passing synthetic pixel tests gives no editing benchmark score.
- [Cell transfer](mix.py) matches silhouette cross sections monotonically, maps foreground quantiles and finds a connected seam. Each transferred cell keeps its donor RGB, pattern and gain together. `mix(model, "bird")` returns codes, a packed mask and a trace. The trace includes both annotation IDs and the exact source and destination coordinates of every copied cell. `replay(model, trace)` skips correspondence search.

### Does alignment help?

For the first representative of each of the 80 categories, transfer the upper 40% from the closest other representative in the category. The fitted seam replaced an average of 39.3% of visible area. Compare the host, aligned transfer and a fixed random permutation of exactly those transferred cells, all at 512 px. The separately loaded Mask2Former detector found the named class at confidence ≥ 0.30 in **70, 67 and 57** cases respectively. [All 80 records](graft_readout.json) include raw confidence scores. Aligned transfers gained 12 detections over shuffling and lost two. Relative to the original host they gained four and lost seven, including handbag, skis and tie.

This is a development diagnostic on the training dictionary. The detector has seen COCO, the silhouette stays intact and many scrambled interiors still pass. These results cannot demonstrate semantic part discovery, generalization or a GenEval score. To rerun after the [judge setup](../benchmarks/geneval/README.md), use the commands below. The optional figure uses DejaVu Sans and includes both gains and failures.

```sh
python -m regions.graft_probe
python -m regions.graft_probe --score
python -m regions.compare
```

## Expanded development branch

The [next model](EXPANDED.md) adds LVIS training regions with explicit provenance, separate word senses and local shading controls. Its training coverage and illustrative edits are reported separately from the original model's benchmark runs.
