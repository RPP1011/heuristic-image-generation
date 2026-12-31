# Decoding a shape program into a 3D mesh

[Editable table GLB](table.glb) · [Decoder](mesh.py) · [Shared weights](../run/assembly_local.npz) · [128 diagnostic results](../run/assembly_mesh.json) · [Round-trip tests](test_mesh.py)

For the [new surface comparison](DISTANCE.md), use `--surface density_repair --sub 3` to favor connected meshes or `--surface repair --sub 3` for visible edits. Each export now includes a three-view PNG. The original defaults and results are described below.

![Two table poses and two held-out mesh examples rendered in Blender](mesh_preview.jpg)

**Use GLB for editing and OBJ for a combined surface.** The GLB stores five separate triangle meshes. Node names give the part index and density ID. Each node origin is its estimated parent contact, except the root at the scene origin. The nodes are independent. Parenting, mechanical constraints and a skeleton would require additional assumptions. The unposed OBJ uses a single density grid with no internal boundaries between touching high-density regions. It can contain several disconnected bodies. Scale is the normalized scene unit, with Y up.

## What produces the surface?

The source is an [exact-range program](LOCAL.md) and the frozen 64-pattern dictionary. Each program gives five placements and density IDs. We undo the axis permutation and square the stored square-root weights, smooth with a Gaussian of width .52 original grid cells, then trilinearly sample at four subdivisions per cell. Normalize to each piece's peak and extract a .20 isosurface by marching cubes. High values saturate at .40 so interpolating across the box face into empty space stops at the boundary. Separate GLB nodes use individual fields. For the OBJ, take their maximum first. This conversion has no access to a reference mesh or images. The point allocation bit affects the contact estimate but is unnecessary for drawing the surface.

This is a heuristic conversion of a **surface density** into occupied space. It can seal openings, thicken thin structures, create interior shells or leave gaps. In development case 545 the four matching supports were tied to prototype 16. All five fields exceed threshold throughout their boxes after smoothing. The boxes therefore explain almost all of the recognizable table geometry. The shaded materials are display choices. The selected support in the second render rotates around a sampled contact, with no collision constraint. The Blender preview centers each example independently.

## What survives export?

The table's combined surface has 19,968 vertices, 39,932 triangles, consistent winding and one connected body. When comparing the two GLBs after reloading them, the local vertices and faces of every node are identical. Only the transform of `part_0_shape_16` changes. The two held-out rows illustrate different failure modes. Row 1017 is connected with an incomplete lower structure. Row 1065 has two disconnected bodies despite closed surfaces. These are selected examples.

For a broader diagnostic, [mesh_eval.py](mesh_eval.py) checks the existing 128 exact codes from [the held-out range study](RANGE_PROTOCOL.md). Every fused mesh passed edge watertightness, consistent winding and positive signed volume checks. Only 46 had a single vertex-connected component. The maximum component count was nine. These checks do not certify printability or exclude self-intersections.

| Representation | Mean symmetric distance ↓ | 3D F1 at .08 ↑ |
|---|---:|---:|
| Original density samples | .0425 | .9015 |
| Area-weighted mesh surface samples | .0667 | .7464 |

Each representation contributes 2,048 points scored against the 1,024 reserved samples. The comparison includes the effect of changing the sampling distribution. The loss of accuracy is one reason to retain the point decoder. No fitting or additional Runpod spend was needed.

## Reproduce

From `latent_programs` with Python 3.12, the export uses the requirements files below and the checked-in weights. All examples write a JSON sidecar with code, part records, pivots, mesh properties and output checksums. The exporter writes a separate OBJ only for unposed examples. For a new program supply `--ranges` followed by 40 hex characters from an exact code. The same length is also used by incompatible PCA and regional codes.

```sh
python -m pip install -r joints/requirements.txt -r assembly/requirements.txt -r assembly/mesh_requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
folder=cache/assembly/mesh
python -m assembly.mesh --piece 0 --out "$folder/table"
python -m assembly.mesh --piece 0 --spin 0 0 -32 --out "$folder/tilted"
python -m assembly.mesh --ranges 0556eb396775f83363555ddea88c144909bd11a7 --out "$folder/heldout_1017"
python -m assembly.mesh --ranges 151f2695f61c29d79ca4d07a4a8049c5a13b0b67 --piece 2 --out "$folder/heldout_1065"
python -m unittest assembly.test_mesh
```

To recreate the gallery and diagnostic use Blender 4.3, DejaVu Sans and the pinned shards for scoring.

```sh
blender --background --factory-startup --python-exit-code 1 --python assembly/mesh_preview.py -- \
  "$folder/table.glb" "$folder/tilted.glb" "$folder/heldout_1017.glb" "$folder/heldout_1065.glb"
python -m assembly.mesh_board
python -m assembly.fetch
python -m assembly.mesh_eval
```
