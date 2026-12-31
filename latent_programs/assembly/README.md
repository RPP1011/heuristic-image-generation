# Can a 20-byte shape program discover editable parts?

[**Improve the mesh surface**](DISTANCE.md) compares learned margins with local repairs using the original weights. On 128 fresh objects the latter produced 95 connected meshes against 54 originally. [See the same edits from three views](distance.png).

[**Export a 3D mesh**](MESH.md) from a 20-byte program. Try the [editable GLB](table.glb) or inspect [four renders](mesh_preview.jpg). All 128 combined test meshes were closed but only 46 formed a single connected body.

[**Follow an edit across views**](PERSIST.md) compares carrying a stored program, fitting new pieces and preserving the original cuts. The [five-bit group command](EXPAND.md) raised visible whole-label edit IoU from .358 to .444 on 128 fresh objects against height thresholds on the same geometry. Keeping the source program with that command scored .474.

[**One shared vocabulary of movable parts**](LOCAL.md) preserves exact 32-grid part bounds in 20 bytes. On 128 new objects it reached 70.1% silhouette overlap against 67.0% for PCA. The [table edit](supports.png) shows one instance rotating while the other three stay fixed. Independent part matching remains weak.

[Inspect the weights and remove one table leg](BUDGET.md) · [Rotation and edit transfer](ROTATION.md) · [20-byte recognition and drawing test](MEMORY.md)

**What is stored?** Four distinct prototype choices control four corners of one held-out table. Resetting those choices lowers its silhouette overlap from .814 to .675. [The weight audit](USAGE.md) shows why average use is a poor guide to the importance of a specific choice. A separate 15-byte shape plus five-byte identity signature improves recognition on fresh synthetic views at nearly unchanged mean overlap. Both remain experimental.

**Two inference changes helped.** A [check for detached pieces](CONTACT.md) reduced disconnected foreground pixels from 2.16% to 1.68% in generated images at matched code distance. [Adaptive upright cuts](REPLICATION.md) increased part selection overlap from .432 to .552 on 128 fresh identities. These rules reuse the same weights and improve specific behaviors. Neither establishes reusable semantic parts.

![One editable generated shape viewed from three cameras](move.png)

## Original learned regions

**The original tree failed both tests.** A tree of learned regions improved silhouette overlap over a fixed grid by 1.7 percentage points on 128 unseen identities. It trailed an equal-length linear code by 4.2 points. Clicking a learned region selected the intended part about as well as selecting nearby points. Both [criteria for scaling](PROTOCOL.md) failed. We stopped the paid pilot.

This extends the [calibrated image generator](../stills/README.md) to previously unseen shapes. The question is whether the vocabulary learned on other objects can generate plausible views and expose useful edits without fitting a new model per object. These are geometry-assisted, single-object stills in a supplied canonical frame. They do not test RGB-only discovery, natural texture, motion, free text or learned camera control.

[Weights](../run/assembly.npz) · [Test cases and traces](../run/assembly_test.json) · [Validation](../run/assembly_val.json) · [Reference-free generation](SAMPLING.md) · [Edit protocol](EDITS.md) · [Cameras](RENDER.md)

## Generate without an image

From `latent_programs`, use Python 3.12 and the checked-in weights. No HDF5 files are needed for these commands. The gallery uses DejaVu Sans.

```bash
python -m pip install -r joints/requirements.txt -r assembly/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m assembly.sample --gallery-only
python -m assembly.replay --attached 39045 --piece 2 --shift 0 6 0 --out cache/assembly/moved
python -m assembly.replay --seed 123 --out cache/assembly/base
python -m assembly.replay --seed 123 --set 3=9 --paint 01
python -m assembly.replay --hex 8341eeb01f970000f01d2b0002d0002501bfec17 --paint 01 --out cache/assembly/first
```

Look in `cache/assembly` for the PNGs and JSON traces. Each strip shows the same 3D program from three cameras. The namespace is positional. Slot 3 follows tree path `00011`. Changing its option from 30 to 9 in the seed example changes 160 field cells, all inside that leaf. The sampler redistributes a fixed budget of points over the entire field, so pixel changes can occur elsewhere. Painting prefix `01` addresses slots 8 through 15 together. Recoloring leaves geometry fixed. The last command replays test identity 0 and paints 405 of 2,048 points.

The following draws all use the learned decoder, including the training-code control. Each pair of views shares a single program. Conditioning each choice on earlier ones improved nearest test silhouette overlap from .562 to .602 over independent choices. Of 128 conditional draws, 126 differed from all training fields. The detached fragment in the second row illustrates a missing constraint on how regions connect. [Sampling details and limitations](SAMPLING.md)

![Eight uncurated draws per policy from two cameras](samples.png)

## What the model learns

1. **Fit.** From six simulated depth images per training object, collect visible bins on a 32³ grid, smooth and take the square root. Split 8³ coarse blocks recursively by the second eigenvector of a graph Laplacian. Affinity increases with positive correlation of surface presence across objects and decreases with spatial separation. Each balanced split gives two children. Each of the 32 leaves learns 32 byte-quantized prototypes with K-means. The dictionary is 1 MiB. Each shape selects one five-bit option per leaf. The published archive also contains the partition, training codes and both controls.
2. **Infer from silhouettes.** Use two perpendicular 32 × 32 binary views to estimate a density by multiplying outlines and normalizing mass by height. Initialize each region with the nearest prototype. Reconsider every slot three times, holding the other 31 fixed. The cost combines projected silhouette error with a penalty for departing from the initial density estimate. The trace gives sweep, slot, old option, new option and cost decrease. Selection sees no test depth or third view.
3. **Render.** Sample 2,048 points deterministically from the fourth power of the field. The same [still renderer](../stills/surface.py) projects the result in all three oblique views with a fixed depth-dependent color. There are no pasted images or hand-built object shapes. Positions in the canonical volume supply the correspondence across cameras. No new transformation is learned here.

## Held-out results

The [pinned ShapeNetPart mirror](https://huggingface.co/datasets/larryshaw0079/ShapeNetPart/tree/005709c8d65118ac332bafcf511a91ff339d57ff) supplies 2,048 training shapes from train0. We used 24 validation identities to choose search settings, sampler and tree depth for the primary click test. We took the first 128 eligible test0 identities after excluding duplicate file stems within and across shards. Test row 37 overlapped the training set. There are 11 represented categories with uneven frequency. Neither categories nor segmentation labels enter fitting, inference or generation. The original points supply synthetic observations and evaluation references.

Scores average views within each identity and then identities equally. Higher silhouette IoU and F1 at .08 are better. Lower symmetric mean nearest-point distance and full-frame RGB error are better. The shared gray background dilutes RGB error.

| Method | Silhouette IoU | 3D distance | 3D F1 | RGB MAE (0–255) |
|---|---:|---:|---:|---:|
| Uncompressed two-view estimate | .672 | .0430 | .900 | 2.76 |
| Nearest training exemplar | .691 | .0467 | .854 | 2.65 |
| Grid, initial lookup | .597 | .0611 | .761 | 3.42 |
| Grid, refined | .614 | .0577 | .793 | 3.37 |
| Learned regions, initial lookup | .611 | .0566 | .789 | 3.24 |
| Learned regions, refined | .631 | .0536 | .814 | 3.20 |
| Quantized PCA | .673 | .0455 | .872 | 2.69 |

The two trees and PCA each use 160 bits per object. The exemplar control needs the full library and the silhouette estimate bypasses compression. Refinement improved the learned tree by .0196 over initial lookup. It beat the refined grid on 85 of 128 identities, with a paired 95% interval of [.0094, .0246] for the mean gain. Against PCA it won 26 times, with interval [−.0516, −.0325]. The refined tree produced 123 programs absent from the training set. Changing eight slots at the median does not imply that the resulting shapes are valid.

**Is the encoder the problem?** In a [separate diagnostic](../run/assembly_capacity.json), we gave every method the field from all six depth views. Each region could choose its least squared-error prototype directly. IoU improved to .675 for learned regions, .657 for the grid and .694 for PCA. Learned field squared error fell from 250.1 to 151.7, still above PCA at 100.1. This isolates a limitation of the vocabulary under a field loss. It gives no upper bound on render IoU.

**Are the regions parts?** We simulated a favorable click using each eligible reference segment and evaluated selection on the reference cloud. At the four-group cut, mean selection IoU was .4470 for learned regions, .4469 for an equal-size neighborhood and .4294 for the grid. The learned advantage over nearby points had a paired interval of [−.0214, .0212]. Finer cuts lost to the neighborhood. An oracle choosing any union of groups reached .649 with access to the answer. [Paired comparisons and replay codes](../run/assembly_edits.json)

For identity 0, the painted region remains at one end of the vehicle across cameras. The intended segment spans much of the body. Keeping the same points colored is easy once geometry is fixed. The difficult step is identifying which points belong together across different subjects.

## Reproduce the comparison

```bash
python -m assembly.fetch
# Optional refit in a separate Runpod checkout. This replaces run/assembly.npz.
# timeout 355 bash assembly/job.sh
python -m assembly.bench
python -m assembly.bench --confirm
python -m assembly.capacity
python -m assembly.intervene
python -m assembly.board
python -m assembly.sample
python -m unittest assembly.test_program assembly.test_render assembly.test_edits
```

The fetch checks [hashes](hashes.json). The board regenerates `cache/assembly/comparison.png` at fixed ranks. The intervention panel shows the first six eligible cases in `cache/assembly/edits.png`. All data and reference renders stay local. The [frozen checksums](PROTOCOL.md) identify the evaluated weights and inference code. Refitting may differ with BLAS and CPU implementations.

Runpod used a single cpu5c instance with 8 vCPUs and 16 GB RAM, Python 3.12 slim, three BLAS threads, a 355-second command limit and a nine-minute automatic stop. Creation request to confirmed exit took 82 seconds at a listed $0.28/hour, approximately $0.0064 for compute. Actual billing may differ. Evaluation and replay ran locally. No GPU was needed.

**Open question.** Share prototypes across positions in local coordinates and give each child an explicit attachment to its parent. Compare against the position-specific tree and PCA at equal program length, including the cost of the attachments. Check whether moving one attachment preserves the rest of the shape and improves edit selection on fresh identities before increasing compute.
