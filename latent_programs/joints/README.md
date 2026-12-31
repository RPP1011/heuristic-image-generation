# A moving part and a 12-byte command

**Four calibrated depth views in each of two positions were the smallest set tested that reliably beat translation alone.** A folding chair, scissors, oven and refrigerator all yielded movable components without object names or annotated joints. The utility knife failed. This small simulation study assumes one rigid moving component, a stationary base, a common coordinate frame and depth in known units. It does not establish a minimum for ordinary RGB video.

[Protocol](PROTOCOL.md) · [Per-object measurements](../run/joint_results.json) · [Transfer to unused cameras](../run/joint_transfer.json) · [Interactive viewer source](player.py)

![Per-object comparison including the utility knife failure](errors.png)

Two follow-ups test [moving regions from calibrated RGB alone](PHOTO.md) and [nested controls for several independently moving parts](../tree/README.md).

## How much data helped?

Use the [PARIS/SAPIEN subset of the ArtGS archive](https://huggingface.co/datasets/YuLiu/ArtGS-Dataset/tree/a61f7f5b8ce7e95ca8baf0c25952e36e6bed1c00). Develop on a laptop and a sliding drawer. Freeze the method before evaluating the remaining eight objects. Each new object requires its own two-state observations. This tests whether the same inference algorithm works on new objects. It does not predict a joint from a single rest image.

| Depth views per position | Total depth images | Moving part IoU ↑ | Error if still ↓ | Slide only ↓ | Fitted transform ↓ |
|---:|---:|---:|---:|---:|---:|
| 2 | 4 | .700 | .391 | .367 | .303 |
| 4 | 8 | .834 | .391 | .230 | .109 |
| 8 | 16 | .850 | .379 | .236 | .097 |
| **12** | **24** | **.861** | **.376** | **.228** | **.086** |

The primary 12-view comparison reduced mean moving-sample displacement error by **62.1%** versus translating the same selected points, and 77.0% versus leaving everything still. The paired 95% bootstrap interval for reduction versus translation was 0.083–0.200 scene units. Seven objects improved over translation and one tied. On average 0.23% of stationary samples were mistakenly moved. Intervals resample the eight objects 10,000 times. The 4- and 8-view results are secondary comparisons. The smaller sets are prefixes of the original camera order. Neither one nor three views were tested.

Different numbers of observations reveal different surfaces. In a [follow-up](replicate.py) we froze a common set of query points from source-state cameras 8–11, outside the 2-, 4- and 8-view prefixes. The nearest observed sample assigned membership if it lay within 0.045 units. Unmatched points stayed still. Moving-point error was .294, .109 and .092 respectively, against .383 for doing nothing. At four views the model moved 84.8% of truly moving samples and 0.43% of static ones. This transfers the rule to new observations of the same object.

## What is fitted?

1. [Unproject measured depths](observe.py) into the camera-calibrated world. Sample every fourth pixel, deduplicate on a .007-unit lattice, retain at most 16,384 samples per position. The fitting worker reads depth and pose only.
2. Project the samples into the other position's cameras. A likely moving sample occupies observed free space in at least one camera, lacks a matching depth and is distant from the second cloud. Do this in both directions. A point behind another surface is not automatically evidence of movement.
3. [Register the two moving sets](infer.py) with trimmed symmetric nearest-neighbor distances and reweighted rigid least squares. Try translation, identity-initialized rigid motion, sign-corrected principal axes and minimum rotations aligning individual axes. Charge a small cost for rotation, and choose translation on a near tie. No object-specific axis, mesh, semantic labels or prior part mask enters the solve.
4. Compare moved and stationary explanations, then vote within 16 spatial neighbors. Store the moving bit per point. Store the rotation vector in tenths of a degree and translation in thousandths of a scene unit as six signed 16-bit integers. This **12-byte command** needs the original samples and part membership to be useful. The saved files include candidate scores, sample-order hashes and both membership bitmaps for auditing.
5. [Apply a fraction of the screw motion](draw.py) around the inferred axis, retaining axial translation. For example, the chair program is `[-800, -2, -1, -1, -23, 3]`. Its inferred rotation is almost 80°. Its moving points overlap the reference moving group at 93.6% IoU. The scissors rotate about 40° with 89.1% IoU. Physical constraints, axis limits and alternative degrees of freedom remain unknown from two positions.

The [evaluator](evaluate.py) determines true membership by the nearer of the static and dynamic reference surfaces, each sampled at 200,000 points. Exclude samples farther than .045 scene units from both meshes. All 12-view samples matched. The target for each moving sample is its initial coordinate transformed by the supplied reference joint. Average Euclidean error over those samples and then average objects equally. Masks and reference transforms enter scoring only.

## Does it help the generated image?

Render the first four **unseen second-position test cameras** per object. Only the original position supplies color. Compare all methods using the same [six-byte point decoder](../motion/RESOLVE.md) and the same first-state samples. The 12 source camera centers are mapped to eight source sectors. The decoder works in 128 × 128 pixels. It draws neutral gray outside projected support. Reference alpha defines the evaluation foreground. The shared decoder is experimental and has separate [real-image limitations](../motion/RESOLVE.md#results).

| Method | Foreground RGB error ↓ | Silhouette IoU ↑ |
|---|---:|---:|
| No movement | 42.39 | .601 |
| Translate moving samples | 29.35 | .721 |
| Fitted motion | **21.09** | **.809** |

The subject of the image is already observed, and second-state depth constrains motion. This is controlled novel-view synthesis. The intermediate poses are interpolations without reference images. Texture is blurry and newly exposed geometry can be missing. On the knife, the model aligned two small, different exposed patches and estimated a slide of .926 along Y where .200 was correct. Its 3D error was .418, worse than .200 for staying still, although the rendered foreground error improved slightly. The separation between motion and rendering metrics matters.

## Replay and inspect

Use Python 3.12 from `latent_programs` in a separate environment with DejaVu Sans. The fitted files already live in `run/joint_*.npz`. Recreate the cached inputs and the reports locally with the commands below. Only rerun `python -m joints.fit` to refit the per-object parameters.

```bash
python -m pip install -r joints/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m joints.data
python -m unittest joints.test_joints
python -m joints.evaluate
python -m joints.replicate
python -m joints.plot
python -m joints.player
```

Open `cache/joints/player.html` locally. Drag to orbit, scroll to zoom, change the fraction of motion and toggle the moving set. The offline viewer uses depth-sorted points with the membership bit inside the spare bit of the point record. The [scored image pipeline](draw.py) uses the shared decoder instead. The comparison sheet in `cache/joints/joints.png` shows the first held-out camera for every object, including the two development examples. Source renders, meshes and exported scenes stay outside Git. The loader pins the archive revision, requests byte ranges and checks ZIP member CRCs. See the [ArtGS project](https://articulate-gs.github.io/) for provenance.

One eight-vCPU Runpod worker performed all 40 fits in a bounded batch. Creation to confirmed stop took about 96 seconds at $0.28/hour, approximately **$0.0075** at list price. No itemized billing record was available when checked. Development checks, evaluation and the viewer ran on local CPU. No GPU or deep network was needed.
