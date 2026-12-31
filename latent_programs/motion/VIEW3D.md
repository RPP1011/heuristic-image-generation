# Can one small 3D representation predict another view?

**Camera geometry helps, but estimating depth and deciding which points to trust are separate problems.** In this eight-sequence uCO3D preview, moving the camera around the same quantized points recovered some object positions and orientations. Fine structure, thin objects and newly exposed surfaces remain unreliable.

[Experiment code](view3d.py) · [Per-camera scores](../run/motion_view3d.json) · [Synthetic checks](test_view3d.py)

## What the renderer gets

The [preview loader](real.py) selects the smallest compressed video in each of eight strata of the official [public examples](https://huggingface.co/datasets/facebook/uco3d/tree/56f6662a6aada86f8da7a6087330ba46e7e48dd3). Each supplies 12 approximately time-spaced RGB frames resized to 128 × 128. For every sequence, indices 0, 1, 3, 4, 6, 7, 9 and 10 supply the reconstruction. Indices **2, 5, 8 and 11** supply query cameras and evaluation images. All indices are zero-based. The four predictions share one cloud per method. The reconstruction function receives only observed frames and their cameras. No depth maps, masks, labels, foreground crops, supplied point clouds or splats enter the method.

1. Estimate an origin by intersecting the eight optical axes in least squares. Use the median camera distance to that origin as the unit of length. Convert isotropic NDC intrinsics separately on each axis after the resize. Apply the first radial distortion coefficient.
2. Sample 64 × 64 rays in each source. Along each ray try 72 depths concentrated near the origin. Project into the four nearest other source cameras. Combine truncated RGB differences with a 3 × 3 neighborhood cost. Favor the two best matches, with a mild penalty for distance from the origin plane. A second pass checks color and depth consistency across views.
3. Round world positions to a 256³ grid. Keep at most one point per occupied voxel and at most 16,384 points overall. Sampling uses a fixed seed. Each point uses six bytes for three eight-bit coordinates, three five-bit color components, a three-bit source index, five bits of confidence and one spare bit. With 28 float32 values for the eight source camera centers, origin and radius, each observed cloud costs **98,416 bytes**. The eight raw input frames occupy 393,216 bytes. These are payload sizes, excluding the supplied query camera, file headers and software. This is no comparison with compressed video.
4. Project the points into the requested camera. Weight their contributions by source camera proximity, confidence and depth. Accumulate bilinear color and weight splats, then widen the smoothing kernel where support is weak. Rendering requires no source RGB frames. The source index provides viewpoint-dependent weighting. There is no hard visibility test.

## Results

All figures average 32 held-out frames with four queries per sequence. Errors are mean absolute RGB channel differences in 0–255 units. The center is the fixed 64 × 64 square. It can contain background. PSNR is averaged in dB per frame. SSIM uses luminance with an 11 × 11 Gaussian window and excludes a five-pixel border.

| Prediction | RGB error ↓ | Center error ↓ | PSNR ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|
| Nearest observed camera | 34.51 | 36.49 | 14.36 | .514 |
| Equal mix of two nearest views | 31.68 | 33.81 | 15.33 | .517 |
| Mean of all eight views | 33.22 | 34.92 | 15.47 | .551 |
| Flat depth, uniform confidence | 26.33 | 27.16 | 17.14 | .525 |
| Stereo depth, uniform confidence | **25.74** | 22.92 | **17.45** | .555 |
| Flat depth, stereo confidence | 29.25 | 27.05 | 16.21 | .569 |
| Stereo depth, stereo confidence | 27.10 | **21.85** | 16.87 | **.630** |
| Same weighted stereo cloud, wrong camera | 42.02 | 43.30 | 13.44 | .459 |

The flat control projects every source ray to a front-facing plane through the estimated origin for that source. Both flat and stereo use the same point budget. The wrong-camera control pairs each query with the weighted stereo prediction two query slots later, wrapping around the four queries. Camera proximity is Euclidean distance between camera centers.

**The confidence rule has a cost.** The initial weighted stereo method beat the two-view blend on seven of eight sequences, but beat uniform flat depth on just four. It covered 91.2% of pixels with initial splat weights above 0.0001, versus 95.6% for uniform flat depth. The central area benefited while errors elsewhere rose. Separating depth and confidence in two follow-up controls showed that fitting depth lowered aggregate error at either confidence setting. Uniform confidence gave the lowest full-frame error. These follow-ups use the same examples and need independent replication.

## Limits and reproduction

The two displayed queries are indices 5 and 8 for every sequence. Inspect the phone’s changing keypad orientation and the shirt’s folded outline. The truck breaks into conflicting colors. The pacifier largely disappears against the tabletop. Wide splats can smooth away a wrong depth without recovering the missing content. No metric here verifies true 3D shape or identity.

This is a local, fixed-rule reconstruction study. It requires multiple observations of the same static scene and supplied camera calibration, which may itself have used the entire video. A known camera can reveal a previously unobserved region, but this renderer can only spread nearby colors into it. The eight low-volume videos are a selected preview. Repeated views share content and the queries do not have uniform angle spacing. This experiment does not establish a prior for generating new objects or motion.

From the `latent_programs` directory use the [motion dependencies](requirements.txt) and DejaVu Sans. If needed, first create `cache/motion/real.npz` via `python -m motion.real` using the [official sample](https://huggingface.co/datasets/facebook/uco3d) under its [upstream terms](https://github.com/facebookresearch/uco3d). Then run locally.

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest motion.test_view3d
python -m motion.view3d
```

The run writes `run/motion_view3d.json` and the local comparison sheet `cache/motion/view3d.png`. No training or paid compute was used.
