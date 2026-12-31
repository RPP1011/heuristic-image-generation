# Comparing assemblies in held-out views

[Rendering code](render.py) · [Synthetic tests](test_render.py) · [Frozen renderer](../stills/surface.py)

Use the same normalized frame for every point cloud, with Y up and coordinates in [−1, 1]. Every camera looks at the origin from three units away. Azimuth starts on +Z and increases toward +X. Elevation is positive above the XZ plane.

| View | Azimuth | Elevation |
|---|---:|---:|
| 0 | 29° | 21° |
| 1 | 146° | −17° |
| 2 | 251° | 35° |

`view(xyz, j, selected=None)` returns a 128 × 128 uint8 RGB image and a Boolean silhouette. The projection is orthographic at 35 pixels per unit, centered at (63.5, 63.5). This fits the entire normalized cube. Keep coordinates and point budgets comparable before calling the function. It performs no alignment, rescaling or resampling. The frozen decoder quantizes positions at a fixed radius of 1.02 around zero and discards out-of-range coordinates.

All points have a common camera tag and zero group ID. A fixed blue tone varies with camera depth. An optional Boolean selection paints those points orange without changing their geometry or visibility. No semantic labels, source textures, or predicted part boundaries enter the support calculation.

`score(reference, prediction)` accepts two point clouds and reports equally weighted means over the three views.

- **iou** measures silhouette intersection divided by union, with zero for an empty union. Higher is better.
- **rgb** measures mean absolute channel error on the full image in 0–255 units. Lower is better. The common background is 232. Empty regions can dilute the error.

Both scores compare renderings of sampled geometry. They are sensitive to sampling density. Neither establishes photographic realism, semantic correspondence or correctness of hidden geometry.

From `latent_programs`, run `python -m unittest assembly.test_render` for checks using synthetic points only.
