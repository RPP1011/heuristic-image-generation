# Does a photo edit survive a change of view?

Fix the following after development on the 16 earlier [uCO3D preview](TRANSFER.md) subjects. Use the [next eight smallest remaining RGB videos](unseen.py) from the same revision, no substitutions. Confirm once. Report any subject with no eligible projections separately. Average projections within each sequence, then weight sequences equally. Use 10,000 paired whole-sequence bootstrap samples with seed 412. Intervals are unadjusted and descriptive.

## Inputs and controls

Keep [stereo codes](view3d.py), poses, source frames 00, 01, 03, 04, 06, 07, 09 and 10, withheld queries 02, 05, 08 and 11, [evaluation clicks and visibility](probes.py), [footprint](transfer.py) and RGB5 tint (+20, −18, +6). The segmented cloud defines probes only. Select 64 codes once per click across views. Fit no weights. Use camera calibration supplied by the dataset, potentially estimated from the entire sequence.

- Primary method **patch** maximizes multiview evidence for a 7×7 patch over 201 depths. A three-byte position addresses the 64 nearest existing codes. Use the [fixed visibility renderer](locked.py) for this and all anchor controls. Baseline **nearest** is the code contributed by view 00 projecting closest to the click, then its 64 nearest 3D samples. **Plane** puts the click ray at the depth of the orbit center using the same three-byte format. **Median** and **front** take the weighted 50th or 15th percentile of nearby stereo depths. Compare before and after rendering.
- **Temporal** substitutes a short-track fit for patch only if forward/backward checks, trajectory length, camera displacement and reprojection checks pass. It has additional input frames between source 00 and 01. None coincide with the four queries. Report accepted count. Test whether its error improves with positive lower bound and fraction does not fall against patch before crediting additional frames.
- Re-render nearest and patch with both the [original](view3d.py) and [dynamic](resolve.py) rules, which recompute the rendering normally after tint. The fixed version reuses the dynamic renderer's original visibility weights and bilateral guide. Require byte-identical pre-edit images to the dynamic rule and positive paired lower bounds on improvement of both edit metrics against dynamic with patch placement fixed before preferring fixed visibility.
- Measure unedited MAE and central MAE (lower), luminance SSIM and PSNR (higher). Require positive lower bounds for MAE, central MAE and SSIM versus original to claim general image improvement. Only the rendering rule affects unedited images.

## Decisions

Use centroid error in pixels (missing edits score 128) and fraction of absolute change within eight pixels of the withheld probe (missing edits score zero). Require ≥10% lower mean rendered error with positive lower paired bound and increased mean fraction versus both nearest and plane on the identical renderer to promote patch placement. Compare to the original nearest system separately. Track missing counts and peaks. An improved tint location does not verify semantic selection, accurate occlusion, geometry edits or image generation for unseen objects without calibration. Do not scale training based on this screen.

## Frozen implementation

    4dc3ec5e2f0971fa127b7adc5d4e0b25947af84e9a8ee10f812a429d3eee4258  motion/anchor.py
    b989cfaf6728086b114545a946b61685a86684c25e5ade561643abb9185a8822  motion/anchor_eval.py
    7220067e7de7bcdfb5eac534d2cfc06082f3b777886f2e75541ee6a6a1391e7c  motion/locked.py
    e2573e8d2114e3adcaea73f971d15e727bce2755ba8fa2616076652d1af4da8d  motion/short_arc.py
    6b64de1a351ea249ab62461a8ba27b275874d0b9b22dc7f43bef2d86fc2ba932  motion/ray_match.py
    34b1633020ee0272eb1795da92d4a3e6ea4a65329a2320655c15e5619390cf32  motion/program.py
