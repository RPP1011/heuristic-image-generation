# Comparing visibility along two rays

The eight return sequences provided development trials only. These trials included camera direction, support, density gradients, two tube widths, confidence and distance weights, absolute and relative mass, radial terms and operating points. The development tube extended beyond the camera. The final implementation stops at the camera. No shared training or threshold adjustment on test views.

Evaluate 36 previously studied uCO3D subjects at four new times each, midway between the earlier shield or interval holdout and original test frames. Pool the 36 for the primary comparison and report the first 24 and last 12 separately. Use MOVi-E test shard 8 as an independent transfer check. Its image results have already appeared in the tracking study. Keep all scenes. Use at most 18 source clicks, the existing reference visibility tests and the first in-frame consecutive hidden-to-visible transition per click. No target pixels, reference positions or visibility labels in the decoder.

* Compare the previous sightline score on the original and tracked scenes. Use the exact same five-byte commands. The original uses nearest points and the revised scene uses the compact 64-point selection. Also evaluate both gates on each cloud with membership held fixed. Compare full score against the old score, distance only added, absolute tube mass plus distance, and relative mass without distance. Report always-on and rethresholded prior as controls.
* Primary ranking endpoint is mean hidden rejection at matched 93% recall within each scene with both states. Require the lower paired 95% bound above zero versus the previous rule on the revised cloud. To attribute the gain to source normalization, require improvement over distance and absolute mass on that endpoint as well. Report AUROC and actual rendered hits, quiet and successful returns. For use as a default also require a positive lower bound on balanced hit and quiet improvement, mean hit loss at most two percentage points and no fall in mean return rate relative to the previous rule on revised points. Evaluate each domain independently. Report the earlier sparse end-to-end baseline and image errors.
* Equal weights per eligible scene. Bootstrap whole scenes in pairs with 10,000 draws and seed 412 without multiple-testing correction. The cutoff .14 for the alternative previous score approximates 93% development recall. Include missing tints in render scores. Retain gate-only return success to distinguish incidental misses.

## Frozen inference and data

    477774819ceb7342b4c8a72d6d2f2bded1ff5f843d8eba37f41d203100afe8d3  motion/clearance.py
    f239cf9a04860eb3ab4ee41d4c26fd4da739a22b5a06961273c27fdeaa38719d  motion/clearance_data.py
    a1851f937c6389608df894fc955b6a0e369d8c902f66d06e9bb00062dad77d50  motion/clearance_eval.py
    aeb5237b75c3e0ed7dfc359df98816bfda9c4d6ea066525a0f7b7f26d88af831  motion/interval_select.py
    baf8d77c7c2e333aa14abbd6242eeec26c09ff48ffba2ec1d421161146fa8057  motion/locked.py
    2742b0f8634d1550cebf40462eb45a5286985da282c52225a4501e03115ccc30  motion/sightline.py
    593c86acb82b5cc84260a80e97a4d65ebb693db28fe43f3509a69338e0e1811c  motion/blockers.py
    a29ea439e3052f2958feba1a1bfd5e5eaab106553929ca0ad93630bce879ebb0  motion/refine_tracks.py
