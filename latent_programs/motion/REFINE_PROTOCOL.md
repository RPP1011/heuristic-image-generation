# Confirmation after the foreground study

Freeze the source-only track experiment after screening on 24 photo sequences and 31 simulated scenes. Evaluate all clips in MOVi-E test shard 8 once using only RGB, calibration, and the same four held-out frame indices 5, 11, 17 and 23. Exclude any scene from shards 6 and 7. Compare the previous renderer and shuffled corrections with the identical triangulation code. Change only coordinates, keep the original confidence, color, source tags, point count and renderer. Require a negative upper 95% paired bound on mean RGB MAE change and a positive lower bound on luminance SSIM change versus both controls. Secondary measure is central MAE. Average within each scene and resample whole scenes 10,000 times with seed 412. This is a small independent check of a proposed correction, with no training or parameter search. The pilot cannot establish transfer to real photographs.

    6cabff42b2ac95db2f29d7e2f3d3c36ed20c0fbbff592471f5b0d8550e3f2361  motion/refine_confirm.py
    6dc373cc21bb408850b739f575d3d496be3db709c46f2a36b0b7596b454f1bda  motion/refine_test_views.py
    a29ea439e3052f2958feba1a1bfd5e5eaab106553929ca0ad93630bce879ebb0  motion/refine_tracks.py
    45338f85d8329b15468f423d6260447a89356caddfc778ea0ca83aa4520f8638  motion/arc_track.py
    54dcf7ef5163fbbe365f2674fc0c716c16100ef0e79961b7d89a3663941459f8  motion/resolve.py
    dcb797a6ed8afd19164a8cfd8d62ad5b46a6a6bece779cc5f51a833f8424ab02  motion/view3d.py
