# Pre-evaluation decisions for motion in the shared renderer

Develop on MOVi-E test shard 8. Compare three temporal scales, half and full displacement, shuffled motion, patch differences, local speed, approach, depth and combinations at two spatial scales. Use time scale 1.25 frames and full displacement. Freeze the following on 31 other previously studied clips from test shards 6–7. The moving group and single-byte variants were designed after the two-byte pilot. No fitting. No wider evaluation unless a primary endpoint passes.

* Images. On four query frames 5, 11, 17 and 23, test the one-byte residual field against identical time weighting with motion disabled and against shuffling residuals within source. Require lower MAE and higher SSIM with positive lower paired 95% bounds for each gain against both. Compare time weighting with the previous static renderer. Also report two-byte, reverse and independent RGB-only plane controls with the same number of point records. Separate the first three interpolations from frame 23 extrapolation. Use dynamic labels for error breakdown only.
* Occlusion. Compare the combined approach score with eight-byte patch mismatch on the same fixed 64-point tints in the one-byte renderer. Test hidden rejection at 93% visible recall within scene. Require positive lower paired bound for the change versus patch and versus patch plus speed. Also require no drop in mean return rate and at most two percentage points of lost visible hits at the fixed cutoffs. Report opposite-direction control and nearer and moving subsets. Count the first consecutive hidden-to-visible event per source click.
* Group transfer. Without filtering by labels, propose at most one connected motion group per query from the preceding source. Compare the fraction of projected samples on the seed instance with the same samples stationary, and with equally many nearby samples moved. Score missing or background seeds as zero for all rules. Report coverage, dynamic seed fraction and source purity. Require coverage of half the queries and positive lower bounds for both improvements to claim group benefit. This concerns local projected support only.
* Equal weight per eligible scene. Bootstrap paired whole scenes 10,000 times, seed 412, no multiplicity adjustment. If the image gate passes, seek one previously unused test shard of at most 16 clips for frozen image and group checks. No GPU purchases or training.

    33b1296b848cbad918f11c2f4e2ae948654f7fdc5b3234bd8df1ff4437681d87  motion/crossing.py
    83c2f59edacd0db058636f5c2eca054768c8949e3c936975be607c9f2ef5994a  motion/crossing_eval.py
    d6298d7b68e49d776966e82f0304fe6049356b16eaa3f92d7eeba8551e56cacc  motion/crossing_gate.py
    e54594e12f59e143d401162be550ff3c4cacaed1320ca3e7b57225bf5b9e6b49  motion/crossing_groups.py
    9411899200b5cf1434213af01f9e80422d4567d57acdbaa65798b96c88569569  motion/crossing_plane.py
    baf8d77c7c2e333aa14abbd6242eeec26c09ff48ffba2ec1d421161146fa8057  motion/locked.py
    6756da3af0fa42cf9e149456ee9054bd88eb67fbf1fcc8500b0871354f9398e1  motion/appearance.py

The initial evaluation file had digest `ed8c19ae8660a75f98b51516b0fd02ff4b11c33d9271baeee63563edac1a65b2`. The only change for publication separated the two imports from shield_replay onto their own lines. No run logic changed.
