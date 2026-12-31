# Is the patch still there?

After the static rule failed on MOVi-E test shard 8, use those 15 scenes as development data. Compare 1, 3 and 5 pixel windows with and without search, and closest, linear, mean, min and max interpolation. Use the 3 × 3 search and linear interpolation. Report development 93% recall cutoff 25 and a more conservative 35 as primary to protect visible hits. All other rules use rounded 93% development thresholds except the historical gate and shifted control.

Apply the frozen program to 31 disjoint, previously analyzed scenes from test shards 6–7. Reuse the original stereo edits, their unmodified before/after measurements and labels. Report ranking at matched 93% recall, actual visible hits, hidden quiet, balanced and returns. Require a positive lower 95% bound for hidden rejection at matched recall and for balanced gain versus the historical rule, a loss at most five points in visible hit and at least as many successful returns. To attribute improvement to temporal alignment, also require a positive lower bound on matched rejection against rotating the bytes by four positions. Report simpler controls regardless. Resample scenes in pairs as in the clearance protocol.

If successful, seek confirmation on one additional unseen official test shard using at most 16 scenes. No fitting or additional compute purchase.

    6756da3af0fa42cf9e149456ee9054bd88eb67fbf1fcc8500b0871354f9398e1  motion/appearance.py
    f77fd99757d71efdd8c6c7afc7e3fee9b578bb4f289a1ec57c9703d05efb47b3  motion/appearance_eval.py
