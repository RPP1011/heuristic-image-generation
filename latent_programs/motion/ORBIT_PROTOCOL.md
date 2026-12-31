# Predicting the second observation of a clicked surface

Fix before scoring the last 12 staged subjects. Select the [next 12 videos](unseen.py) by compressed size from the pinned uCO3D preview after excluding 24 earlier videos by sequence. Verify distinct IDs and SHA-256 hashes. Keep all subjects, reporting missing questions. Develop only on real, fresh and unseen. No learned weights or parameter updates during confirmation.

## Held constant

Reuse the [previous questions](ANCHOR.md), eight calibrated source frames, four withheld query cameras, 128 × 128 stereo reconstruction, fixed visibility renderer, RGB5 tint (+20, −18, +6), three-byte position and 64-point support. Each inferred address is fixed across all views. The evaluation cloud supplies the source click and scoring projections. No cloud annotations enter automated inference. Mark an edit missing at summed peak change below eight and assign 128 px error and zero local share. Measure local share by fraction of absolute change within eight pixels of the projected probe. Use the mean of eligible projections per sequence, then the mean of sequences. Treat acceptance and camera suitability separately as means over clicks per sequence. Report differences with 10,000 paired bootstrap resamples of whole sequences, seed 412. Use descriptive 95% percentile intervals without multiplicity adjustment.

## One click

Primary hypothesis: use the 30th percentile of depths estimated by tracking 29 neighboring points on calibrated 512² grayscale frames between source 00 and 01. Weight by parallax, fit residual, trajectory length and image distance. Fall back to the near-depth estimate from the existing cloud when evidence is insufficient. Development tried 128² and 512² inputs, 11, 17 and 33 pixel windows, point spacings 1 and 1.5, .15, .30 and .50 quantiles, widths 1, 2 and 4 and quality thresholds 10 and 25. Freeze 512² with 17 pixel window, unit spacing, .30 quantile, width 4 and threshold 10.

- Compare pooled against front (near depth from the eight original frames) and single (center track alone on identical high-resolution frames, same quality cutoff). Require at least 10% lower mean rendered error, positive paired lower bound for error reduction and no loss in mean local share against both to promote the automated mechanism. Check anchor error independently. If only the position improves, do not claim improved rendered edits.
- Additional controls include the median of the same tracks, a 128² version with 11 pixel window, and reciprocal texture matching on only the eight original source photos. Endpoints of the extra input interval must agree with the source frames and all extra frames must precede the first query. Camera annotations may depend on the full sequence.

## Guided second click

Predict one additional camera from seven observed options using only the RGB, reconstructed stereo cloud and camera information. Compare with source 01, maximum estimated sine between rays, and the closest angular view among in-frame opportunities with estimated sine at least .12 (otherwise 01). Score the chosen view against approximate evaluation visibility and true ray sine at least .10. Report the same at .25 and visibility without a parallax condition.

Only after making the choice, simulate the matching second click by rounding the projected evaluation point if visible. Use the same two-ray fit as before. Keep the original front estimate if hidden or rejected. No selection of an alternative view on failure. Require positive lower bounds for useful fraction and rendered error reduction over both next and closest to promote the camera selector. Compare guided editing against front independently, requiring a positive lower bound for rendered error reduction and gain in local share. A simulated response gives correspondence supervision unavailable to the autonomous methods. Do not scale training based on this test.

## Implementation hashes

    4928974fb99e8d0f2d4a5ca1ee1c78f5d1fba9bb1f00db66893bcaebeb2f0029  motion/orbit_eval.py
    478ee87fe718588680356ffaf302eacb15720a12bab02d09d31def3f36a28db7  motion/arc_data.py
    45338f85d8329b15468f423d6260447a89356caddfc778ea0ca83aa4520f8638  motion/arc_track.py
    b3e891a65c400305f7afea6f980eef34a5d404d435b01d012692c5f16b25925f  motion/support_view.py
    71f03640cc4969e270a8787399187e5962742276373fc33a1be2d426364afb2b  motion/texture_match.py
    750ed4886aa9e2b46c2bb8e525a3fa46fe7323c4706aa800540c4faa604dd32c  motion/unseen.py
