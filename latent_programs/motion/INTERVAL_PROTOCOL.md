# Short source interval test

The eight return clips supply development trials, including stride, permutation and confidence choices. The evaluation consists of 24 previously studied uCO3D subjects at the four shield test views, with a separate replication on 12 orbit subjects at four fresh camera times. The 36 videos were used in earlier experiments and are disjoint from the eight development clips. Do not revise the methods between the two evaluations. Each test image comes from a temporal gap between short source segments or after the last segment. Check physical frame indices. The tracker receives calibration and source observations only. Freeze before evaluating either group.

## Decisions

* Keep the same six bytes per point, sample count and renderer. Compare the dense correction against stereo alone, permuting the accepted depths within each source, and tracking every third annotated frame from each end. Require a positive lower paired 95% bound on both RGB error reduction and SSIM gain versus stereo and the shuffled control, with lower mean error and higher mean SSIM than stride three. Report the separate contribution of confidence refresh. Prefer it only if both image intervals improve over the dense update. Quantify geometry by the mean distance to a source-visible segmented reference point within one pixel of the estimated source pixel, normalized by orbit radius. Use the same matches for all methods. This is a diagnostic proxy.
* For edits, issue up to ten source-visible clicks per scene from the reference harness and compile five-byte commands on the original cloud with the first short interval. Hold the commands constant, reselect once per cloud, and keep the selected IDs across target views. Compare 64 nearest original, 64 nearest corrected, and 64 selected by source projection cost on the corrected cloud. Restrict edit scoring to reference-visible test projections. Force the tint on to isolate placement. Require a positive lower bound on the change in local energy share within eight pixels, no increase in average centroid error, and at most two percentage points lost in mean hit rate. Compare the corrected nearest to original and projection selection to corrected nearest. Per-click scores also retain local and global peaks to diagnose missing tints.
* Score each subject equally. Estimate percentile intervals from 10,000 paired bootstrap samples of whole subjects, seed 412, no multiple-comparison correction. Report the two groups separately even if effects reverse. This pilot is limited to re-rendering observed scenes. No training or budget extension.

## Frozen files

    593444d1e4f3d366c608a5126053e7643c1538ad7785239668abade7a91d42a5  motion/interval.py
    b6f31355efc907f20d6f566addab813cbe0c5b49352c91a283d68cb43ffe9863  motion/interval_eval.py
    aeb5237b75c3e0ed7dfc359df98816bfda9c4d6ea066525a0f7b7f26d88af831  motion/interval_select.py
    d1da530eadd798fe003e97e166941c97e5076569be7abc0129112e6aff3ade12  motion/interval_confidence.py
    1fe56e4c4b89d332c1d31aad42b721435a06bcd83f415dfa5b113ef8b76751f6  motion/interval_holdout.py
    45338f85d8329b15468f423d6260447a89356caddfc778ea0ca83aa4520f8638  motion/arc_track.py
    baf8d77c7c2e333aa14abbd6242eeec26c09ff48ffba2ec1d421161146fa8057  motion/locked.py
    54dcf7ef5163fbbe365f2674fc0c716c16100ef0e79961b7d89a3663941459f8  motion/resolve.py
