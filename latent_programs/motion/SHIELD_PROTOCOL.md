# Foreground test plan

Freeze before scoring new views or MOVi-E shards 6 and 7. Use four fresh timestamps halfway between the preceding source and the previous query in each of 24 uCO3D sequences previously used by other studies. Test independently on the entire next two MOVi-E test shards (31 clips). The eight previous return subjects supplied development comparisons for direction, veto, rendering and thresholds. MOVi-E shard zero was used to check click and calibration logic. No refitting or larger run.

Primary image hypothesis: attenuating per-point weights with the fourth power of clear-ray estimates should lower mean full-image RGB MAE and increase luminance SSIM over the prior renderer. Require both paired 95% intervals to favor the change on photos. Separately require lower MAE than both extra near-depth exponential controls and a scrambled control before preferring the complexity. Repeat on MOVi-E and keep any recommendation domain specific. No edits in these image quality scores.

Primary visibility hypothesis: the independent camera veto should reject more hidden points than the existing five-byte rule at 93% visible recall, with positive lower paired bound. Compare scores after matching recall within each scene (interpolate at the boundary, including ties). Compare the fraction of hidden points rejected, plus AUROC. These ROC quantities use truth only during evaluation. Report actual deployed recall and rejection without threshold adjustments. Report the alternative radius score as exploratory.

Use up to 18 source clicks. For fixed-cutoff edits report in-frame visible hit, hidden quiet, strong leakage, and consecutive return with the previous definitions. Require a positive lower paired bound on balanced gain and at most two points lost in mean visible hit before preferring a change for edits. Compare partial rendering with the original gate, and independent veto with the unmodified renderer. Also record the always-on controls. Separate MOVi-E nearer and moving blockers in follow-up counts. A missing state or no eligible transition excludes only the corresponding metric. Macro-average by scene and use 10,000 paired scene bootstrap samples, seed 412. All intervals are exploratory without multiple-comparison correction. The edits target static locations. None of these comparisons uses semantic labels, reference geometry or withheld images to predict colors or obstruction. Camera calibration is supplied.

## Frozen files

    f62f77cdb5d9afbd35e2e1ca8e530214e466534e01266997405c34dfeabb6a8d  motion/shield.py
    555fce854719d312173fa1d4a2d2494336fd35355a9f2df48dae5547ca984fe8  motion/shield_data.py
    8f93b6edd3f0d7d6cd11a85346f277950bbe3288ab4a6323b822f31e7bb630af  motion/shield_eval.py
    552c98d1288226dab6759be1f4e8f8a9815dc4da26c0ca95b303684904d94293  motion/partial.py
    10e2c6ea2ac7908c65b844580c7ec3e9a683025e6978547e41a387e2027f2968  motion/veto.py
    baf8d77c7c2e333aa14abbd6242eeec26c09ff48ffba2ec1d421161146fa8057  motion/locked.py
    13696566e359aeeb6d48a474dd7499b20d7edc1351342b5088f95f9e82324602  motion/occlusion_movi.py
