# Fixed plan before evaluation

**Hypothesis.** Original ridge learning gives the largest mask 278 of 1,021 positive training sites. A readout aligned with the single-point task should treat each reachable photo equally and penalize high-scoring negative sites more heavily.

Use only the original 58 calibration car masks for fitting. Each site retains its four-view coordinate and frozen representation. Eight calibration images have no sites on mask. Keep these eight in data accounting, and omit them from within-image rank fitting because no candidate can be a positive. All evaluation images remain in the comparison.

- **primary** fits a single linear direction-aware readout using one listwise softmax cross-entropy per reachable photo. Each positive shares the image's target mass equally. The loss penalizes high-scoring negatives through the softmax denominator over 4,100 sites. L2 penalty is 0.25 times the mean within-image feature variance. Use the frozen maximum score across all sites for pointing.
- **pooled** uses the identical objective with directions tied within each ring. **center** uses the identical objective on the center block alone.
- **balanced** uses directional features with the same image-balanced target but a quadratic within-image objective. This isolates balanced target weighting from hard-negative pressure.
- **ridge** replays the prior archive's directional ridge on the identical features as a numerical and scoring control.

No position priors, test tuning, image resizing, new candidate construction or test labels. Freeze before testing. Output the maximal raw score per image, normalized x and y and view width. The primary comparison is against archived ridge. The contextual comparisons are against pooled and center. Retain all outputs regardless of measured performance.
