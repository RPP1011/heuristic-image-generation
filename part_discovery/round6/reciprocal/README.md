# Repeated appearances in the same photo

One unordered relationship emerged from 635 training photos containing context cluster 104. Its axis points **0.82° below horizontal** in image coordinates. Centers are **5.64 geometric-mean window sides** apart. The right-hand window's side is 1.037 times the left-hand side at the fitted center. The discovery algorithm used neither a preferred axis nor a desired size ratio. It used the existing 104 anchor choice and frozen descriptor bank. No labels or masks were used here.

## What repeated

We split the 635 photos randomly in half with seed 6317 and fitted the geometry independently on each half, keeping appearance matching fixed. We then measured how often the other half's appearance-only pairs fell within one fitted bandwidth. This is a repeatability check on the training set.

| Fit photos | Axis | Separation | Other half, all | Other half, strongest tenth |
|---:|---:|---:|---:|---:|
| 318 | 1.48° | 5.55 | 41 / 317 | 10 / 31 |
| 317 | 0.82° | 6.28 | 64 / 318 | 17 / 31 |

For the final 40 highest-ranked training pairs, 33 were mutual best matches on their shortlists. The median gradient cosine was 0.841 and the median normalized intensity correlation was 0.777. At the new partner positions, 38 of 40 scored highest on 104 when freshly classified. Six had no previous 104 proposal at square IoU ≥ 0.5, including three without **any** previous proposal at that overlap. This comparison uses only generic proposal boxes.

Using geometry changed 18 of the 40 pairs compared with appearance-only ranking. Five selected partners were lower-ranked alternatives for their own anchor. A repeated visual arrangement can arise from textures or scene composition. This procedure cannot establish part identity, object boundaries or whether the two parts belong to a single object.

## Algorithm

1. Select the strongest 104 window per eligible photo. Match its 12 × 12 grayscale crop across dense locations on an image pyramid with 17 log-spaced source sides between the minimum and maximum training anchor sizes, rounded to even pixels. Retain up to three positive local correlation peaks per level, suppressing nearby shifts and requiring center separation of at least the sum of the window half-sides. Only the anchor has to be an existing proposal.
2. Re-extract 40 × 40 windows. Similarity is 55% zero-mean grayscale correlation and 45% cosine of the frozen projected gradient features. Compute each direction's margin over alternative spatially distinct candidates on the shortlist. The reverse check is approximate because the shortlist came from the forward search. Score = 0.37 × anchor strength + 0.24 × partner 104 strength + 0.39 × similarity + 0.18 × smaller margin, with the margin bounded to ±0.2. Retain up to three spatially distinct alternatives per photo.
3. Fit geometry using one appearance winner per training photo. Coordinates are unit displacement (two entries), log(distance / geometric-mean side), and log partner-to-anchor side ratio. Exchanging the endpoints reverses the unit vector and log ratio. The fit uses both directions and evaluates distances to the closer representation.
4. Use Gaussian mean shift, projecting the direction back onto the unit circle after each update. Weight photo rank r by (1 − r/N)⁴ for zero-based r. Initialize from the strongest third. Set bandwidth to their median eighth-neighbor distance. Retain up to four peaks separated by two bandwidths and above 20% of maximum weighted density. One peak survived.
5. At inference, score each candidate by appearance score divided by its training standard deviation, minus half the squared geometric distance in bandwidth units. Limit matches to three bandwidths, use the strongest candidate per photo and retain at most 40 photos for each mode. Candidates outside the original proposal set enter identically.

## Files and verification

Run from `part_discovery` with the restored photographs, split manifest, original proposal boxes, context code, weights and assignments.

```sh
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m round6.reciprocal.run
python -m round6.reciprocal.check
```

Use `--reuse` to refit and rerank from the cached candidate arrays. The check script tests deterministic refitting, endpoint reversal, separation, ordering, padding, split membership, photo uniqueness and three re-extracted training shortlists. It writes the diagnostics above to `checks.json`.

- `modes.npz` holds centers, bandwidth, peak weight, training score deviation and source side grid.
- `pairs.npz` has keys train, name, cars and bikes. Each array is 1 × 40 × 7 in descending score order. Columns are split-local photo index, anchor center x/y and side, then partner center x/y and side. Coordinates are in source pixels. Missing rows use −1. All four splits filled 40 slots.
- `ranking.npz` aligns with these rows and stores pool row, ranking score, appearance score and distance in bandwidths.
- Each `*_pool.npy` starts with the seven pair fields followed by appearance score, anchor and partner 104 scores, gradient cosine, grayscale correlation, reverse and forward margins, and the partner's winning appearance ID.
