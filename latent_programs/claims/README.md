# Competing claims on the same image

[Compare the three programs](../run/claims/try.html) · [Generate or edit](STUDIO.md) · [Native images](../run/claims/native.png) · [Protocol](PROTOCOL.md) · [Costs and checks](../run/claims/ledger.json)

A leading source can supply the right texture and the wrong shape.
Here we asked an earlier question. Which sites in a proposed region
are better explained by a different word in the same narration?

We reused the [previous pose fit](../paths/README.md), RGB, speech and
pointing. The same graph diffuses all gestures in a scene. Each
claim adds evidence from the term's prior color and visual response,
leaving the query photo out. Up to six rivals can compete. The
[computation](partition.py) stores signed evidence at 1/16 resolution.
The support loses sites where the strongest competitor leads by
more than 0.5 log units, subject to an area floor. A competing word
can be a description of the target itself.

## What the change did

On 2,118 of 3,052 training proposals the mask changed. We fitted
the same three observations in the same order, then separately
allowed the new evidence to influence the selection of three.
On the original vocabulary the second method replaced an average
1.55 of three observations. The first observation changed on 79.7%
of poses, with terms weighted equally.

| Coarse weight or site share | Previous | Fixed inputs | Regrouped |
|---|---:|---:|---:|
| Target | 54.45% | 56.60% | 57.43% |
| Other labeled category | 14.30% | 13.15% | 11.95% |
| Annotation unknown | 9.57% | 9.57% | 10.45% |
| All three inputs on target | 25.86% | 28.18% | 30.03% |
| Single draws where one rival outweighs target | 51/256 | 44/256 | 34/256 |

The [audit](../run/claims/audit.json) covers all 379 original poses,
averaging within each word first. Regrouping versus previous increased
target weight by 2.98 percentage points (paired 95% interval 1.06 to
4.94) and lowered other weight by 2.35 points (0.86 to 4.05). Both
new estimates passed the pose criteria. The additional change from
fixed to regrouped is uncertain. The [rival counts](../run/claims/rivals.json)
on fully annotated draws are 38/207, 33/207 and 13/194. The last
denominator changes as new sources enter. These measure attribution,
not object recognition.

## What failed

The 10,568 development queries come from three previously examined
panels with disjoint photo IDs. Only evaluation uses annotations.
On 6,881 queries with target masks we measured actual coverage. The
ranking subset also requires a rival and both target and competing
category sites. In the table, precision uses the top three quarters
of the original estimate. Ranking measures how often a target
site outscores a site on another object, awarding ties half credit.

| Panel | Eligible / total | Precision, point alone → claims | Ranking, point alone → claims | Actual recall change |
|---|---:|---:|---:|---:|
| [Recurrence](../run/claims/recurrence-scores.json) | 1,262 / 3,432 | 43.00 → 42.92% | 72.75 → 74.33% | −5.70 pp |
| [Coherence](../run/claims/coherence-scores.json) | 1,340 / 3,601 | 43.92 → 44.46% | 71.53 → 74.41% | −5.78 pp |
| [Extent](../run/claims/extent-scores.json) | 1,334 / 3,535 | 43.00 → 43.27% | 71.38 → 73.23% | −5.44 pp |

Ranking beat every control on all three panels. The primary precision
criterion passed only on coherence. Actually withdrawing sites
increased precision 2.11 to 2.24 points but reduced intersection
over union by 1.03 to 1.39 points. Coverage failed on every panel.
Preserving more of the subject remains important. The [pose swaps](../bisect_pose/README.md)
show why purity alone can reward a fragment.

## Review and reproduction

We inspected both sets of complete scenes. Several silhouettes
are recognizable. Many subjects still merge with the setting or
lose their limbs. Both generators reject all 32 reference attempts
and remain below the [visual minimum](../quality/PROTOCOL.md). No
human naming study was requested. The stored [edit checks](../run/claims/edits.json)
show local changes in all 520 cases with no change beyond the predicted
footprint. All 100 [reversals](../run/claims/geometry.json) were preserved.
The [original weights](../run/claims/retention.json) survived addition
of the 16 lesson terms.

| Setting | Singles at four seeds | Pair reversals | All PNGs |
|---|---|---|---|
| Fixed inputs | [1](../run/claims/fixed/singles-0.png) [2](../run/claims/fixed/singles-1.png) [3](../run/claims/fixed/singles-2.png) [4](../run/claims/fixed/singles-3.png) | [1](../run/claims/fixed/pairs-0.png) [2](../run/claims/fixed/pairs-1.png) [3](../run/claims/fixed/pairs-2.png) [4](../run/claims/fixed/pairs-3.png) | [520](../run/claims/fixed/images.zip) |
| Regrouped | [1](../run/claims/singles-0.png) [2](../run/claims/singles-1.png) [3](../run/claims/singles-2.png) [4](../run/claims/singles-3.png) | [1](../run/claims/pairs-0.png) [2](../run/claims/pairs-1.png) [3](../run/claims/pairs-2.png) [4](../run/claims/pairs-3.png) | [520](../run/claims/images.zip) |

Run from latent_programs on Linux. Inference and the stored checks
do not require raw photos. Recomputing estimates does require the
[earlier caches](../consensus/CANDIDATES.md), including their COCO
observations and held-out assessment files. Run the commands in order
to finish writing PNGs before scoring them. The archive stores the
development data, inputs to the comparison and [checksums](../run/claims/hashes.json).

```bash
python3 -m claims.propose
python3 -m claims.fit
python3 -m claims.score
python3 -m claims.render
python3 -m claims.audit
python3 -m claims.edits
python3 -m claims.report
python3 -m claims.gallery
python3 -m claims.check_browser
python3 -m unittest claims.test_claims
python3 -m claims.bundle generator.zip
```
