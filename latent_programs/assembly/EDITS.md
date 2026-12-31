# Does one click recolor the intended part?

[edits.py](edits.py) scores an inferred 3D partition on a held-out identity. Keep the reference segment labels out of prediction. The evaluator uses those labels to simulate a favorable click, define the intended segment, and compute a ceiling. No label matching is required between the two partitions.

## Click and edit

Pass reference `points` (N × 3), integer `labels` (N), predicted `xyz` (M × 3) and integer `parts` (M). Both point clouds must be finite, nonempty and in the same canonical frame. No alignment or rescaling is applied.

1. Use each reference label covering at least 5% of the cloud, including exactly 5%. For 2,048 points the minimum is 103. Choose the segment's sampled point closest to its centroid. Disconnected regions with one semantic ID contribute one click collectively.
2. Snap that reference point to the nearest predicted point in Euclidean distance. Recolor the entire inferred group containing it.
3. As a spatial control, recolor the K predicted points closest to the same snapped location, where K is the inferred group's size. Neither edit gets the true segment size. Distance ties use the earliest input row.

`clicks` returns JSON-compatible records ordered by reference label. For example, a renderer can make an independent edit for each query with

```python
from assembly.edits import clicks, score

for c in clicks(points, labels, xyz, parts):
    anchor = points[c["anchor"]]
    snapped = xyz[c["snap"]]
    selection = parts == c["group"]
    assert selection.sum() == c["count"]
    recolored = colors.copy()
    recolored[selection] = highlight

metrics = score(points, labels, xyz, parts)
```

## Reading the scores

Each reference point inherits the edited status of its nearest predicted point. Count target points T, selected target points H and selected non-target points F on this reference cloud. For both `group_` and `nearest_` the suffixes have these definitions.

| Suffix | Definition | Interpretation |
|---|---|---|
| `iou` | H / (T + F) | Target overlap, higher is better |
| `recall` | H / T | Fraction of the intended part reached |
| `spill` | F / (H + F) | Fraction of the transferred edit outside the intended part |

`edited_fraction` is K/M before transfer. `snap_distance` is the anchor-to-prediction distance in canonical units. Matching K does not guarantee matched surface area after transfer. Predicted points without a nearest reference assignment never affect overlap. Missing geometry can also inherit a distant point's selection. Interpret alongside geometry error and snap distance.

`oracle_iou` is the largest IoU attainable by **any union** of whole inferred groups. The oracle sees the answer and can omit the clicked group. It has no length or point budget. `oracle_groups` counts the fewest groups achieving this optimum. A highly fragmented partition can score well on this ceiling while requiring many edits.

To compute the ceiling, let each transferred group contribute h hits and f false positives. At optimum ratio r, adding a group improves a candidate with ratio r exactly when h > r f. An optimal union therefore contains all groups with h/(h+f) above r/(1+r) and can omit ties. Sort by decreasing purity and take the shortest prefix attaining maximum IoU. [Synthetic tests](test_edits.py) check this against exhaustive subset search.

`score` averages each field equally over eligible labels within one identity. An identity without eligible labels returns no clicks and raises `ValueError` on scoring. Report omitted identities explicitly and average identities equally for population comparisons. These metrics measure geometric edit selection. They do not establish recognition from random clicks, successful recoloring after rendering or independent physical motion.
