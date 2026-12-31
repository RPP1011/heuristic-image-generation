# Pair framing

The [sizing check](DIAGNOSIS.md) found a large compression of relative
sizes. The [current paired planner](../contours/generate.py) scales
each subject so that its longest high-opacity side is about 106 pixels
before jitter, subject to a lower bound on source extent. Thin shapes
can have less area, but a change in the indicated extent in the original
photo has little direct influence. The same subjects appear in the
[background comparison](../backdrops/README.md).

We measured projected area in programs and visible area in the previous
[shard 10 evaluation](../run/referents/matches.json). The two differ.
One counts high-opacity sites before occlusion. The other counts the
union of visible annotated instances of the named category. This is
a post hoc development comparison. No sizes from annotations enter
generation.

| Measure | Observed | Program on same terms | Program minus observed, 95% interval |
|---|---:|---:|---:|
| Smaller area, % of image | 4.87 | 7.01 | +2.14 [1.50, 2.71] |
| Larger area, % of image | 18.42 | 10.10 | −8.32 [−9.86, −6.83] |
| Absolute log₂ area ratio | 2.18 | 0.54 | −1.64 [−1.76, −1.51] |
| Area ratio ≥ 4, % | 49.70 | 0.16 | −49.55 [−53.71, −45.43] |

The larger term agreed 44.73% [42.23, 47.04] of the time with ties
worth half. These are photo-weighted averages over 760 pairs from 481
photos with 1,085 eligible mentions of 59 original terms. We used all
four seeds. The 275 unique combinations overlapped the challenge in
only two cases. None of the 100 challenge pairs at its assigned seed
reached a fourfold area difference. The challenge images are a separate
sample and were never matched to real photos.

Run `python3 -m framing.diagnosis` and
`python3 -m unittest framing.test_diagnosis` in `latent_programs/`.
The [program measurements](../run/framing/projected.json),
[evaluation areas](../run/framing/observations.json) and
[results](../run/framing/diagnosis.json) use the existing Cloud CPU.
There was no fitting or Runpod charge for this check.
