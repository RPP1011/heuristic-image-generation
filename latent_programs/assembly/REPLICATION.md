# Can one edit survive a change of view?

Freeze the [validation-selected cut](PARTITION.md) before reading any new evaluation identities. Take the next 128 eligible test identities after the 128 original and the 128 reference silhouettes used for generation coverage. Use ranks 257–384 after [file-stem filtering](PROTOCOL.md). The only inputs for program inference are two binary 32² silhouettes. Keep the 20-byte dictionary, three oblique cameras, 2,048 samples, renderer and neutral blue shading fixed. Generate the code and groups before reading labels.

1. Replicate [semantic click selection](EDITS.md) over all segments covering at least 5% of the reference. Require a mean overlap improvement of at least .03 over the original four-way tree and equally sized nearest set, with positive lower paired 95% intervals. Compare with three equal-count height bands to isolate the benefit beyond the upright prior.
2. For the largest labeled segment per object, use that same favorable click and render the selected group in orange in three views. Compare foreground pixels with red above blue against the reference recolor, using intersection over union, zero for empty union. Average cameras equally within each object. Report whole-object paint too, since the largest segment can cover much of the subject. This evaluates the dominant segment only. It is sensitive to incorrect reconstructed geometry, visibility and paint bleed.
3. Use paired bootstrap intervals over 128 identities, seed 112, 10,000 draws. For visible improvements require positive lower bounds for pixel IoU against the original tree and matched nearest set. Only claim a benefit beyond the supplied vertical prior when the interval against equal-count bands excludes zero in favor of the cut. Report spill, misses and the whole-object control even on failure. This tests consistency of a 3D selection carried to several cameras. It does not test independent rediscovery from the new views.

## Fresh results

**The adaptive cut improved both part selection and painted pixels over the three local controls.** Recoloring the entire object remained competitive when targeting the largest segment. Selecting the intended 3D points and generating a visually accurate object are separate challenges.

| Selection | 3D IoU, all eligible parts | Pixel IoU, largest part | Paired pixel gain of cut [95% interval] |
|---|---:|---:|---:|
| Original four-group tree | .432 | .306 | +.092 [.068, .116] |
| Equal-sized nearest neighborhood | .459 | .350 | +.048 [.027, .070] |
| Equal-count vertical bands | .480 | .335 | +.063 [.043, .084] |
| Adaptive upright cut | **.552** | **.398** | — |
| Entire object | — | .389 | +.010 [−.027, .045] |

The 3D gains were .120 [.089, .152] over the original tree, .093 [.067, .120] over the matched neighborhood and .072 [.048, .095] over equal-count bands. With the cut, the selected points covered 73.6% of the target on average, up from 58.7% with the tree. The average share of the edit falling outside the target fell from 29.6% to 26.9%. The selected share of generated points increased from 28.6% to 37.9%. Only the neighborhood control matches this count for each click.

In the images, the cut beat equal-count bands on 88/128 subjects. The gallery produced by `assembly.edit_sheet --references` spans seven equally spaced ranks by this gain. ID 330 shows a table-like top selected much more completely (+.408). On ID 384, the reconstructed top is already fragmented and the click selects a small fraction of it (−.168). Geometry errors limit the usefulness of the edit.

The largest segment occupied 60.6% of reference points on average. The interval against the whole-object recolor spans zero. This motivated an additional analysis of smaller segments using exactly the same programs, click rule and camera views.

## Secondary analysis after seeing the largest-part results

Score all remaining eligible clicks, then average clicks within each object before averaging objects. Four subjects had only one eligible click and contribute to the full set only. The 217 remaining queries include all eligible segments except the largest, including any ties after the first. Reuse the original 128 primary scores and combine them with the additional queries for the full set.

| Visible overlap | Tree | Matched neighborhood | Equal-count bands | Whole object | Adaptive cut |
|---|---:|---:|---:|---:|---:|
| Other segments, 217 clicks on 124 subjects | .271 | .266 | .289 | .194 | **.307** |
| All segments, 345 clicks on 128 subjects | .280 | .298 | .305 | .279 | **.341** |

For the smaller segments, the gain over equal-count bands was .017 [.005, .030] and the gain over painting the entire object was .113 [.093, .132]. The corresponding full-set gains were .036 [.025, .048] and .062 [.039, .085]. These intervals are exploratory and unadjusted for multiple comparisons. Every query gets a favorable 3D click, including clicks that would be hidden from some views. The references supply both the target and the click for scoring. The labels never determine the predicted groups. Overlap around one third still leaves substantial room for improvement.

## Reproduce

With the [assembly dependencies](README.md) and [frozen scores and weights](../run/assembly_contact_scores.json), run from `latent_programs`. No training or Runpod charges were needed for this replication.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m assembly.fetch
python -m assembly.replicate
python -m assembly.smaller
python -m assembly.edit_sheet --references
```

[Primary traces and scores](../run/assembly_replication.json) · [Other clicks and combined scores](../run/assembly_smaller.json) · [Generated edit demonstration](CONTACT.md) · [Original screening and graph cut](PARTITION.md)

The ranked panel is saved as `cache/assembly/new_edits.png`. The generated example in `cache/assembly/move.png` uses only programs and weights. To repeat a scored edit without a reference, pass the stored `trace.hex` as `--hex` and `query.group` as `--piece` to `python -m assembly.replay`.

The next test should separate structures at the same height. Compare local attachment coordinates against this upright baseline, and measure whether an edit survives a rotation of the input frame. A useful control should preserve the group with no semantic labels and no restatement of the click after rotation.
