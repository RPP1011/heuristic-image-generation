# A 20-byte object plus four bytes of rotation

**We can often recover the upright direction even when the complete pose is wrong.** With the correct source object supplied, registration of the learned code recovered the up direction within 15° for 120/128 subjects. Only 76/128 were within 15° on the full rotation, and 33 were off by over 90°. An edit defined by height can survive a half-turn around the vertical axis. A left-side edit would have no such guarantee.

[Protocol](ROTATION_PROTOCOL.md) · [128 pose traces](../run/assembly_pose.json) · [Gallery ranks](../run/assembly_identity.json) · [Identity loss from compression](COMPRESSED_ID.md) · [Revised 20-byte layout](MEMORY.md)

## What is hidden

Start with 128 new ShapeNetPart objects. Split each into 640 samples for the initial six depth maps, 640 other samples for another six maps after a random rotation, and 768 samples reserved for scoring. Observations are quantized, independently visible grid cells. We supply the origin, scale and the upright frame of the initial observation. Ground-truth labels supply simulated source clicks and evaluation targets only. Scoring samples are absent from both inputs. The initial program uses direct projection of the first range field. Its code, the second shell and a known source identity suffice to estimate the rotation. No depth or angle of a scoring camera is used in the search.

## Finding the right identity

Compare the uncompressed shells first, searching all 128 possible identities. The [invariant descriptor](RECOGNIZE.md) compares principal spreads, radii, interpoint distances and spans using fixed weights. The [reranker](reidentify.py) uses rigid registration on the five nearest candidates.

| Rule | First match correct | In top five | Mean reciprocal rank |
|---|---:|---:|---:|
| RMS radius | 13 | 57 | .262 |
| Covariance eigenvalues | 91 | 126 | .826 |
| Invariant descriptor | 113 | 127 | .935 |
| Register the five candidates | 127 | 127 | .993 |

The descriptor improved by .172 [.109, .234] over eigenvalues. Reranking gained .109 [.055, .164] over the descriptor. A separate check limited comparisons to the same category after primary scoring. The descriptor found 113/126, eigenvalues 99/126, with an 8.7% chance baseline. Two singletons were excluded. The gallery here stores full shells, unlike the compressed comparison. The following pose and edit numbers are conditional on correct identity.

## Rendering in the recovered pose

[Registration](register.py) aligns principal axes and resolves signs by skew for the simple control. Try all 24 right-handed permutations and signs, comparing mean symmetric nearest distance. Start up to six iterations of robust point-to-plane ICP from each of the top three. Keep the smallest symmetric error encountered. The trace records residuals and the gap between the best two initial candidates. The gap is not a calibrated probability. Each estimated rotation is encoded and decoded through a [four-byte quaternion](rotor.py). On 10,000 synthetic rotations its mean error was .085° and maximum .196°.

| Pose method | Median error | Median up error | Silhouette IoU | Paint IoU |
|---|---:|---:|---:|---:|
| No motion | 133.0° | 90.0° | .352 | .159 |
| Signed axes | 98.6° | 9.4° | .563 | .283 |
| 24 candidates | 17.9° | 4.9° | .595 | .329 |
| Refined registration | 7.5° | 2.6° | .614 | .351 |
| Register both uncompressed shells and render the learned code | 1.3° | .7° | .620 | .360 |
| Register and render the equal-rate PCA shape | 4.1° | 1.7° | .644 | .355 |
| Supplied pose with learned shape | 0° | 0° | .622 | .364 |

The learned program's refined pose gained .052 [.041, .064] silhouette overlap and .068 [.049, .088] visible edit overlap over signed axes. Refinement helped over the 24-candidate search by .020 [.014, .025] and .022 [.012, .034] respectively. PCA won silhouette overlap by .029 [.021, .037]. The search passed its threshold. A representation advantage failed. Even the correct orientation leaves a large image error. The images use the original blue shading with the selected group in orange, measured for the largest eligible segment over three oblique cameras. These are depth-assisted synthetic views.

## Finding a group again on fresh points

For each of 342 eligible clicks, snap the initial click once to the decoded shape. Use the two boundaries of the upright cut in the estimated object frame to classify the new shell. Transfer its selection to reserved points for evaluation by nearest neighbor. Average clicks within identities. This assignment can be evaluated separately from replaying an edit on the original stored points.

| Transferred selection | Mean part IoU |
|---|---:|
| Original heights in the world frame | .223 |
| Signed axis estimate | .396 |
| Coarse orientation | .498 |
| Refined orientation and stored heights | .526 |
| Recut the second shell and reuse group order | .508 |
| Nearest classified source point after alignment | .522 |
| Same number of nearest points to the moved click | .431 |
| Pose from both uncompressed shells | .551 |
| Supplied orientation and stored heights | .556 |

The refined heights beat signed axes by .130 [.096, .167] and the matched spatial edit by .096 [.071, .122]. The difference from nearest source membership was only .005 [−.001, .010]. Most of the demonstrated benefit comes from knowing how to line up the object. The heights are a compact way to describe the group and have no established advantage over all simpler transfers.

## What the weights cannot fix by themselves

The [cut search](partition.py) is explicitly restricted to the vertical coordinate. Once the cut heights are set, any two points at the same height get the same group, even with perfect geometry. A synthetic [test](test_pose.py) shows this on two separated columns. In a separate [label-assisted diagnostic](ceiling.py) on the 768 reserved points, give an oracle perfect geometry and let it choose any single vertical interval for each segment, with no obligation to use the click. Its mean IoU was .832. Even this oracle fell below .5 for 45 of the 342 clicks. Choosing the best of three coordinate axes per query raised mean IoU to .868. Selecting the best of the three actual adaptive height groups on the perfect surface reached .587. The gap to .832 shows that interval placement and the fixed three-group hierarchy also matter. [Per-click ceilings](../run/assembly_ceiling.json) are evaluation only.

## Reproduce

From `latent_programs` after [installing dependencies](README.md), the first replay command needs only weights. It uses the first identity, 385. The 20-byte geometry and four-byte rotation are separate from the edit command. Local edits happen before the global rotation. The rotation may push outlying decoded samples outside the fixed rendering cube.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m assembly.replay --hex dab5db82d3c481d024803f80014c00d080063019 --piece 2 --rotation f594c4be --out cache/assembly/rotated
python -m assembly.fetch
python -m assembly.reidentify --confirm
python -m assembly.pose_transfer --confirm
python -m assembly.pose_board
python -m assembly.ceiling
python -m assembly.domain
python -m assembly.compressed_id
```

The local sheet `cache/assembly/pose.png` shows seven equally spaced ranks by rotation error including failures. This study used the existing Runpod weights, with zero incremental Runpod spend. Neither identity nor pose recovery in this experiment is a new learned neural module.
