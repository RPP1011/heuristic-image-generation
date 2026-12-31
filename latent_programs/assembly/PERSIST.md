# Does an edit follow the same part after a turn?

[Protocol](PERSIST_PROTOCOL.md) · [Both sets of scores and decision traces](../run/assembly_persist.json) · [Frozen weights](../run/assembly_local.npz) · [Upper bounds](../run/assembly_persist_audit.json) · [Separate connectivity test](RESAMPLE.md)

**Keep the program for a rigid object.** When a new observation requires a new program, using the old boundaries improves on cutting the object afresh and matching the pieces. On depth inputs, assigning the nearest source point's part to each newly decoded sample did almost as well on visible edits. Carrying the original program forward and changing only the pose did better than either.

![Initial selection, rigid replay, rediscovery and persistent cuts on five depth inputs](persist_depth.png)

## How it works

For each of 128 fresh identities, take two disjoint sets of 640 surface samples and reserve a further 768 for scoring. Apply a different random rotation to the second sample set for each object. No true rotation is supplied to the encoder. The identity, center, scale, calibrated cameras and initial upright frame are known. The test simulates different observations of an unchanged rigid object. It does not test a part moving independently between captures.

1. Observe either six 32 × 32 depth maps or six [flat RGB projections](rgb_hull.py). The latter give three unique silhouettes against a known background. Intersect their back-projections and keep the exterior visible cells. Exact agreement with all six foreground masks still admits different shapes. The [checkerboard test](test_rgb_hull.py) constructs a pair. No depth or shading is passed into that reconstruction.
2. [Register](register.py) the transient source and target shells. Store orientation in a four-byte quaternion. The [20-byte program](LOCAL.md) contains five exact grid boxes, density IDs and a sampling bit. A new view can change the order of the pieces in the code. A program index alone has no permanent meaning.
3. [Recover a tree](address.py) by choosing the widest plane gap separating whole boxes, resolving ties by balance, axis and threshold. The tree need only preserve assignments inside the boxes. Empty gaps need not recover the original split. Route the aligned second observation through the tree. [Update](persist.py) the endpoints and choose the highest cosine density match separately for each occupied piece. Keep the old record if its region is empty. Repack and carry the selected address through the permutation. No original split trace or reference label is required. The recorded confidence field is a cosine score, with no probability calibration.
4. For the competing rediscovery method, split the second shell independently. Match pieces one to one using centers, bounds and covariance. The nearest-point control labels each sample of that same fresh decoding using its nearest decoded source sample. The replay control only uses the target to estimate pose. The output renderer, camera angles and quantization are shared. Each output state uses 20 shape bytes, four pose bytes and an edit command. The stored traces are for inspection.
5. Simulate one 3D click per scoring component at the source. Snap once to the source program. On the target, move the selection 4/32 along the initial X axis toward the center according to the click's side, then apply the pose. Paint the translated samples orange. Reference labels define the evaluation clicks and scoring regions only. The renderer can clip outlying points, including points moved beyond the rendering cube.

## What counts as the same part?

**Consistency** measures whether probes are assigned to the same address on both sides of the rotation. An arbitrary partition can be consistent. **Component overlap** asks whether the transferred selection actually matches an external region. Link same-label source and probe points within .12 to separate disconnected instances, retaining regions with at least 16 source and 20 probe points. This can split thin, sparsely sampled surfaces too. **Semantic overlap** repeats the click test without separating disconnected regions. A single label can contain all four legs of a table.

**Visible edit overlap** compares translated orange pixels against the true rotated and translated probe rendering. Use the largest eligible component of a label with multiple eligible components, otherwise the largest eligible component. Average all three oblique views, with empty unions scored zero. The same procedure yields whole-object silhouette overlap. All estimates average within each identity first.

## Results

Each modality covered 465 component clicks on the same 128 objects, including 59 with multiple eligible components sharing a label. The source program was re-ordered on 78 depth and 100 RGB cases. Two of 640 piece updates fell back to the old record in each modality. The rotation was within 15° on 98 depth and 101 RGB inputs, while 24 and 18 respectively missed by over 90°.

| Input and rule | Consistency | Component | Semantic | Visible edit | Silhouette |
|---|---:|---:|---:|---:|---:|
| Depth, keep shape | .834 | .521 | .523 | .355 | .639 |
| Depth, rediscover and match | .388 | .423 | .434 | .271 | .605 |
| Depth, nearest membership | .759 | .516 | .519 | .318 | .608 |
| Depth, three heights | — | .489 | .597 | .269 | .601 |
| Depth, preserve cuts | .744 | .517 | .517 | .321 | .606 |
| RGB, keep shape | .828 | .535 | .518 | .339 | .629 |
| RGB, rediscover and match | .337 | .361 | .375 | .207 | .536 |
| RGB, nearest membership | .753 | .529 | .515 | .262 | .540 |
| RGB, three heights | — | .464 | .564 | .209 | .533 |
| RGB, preserve cuts | .703 | .505 | .494 | .249 | .542 |

Against rediscovery, preserving the cuts cleared the persistence and transferred edit screens. Depth component overlap gained .094 (paired 95% interval .065 to .124) and visible edits gained .051 (.026 to .077). The corresponding RGB gains were .145 (.114 to .176) and .041 (.022 to .062). The mean silhouette did not decline.

The broader comparison failed. Against nearest membership, depth visible edits gained just .003 (−.009 to .014), while RGB lost .013 (−.026 to −.001). Against rigid replay, depth lost .033 (−.048 to −.020) and RGB lost .091 (−.111 to −.072). Re-encoding also rasterizes the second observation again after alignment. This experiment cannot separate that loss of detail from changes to the fitted shapes. Results on controlled RGB silhouettes should not be extrapolated to photographs with clutter and occlusions.

Among the 59 objects with a split label, depth visible IoU was .192 for preserving cuts, .151 for rediscovery, .173 for nearest membership, .199 for a same-count neighborhood and .217 for replay. The example at row 1065 is the best of these by updated overlap, .701. Its replay reached .714. Row 1036 scores zero with a 179.8° pose error. Even with only 1.1° of pose error, row 1064 scores .126 because the initial selection includes much of the chair back. All the galleries use five equally spaced ranks on this subset, including the extremes.

![Same comparison with calibrated RGB silhouettes](persist_rgb.png)

## Why a five-bit command?

A [post hoc audit](persist_audit.py) uses the stored refreshed programs and examines all 31 nonempty selections. The final three columns use the correct answer for each query. They measure expressibility and are unavailable at inference. The corrected-pose column changes only where we query the already updated cloud. It cannot undo mistakes made when encoding the second observation.

| Input and target | One clicked piece | Corrected pose | Automatic union | Best piece | Best union retaining click | Best union |
|---|---:|---:|---:|---:|---:|---:|
| Depth, component | .517 | .551 | .529 | .575 | .646 | .669 |
| Depth, whole label | .517 | .516 | .635 | .551 | .694 | .701 |
| RGB, component | .505 | .537 | .493 | .556 | .631 | .650 |
| RGB, whole label | .494 | .497 | .589 | .532 | .666 | .678 |

For a whole-label request, the [automatic union](selection.py) finds the subset of source pieces that best overlaps the clicked height band while retaining the clicked piece. It transports this subset through the recorded index permutation. It uses no labels. The higher whole-label score did not carry to individual components. These numbers are exploratory because the rule was proposed after inspecting these objects. See the [separate confirmation](EXPAND.md) against directly applying the height band on fresh objects.

## Reproduce

From `latent_programs` after [installing dependencies](README.md), replay the updated part from case 1065 and select four supports on the earlier development table. The five bits run from part 4 at the left to part 0 at the right. This command supports painting and translation. Contact rotation takes one pivot via `--piece`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m assembly.replay --ranges 151f2695f61c29d79ca4d07a4a8049c5a13b0b67 \
  --piece 2 --shift 4 0 0 --rotation a3af8155 --out cache/assembly/follow
python -m assembly.replay --ranges 4d2de1012a5b1f03e1ec37045ebb435b1554dca5 \
  --pieces 11011 --shift 0 -2 0 --out cache/assembly/alllegs
python -m assembly.persist_board
```

For the full study use the pinned shards. The local reference boards add the shifted scoring surface and verify both sets of per-view overlap values for each displayed method.

```sh
python -m assembly.fetch
python -m assembly.persist_eval --confirm
python -m assembly.persist_audit
python -m assembly.persist_board --references
```

These runs used the existing Runpod weights and local CPUs. Incremental Runpod spend was $0.
