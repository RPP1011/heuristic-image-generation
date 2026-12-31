# What changed when the same shape could appear anywhere?

[Weights](../run/assembly_local.npz) · [Table decisions](../run/assembly_supports.json) · [Held-out cases](../run/assembly_range.json) · [Generation without a target](PART_GENERATE.md)

**Storing precise placement helped more than adding a sharing rule.** On 128 new ShapeNetPart objects, a five-part program reached 70.1% silhouette overlap against 67.0% for PCA at 20 bytes per object. The visible overlap of a selected region rose from 37.5% to 46.0%. Finding the same physical part in two independent observations remains unreliable.

This is a geometry-assisted still-image experiment. The input is six simulated depth views in a supplied upright coordinate system. The generator draws an untextured surface from quantized weights and uses the [shared image renderer](../stills/surface.py) for all views. There is no image retrieval in decoding. These tests leave open RGB discovery, stability over time, realistic appearance and general image synthesis.

## Why the table works

![Reusing one prototype in four places and rotating just one instance](supports.png)

The [old dictionary](BUDGET.md) gave each corner a different set of weights. The new encoder can choose any of 64 local density patterns at any position. On development object 545, the [recursive splitter](split_parts.py) separates 747 upper cells from 108 lower cells at Y = 0. It divides the lower branch at X = 0, then each half at Z = 0. The resulting supports contain 28, 26, 28 and 26 cells. Axis cuts, a preference for narrow junctions and a five-piece budget are design choices. No table or leg labels guide the cuts.

The four supports independently choose **53, 15, 16 and 16** by cosine similarity. Forcing a shared choice for equal quantized sizes and masses gives shape 16 the highest summed similarity. The top keeps 49. The [trace](../run/assembly_supports.json) records the split, scores, box endpoints, sample counts and edit.

| Support address | Shape 15 | Shape 16 | Shape 53 |
|---|---:|---:|---:|
| 0 | .779 | .837 | .970 |
| 1 | .945 | .837 | .771 |
| 3 | .777 | .914 | .821 |
| 4 | .856 | .902 | .808 |
| Sum before rounding | 3.357 | **3.490** | 3.369 |

In the training index, 712 pieces on 464 objects use shape 16. In 618 of these placements, Y wins the longest-axis comparison of quantized widths, with ties resolved in XYZ order. Much of the slender vertical appearance comes from the box. The weights describe a density inside that box. These counts do not establish a semantic concept of a leg. One of the 64 learned entries, ID 50, occurs only once.

Sharing improved three-view overlap on this example from .8753 to .8879. This table motivated the design and is excluded from the new test groups. For a manual rotation of part 0, exactly 129 points moved and all 1,919 other coordinates remained identical. The selected support is occluded from the first camera. The rotation axis is a command, with the center inferred from neighboring surfaces. A real mechanical joint has yet to be learned.

## Which mechanism improved held-out images?

The [first protocol](LOCAL_PROTOCOL.md) and [results](../run/assembly_local.json) cover eligible test ranks 769–896. A shared vocabulary with coarse positions and widths reached .6825 silhouette IoU, ahead of .6438 for the same boxes with the average learned density, but behind PCA at .6909. Keeping precise bounds in a diagnostic with extra information reached .7392. Forcing equal-size, equal-mass parts to share a shape applied to 63 objects, changed 42 and hurt 29 of those. Mean overlap on changed objects fell from .6873 to .6735. The default encoder keeps choices independent.

The [second protocol](RANGE_PROTOCOL.md) froze the same weights and tested ranks 897–1024. Each object contributed 1,024 surface samples to make the six 32 × 32 depth images and 1,024 disjoint samples for scoring. No oblique image was an input. Each decoder generated 2,048 points. We averaged the three oblique cameras per object before computing paired 95% percentile intervals with 10,000 object resamples. The two cohorts differ in both identities and sampling. Compare rows within this table.

| Decoder | Silhouette IoU ↑ | Visible edit IoU ↑ | 3D click IoU ↑ | Mean distance ↓ | 3D F1 ↑ | Loose pixels ↓ | Loose points ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| PCA | .6704 | .3752 | .5976 | .0428 | .9005 | 2.32% | 1.00% |
| Regional vocabulary | .6557 | .3962 | .6168 | .0464 | .8682 | 1.90% | 2.05% |
| Coarse part boxes | .6558 | .4125 | .6213 | .0490 | .8587 | 3.19% | 11.33% |
| Exact boxes, mean shape | .6483 | .4467 | .6246 | .0585 | .7840 | 0.26% | 1.16% |
| Exact boxes, learned shapes | **.7011** | **.4599** | .6229 | .0425 | .9015 | 2.20% | 6.35% |

- **Shape fidelity passed the screen.** Exact bounds beat PCA on 74 of 128 objects by a mean 3.07 percentage points (95% interval +1.51 to +4.73). The gain over coarse boxes was 4.53 points (+3.81 to +5.28). Shape choice added 5.28 points over the mean density (+4.20 to +6.42). Mean 3D distance was marginally lower than PCA, with an interval spanning zero.
- **Visible selection improved over PCA on 88 objects.** Every method uses the same [three adaptive height groups](partition.py). A simulated click near the center of the largest reference segment selects one group in 3D, which is painted across all views. The labels only supply evaluation clicks and targets. The gain over PCA was 8.47 points (+5.33 to +11.55). The gain over a mean density in the same boxes was only 1.32 points (−1.78 to +4.15). This weakens the case that the learned shape IDs explain the edit result. For clicks across all eligible segments, the 3D gain over PCA also includes zero. Selecting one of the five original pieces directly gave only .5317.
- **Connectivity improved against coarse boxes only among the two main comparisons.** Loose pixels and points both fell, with paired intervals below zero. Against PCA, 5.35 percentage points more samples lie outside the largest 3D component (+3.14 to +7.71). A connected blob can score well here. [Definitions](coherence.py) use eight-connected pixels and a .12 radius for points.
- **Individual failures are large.** Row 897 lost 21.7 points of silhouette overlap against PCA, even as the visible edit improved. Row 971 lost 44.3 points on the edit. Row 1003 gained 35.3 points on shape but the edit still reached only .303. [Rebuild the comparison](range_board.py) for seven evenly spaced ranks including both extremes. The board containing scoring surfaces stays local.

## Does the same part persist?

[Separate observation test](part_repeat.py) · [Matches and scores](../run/assembly_part_repeat.json)

In the first cohort, we encoded two disjoint sets of 640 samples independently with the coarse code. We then measured whether each matched pair of parts claimed the same subset of 768 unused probe points. The [assignment](part_transfer.py) uses centers, robust bounds and covariance, with no labels. The rotated case estimates orientation, stores a four-byte rotation, aligns the second shell and rasterizes it again. Even the supplied rotation control incurs that second rasterization.

| Mean part IoU | Reuse order | Centers | Centers and shape |
|---|---:|---:|---:|
| Same upright frame | .3500 | .4337 | .4533 |
| Estimated rotation | .2725 | .3628 | .3858 |
| Supplied rotation | .2879 | .3752 | .4038 |

The shape cue added .0196 (.0084 to .0314) upright and .0230 (.0111 to .0355) after alignment. It missed the required .02 improvement in both conditions because of the upright result. A separate semantic click test using the five pieces scored .5383 against .5189 for a same-size neighborhood and .5994 for three height groups. It also missed its .03 threshold. A semantic label may cover several instances. A rigid edit in one stored program cannot establish that a new observation will recover the same instance.

[Reference-free generation](PART_GENERATE.md) used the coarse dictionary and the stored training program index. Two records stayed fixed and three came from other training objects. Conditioning on neighboring boxes reduced loose points from 14.87% to 9.23% in 128 matched draws. The [gallery](part_generate.png) includes disconnected and merged objects. These are recombinations of learned records, with no pasted image layers. The precise-bound method still needs a separate test of generation without a reference.

## Representation and replay

[Training](local_fit.py) splits 2,048 training objects into 10,240 pieces, orders axes by quantized width and normalizes each piece into a 12³ grid. The feature is the square root of a smoothed density. Spherical k-means uses seed 968 and 20 iterations. Each of 64 prototypes stores 1,728 unsigned bytes, totaling 110,592 bytes. The [archive](../run/assembly_local.npz) also includes the mean, training program index and fit history. No category or segment labels enter fitting.

The [coarse format](part_words.py) stores five ordered 32-bit records. The [new format](range_words.py) stores a multiset. Each record has three inclusive cell intervals, with 528 choices per axis, and a six-bit shape ID. Ranking five unordered records with repeats takes 159 bits. The last bit selects either box area or area raised to .65 to allocate samples. The encoder minimizes absolute error in the observed sample fractions. [Decoding](range_program.py) uses the same frozen densities raised to the fourth power and stratified sampling. Bounds are exact on the 32-cell grid. The 20 bytes cover the object only. Shared weights, camera settings, user edits and optional debugging traces are separate.

From `latent_programs` with Python 3.12 and DejaVu Sans, the following work without dataset downloads.

```bash
python -m pip install -r joints/requirements.txt -r assembly/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m assembly.local_board
python -m assembly.replay --ranges 4d2de1012a5b1f03e1ec37045ebb435a579b157a \
    --set 0=16 --set 1=16 --piece 0 --spin 0 0 -32 --out cache/assembly/leg
python -m assembly.part_generate
python -m unittest discover -s assembly -t .
```

The [editor](part_edit.py) roots a minimum spanning tree at the largest sampled piece and estimates each contact from up to eight closest point pairs. It rounds pivots to 1/256. Use `--branch` to move descendants, `--shift X Y Z` for translation in steps of 1/32, and `--rotation HEX` for global orientation. The root spins about the origin. Commands address input indices. After a shape change the canonical order can change, especially for identical boxes. Read `old_to_new` in the output JSON. Its `after` code contains shape substitutions. Replay the pose commands too to recover the edited view.

For scoring, [fetch](fetch.py) verifies pinned Hugging Face shards against [hashes](hashes.json). Use the shipped weights to reproduce the results.

```bash
python -m assembly.fetch
python -m assembly.local_board --measure
python -m assembly.local_study
python -m assembly.part_repeat
python -m assembly.range_study
python -m assembly.range_board
```

**Incremental compute.** One bounded Runpod CPU fit on cpu5c, eight vCPUs, 16 GB, six workers, no attached volume. The command in a separate Python 3.12 slim checkout was `timeout 355 bash assembly/local_job.sh`. The pod reached EXITED within 48 seconds of creation. At $0.28/hour that is about $0.0037 in list-price compute, excluding any billing minimum or other charges. Evaluation ran locally. The fitted archive is 121,137 bytes with SHA-256 `6b11d0222dd2127e4fe1be87a3d5ac7f22062c5921537f6e187bd2e8453a0751`. No further paid training follows from this result.
