# Can unmapped regions teach us a new primitive?

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

We recovered six kinds of repeated bands and three two-dimensional patterns from unlabeled photographs. You can insert them by name or let the image encoder propose them. They remain experimental. Local repetition carries useful information inside a region. These results give little evidence for predicting how far a pattern extends, or for recognizing its parent object.

![Nine shared polygon programs at a common display size](../run/shared_vocab/primitives.png)

## Find gaps in an encoding

Use the [runtime dependencies](README.md) and new destination paths from `latent_programs/`.

```sh
python3 -B -m shared_vocab encode photo.jpg seen
python3 -B -m shared_vocab unmapped seen/latent.json photo.jpg gaps
```

The [reverse map](residual.py) starts from the oriented input's content rectangle. It excludes exporter padding and the union of the source measurements. A match box reserves its interior. The horizontal split reserves its contrast bands over visible columns. Repeated segments reserve narrow strips with a one-pixel margin. Each section counts once even where measurements overlap. Moving an entity leaves its evidence fixed. The mask never consults rendered pixels, color similarity, rejected matches, aliases or role annotations.

`mask.png` is white at unclaimed pixels in the input frame. `unmapped.png` grays out reserved regions for inspection and omits legacy padding. `coverage.json` reports the counts. The latent and decoder have no dependency on these files. Use this with the default structural encoder. In detail mode only labeled subjects have source measurements, so fitted appearance regions would be counted as free.

Across the [36 previously inspected photos](../run/shared_vocab/residual_coverage.json), 592,039 of 663,040 content pixels (89.3%) fell outside the recorded measurements. This measures evidence coverage. Large empty walls count, and a bad match can still hide a useful area. It does not measure reconstruction error or the proportion of unrecognized objects.

The optional [surface pass](SURFACES.md) reduces unmapped area on these same photos to 16.0%. It retains the previous measurements and records exact additional inliers in the source index.

## Use the learned shapes

```sh
python3 -B -m shared_vocab.motifs experimental.json
python3 -B -m shared_vocab --catalog experimental.json plan "two dotted grids" pair
python3 -B -m shared_vocab --catalog experimental.json encode photo.jpg extended
python3 -B -m shared_vocab --catalog experimental.json locate extended/latent.json
python3 -B -m shared_vocab --catalog experimental.json render extended/latent.json replay
```

For a hand-written example, bypass both encoders and render the following with the same experimental catalog.

```json
{
  "vocabulary": "b4462be20edc158b",
  "structure": {},
  "instances": [
    {"concept":"diagonal_bands","position":[72,116],"size":112},
    {"concept":"dotted_grid","position":[188,132],"size":88}
  ]
}
```

Move one instance by ID or name with `edit`. The shared dictionary stores the outline of one unit once. A normal instance holds the concept and pose. The compiler expands a row to three complete cells or a grid to two by two. The extra observed period allows a phase offset. Each cell gets a local transform. Shared dark material and repetition counts are programmed. The geometry and relative spacing of marks within the cell come from cross-photo votes. The extracted shapes are coarse and sometimes have visible seams. The six band shapes partly overlap the existing procedural stripe vocabulary.

[The optional matcher](motifs.py) runs after accepted catalog and geometry decisions. It scans up to 160 pixels on the long side and attaches at most three disjoint matches with profile agreement at least 0.59. It records their input boxes in `source.json`. The ordinary catalog and its vocabulary revision are unchanged. We have no calibrated object confidence for these matches. For example, a bench seat (COCO 33753) yielded diagonal bands. A picture wall (10428) got an implausible dotted grid. In 63958 the detector still missed the zebra. A synthetic checkerboard also failed to match the learned shapes despite strong periodicity.

## How the experiment works

* Use the existing [COCO split](../vocab_evidence/PROTOCOL.md) with 1,624 discovery photos and 358 held out. Exclude the separate 18-photo audit. The data are previously used development images. Only numeric split membership enters the search. No filenames, captions, target categories, ground truth geometry or masks select the shapes. An exploratory pass grouped residual scenes with a frozen vision encoder after color grouping failed. Neither those groups nor its embeddings entered the final search, weights or evaluation.
* Screen full frames with the structural geometry detector. For each shortlisted image, run the full base encoder and reject any region intersecting a recorded measurement. The inexpensive screen may miss candidates. Check both orientations for runs of four square cells at pitches from 5 to 29 pixels. Search separately for three-by-three square lattices at pitches from 4 to 21. The [score](mining.py) compares variation shared across cells with unexplained variation, enforcing contrast along the repeat direction or both axes. The search thresholds are 0.56 and 0.32 respectively. The search family assumes periodic structure. It cannot discover arbitrary subjects.
* Pool the cells within each proposal. Center and normalize grayscale samples for registration on a 16-square grid. Match across photos over cyclic phase and, for rows, reflection. Select the best supported neighborhood at cosine similarity 0.68, allowing one vote per photo. Align the observations, average, shift the seam and trace the negative side as up to three polygons with at most ten vertices each. Require five contributing photographs and post-simplification matches on at least five distinct photos. Remove the explained proposals and repeat. Overlapping support across families is possible. The [bank](../run/shared_vocab/motifs.json) stores integer vertices, support counts, contributor IDs and manually assigned names. Training arrays are discarded. Only the vertices, layout flag and names ship in the compiled dictionary.
* In the row test, commit to four cells ending at fixed cuts every four pixels. Predict the next, unseen cell. In the grid test, mask one in seven 5 by 5 blocks on a staggered lattice before scoring any candidate. The visible samples alone determine period, location, normalization and profile choice for this test. The original source map is frozen in both tests. It was obtained from the full image. These are conditional tests of local prediction given the map. They do not establish end-to-end blind completion.
* Use Pearson correlation of the predicted contrast with actual hidden luminance, zero for constant fields. Average over probes within each photo and then over photos. Compare against fitting the first shared shape with the same phase search and against averaging corresponding visible pixels from the same photo. The local average is a diagnostic with no structural storage limit. It never enters the decoder.

| Test | Eligible regions | Scored regions | Scored photos | Bank | First shape | Local average |
|---|---:|---:|---:|---:|---:|---:|
| Continue a run | 85 | 71 | 20 | 0.008 | −0.010 | 0.004 |
| Fill masked blocks | 94 | 84 | 84 | 0.201 | 0.188 | 0.216 |

The grid matcher used the same dotted shape in 81 of 84 scored photographs. It often confuses unrelated structures. The small gain over a single shape and weaker result than the local average give insufficient evidence to enable these additions by default. Future object candidates should predict withheld relations or parts beyond this baseline.

### Reproduction

Run `python3 -B -m shared_vocab.residual_study cache/motif-search cache/motif-results --workers 3` with the original local photo cache. Use `OPENBLAS_NUM_THREADS=1`. The optional `--reuse` flag is only for a matching cached search and base catalog. The [result record](../run/shared_vocab/residual_study.json) includes per-probe outcomes and all 312 training runs from 167 photos and 162 grid regions from 162 photos. Each run records score, transposition indicator, x, y and pitch in the oriented search grid. Repeating the cached fit reproduced the bank and results byte for byte. This used CPU and existing cached photos with no paid compute.

Run `python3 -B -m unittest shared_vocab.test_residual shared_vocab.test_motifs` for masking, phase recovery, duplicated-photo rejection, held-out pixel invariance, placement, text planning and local edits.
