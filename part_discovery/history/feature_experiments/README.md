# Learning spatial relationships for wheel localization

**Keep the directional representation as an experimental feature.** The model found relationships that predict other features and help locate car wheels with a trained readout. The evidence for a transferable wheel concept is weak. All images in these comparisons are uncropped. There are no neural networks.

Open **wheel_relations.html** locally. Pick a set, readout and scale rule. Select gains or losses against pooling to compare paired full-frame predictions. With Linear, Four views and Directed selected, toggle Neighbor votes. Each line links the winning site to one of the contributing sites. The score breakdown lists its L0 patch word, L1 composition ID and signed contribution. The viewer shows all 743 evaluation examples as 168 px edge maps with mask previews. The original pixel masks determine the scores. The drawing may miss thin structures.

## What changed

The same ImageNet patch vocabulary and first composition layer feed two tables of spatial relationships. A word at a particular offset votes for the appearance expected at the candidate. The model learns from 320 separate full photos with no mask or category input. This sample deliberately excludes frames with annotated car wheels. Images can still contain unlabeled or other kinds of wheels. Training did not assume a circle, spokes, an axle or the location of a vehicle.

1. Resize the complete image to a 192 px square, as in the earlier experiment. Use 60, 84, 120 and 168 px views, with 3 px between neighboring lattice centers. Align each L1 ID with the L0 word at its center. The 13, 21, 33 and 49 sites per side give 4,100 candidates across scales.
2. At each layer, subtract the training mean from the embedding of each ID. At each displacement, count co-occurrences of a central ID and a neighbor. The prediction for a given neighbor is the sum of observed center embeddings divided by the number of occurrences plus 32. This shrinks sparse estimates toward zero. Offsets cover eight directions at lattice steps 2, 4 and 8. The diagonal displacements are longer than axial ones. A pooled control shares its table across all eight offsets within a ring and uses 256 pseudocounts.
3. For each ring, average the votes from existing neighbors only. Each resulting vector has 24 L0 coordinates and 32 L1 coordinates. Append these three vectors to the 56 local coordinates. The pooled and directed readouts both have 224 inputs. The baseline uses the local 56. View scales share weights. Edges affect the number of available votes but neither image position nor a vehicle box enters the readout.
4. The single-pattern test learns 512 spherical k-means prototypes per arm on 40,960 sampled sites. The same 58 validation car masks select one ID per arm by pointing accuracy. The linear test uses those 58 masks for a denser readout with least-squares ridge regression. The regularizer is 0.25 times the mean diagonal of the centered Gram matrix. The small readout sees 237,800 sites, many of which overlap. The independent sample size is still 58 images. A separate supervised Hough-style control uses 900 annotated car images. It learns offset-conditioned log enrichment of mask pixels given a word, then averages over levels, available directions and rings. Positive rates shrink to the training prior with pseudocounts of 256 per offset.
5. Pick the single highest response over all sites and views. Test whether its source pixel lies inside an annotated wheel mask. There are no negative frames and no abstention. This is pointing accuracy. It cannot establish detector precision or false-positive rates.

## Results

The table reports **hits**, one per photograph at most. The two original test groups target the same vehicle as before. The separate 300-frame check accepts any annotated car wheel in each photo. Compare methods within a column. The 58 calibration frames are excluded.

| Readout | Test cars / 186 | Fresh cars / 300 | Bicycles / 257 |
|---|---:|---:|---:|
| Fixed position | 5 | 0 | 22 |
| Earlier L1 feature 1593 | 3 | 7 | 17 |
| Single prototype, center | 5 | 4 | 13 |
| Single prototype, pooled | 6 | 5 | 21 |
| Single prototype, directed | 2 | 5 | 12 |
| Linear, center | 7 | 5 | 8 |
| Linear, pooled | 3 | 6 | 12 |
| Linear, directed | 10 | 13 | 15 |
| Supervised votes, center | 10 | 12 | 16 |
| Supervised votes, pooled | 18 | 17 | 25 |
| Supervised votes, directed | 22 | 22 | 16 |

**Direction versus distance.** The directional linear model gained 7 car cases and lost none relative to pooling on the original benchmark. It gained 8 and lost 1 on the additional car set. The exact paired two-sided p-values are 0.0156 and 0.0391. Against center alone they are 0.508 and 0.0768. On bicycles it gained 9 and lost 6 versus pooling. Its 5.84% hit rate was below the 6.14% expected from reassigning its peaks among bicycle images. The earlier L2 feature 42 hit 7 car and 20 bicycle masks on those original frames. A single anonymous parent did poorly. Useful evidence therefore depends on how the cues are combined.

**The 900-mask results use substantially more supervision.** Preserving direction helped numerically on both car groups compared with pooling. Neither comparison on its own was decisive. The supervised model also struggled with bicycle transfer. No result demonstrates an automatically named, category-independent wheel.

**Can context predict a missing feature?** On 80 disjoint images the center embedding prediction error dropped from 1.450 to 1.059, 1.762 to 1.537 and 1.914 to 1.869 for the three successively larger rings when direction was preserved. The short-range result is partly explained by overlapping receptive fields. The eight-step ring has disjoint nominal L1 footprints and a much smaller benefit. See missing.json for image-level intervals.

**Scale and coverage.** The original grid had no site on the mask for 25 test cars, 57 fresh car frames and 4 bicycles. In the 300 new frames, the directional linear model hit 2 of 227 masks covering under 0.5% of the frame and 11 of 73 larger masks. The threshold was chosen during diagnosis. The extra full-frame 288 px view with frozen weights reduced unreachable counts to 8, 23 and 0. This adds 7,921 sites. It also changes the resampling path because it uses the source image directly. It was added after seeing the initial scores.

| Five-view hits | Test cars | Fresh cars | Bicycles |
|---|---:|---:|---:|
| Linear, center | 8 | 3 | 12 |
| Linear, pooled | 11 | 10 | 10 |
| Linear, directed | 16 | 18 | 12 |
| Supervised votes, center | 12 | 14 | 11 |
| Supervised votes, pooled | 18 | 25 | 24 |
| Supervised votes, directed | 28 | 31 | 21 |

Giving every scale an equal vote after standardizing and aligning the original four maps yielded 5, 6 and 22 hits for the directional linear model. The full spatial comparisons are in metrics.json, fine_results.json and the viewer. The aligned average uses zero contribution outside a view's valid support. The auxiliary reversal test in reversed.json sends every offset vote to the opposite side without retraining. The linear model went from 10 to 6 hits on test cars and 13 to 7 on fresh cars. Supervised votes went from 22 to 5 and 22 to 9 respectively. On bicycles the supervised method improved from 16 to 19 on reversal. Reversal tests orientation sensitivity and does not establish that any feature represents a whole wheel.

All comparisons are exploratory. The original test groups have been used previously, multiple comparisons are unadjusted and the additional scenes come from the same data source. Intervals are paired normal approximations across images, conditional on the fitted model. An exact paired test on discordant images is preferable for very small counts. See PLAN.md for what was fixed before scoring.

## Reproduction and extension

The run used local CPU only. The portable NumPy implementation works without a compiler. The optional C++ accelerator was checked against it. The CPU port uses the saved PCA and Gaussian arrays, approximate half-precision rounding and float32 products. It reproduced all 501 archived L1 peak coordinates, including the calibration examples. Intermediate activations can still differ numerically.

From the extracted directory, install the packages for Python 3.12. Inspect any new photograph with the commands below. The output contains normalized x and y, view width, raw score and an exact attribution for the directed linear peak. The scores are uncalibrated. The CLI uses the original four views. The optional fifth view is evaluated in fine.py.

```bash
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
python test.py
python locate.py example.jpg
```

For a full rerun use a fresh copy. The archive excludes raw photos, bulk image caches and original segmentation files. The scripts use [PACO-LVIS v1](https://github.com/facebookresearch/paco) and its COCO images. The annotation archive checksum is verified. All 2,101 image IDs and JPEG SHA-256 digests were distinct in this run. Visual near-duplicates across datasets are possible. The names and codebook IDs follow the previous part_discovery experiment.

```bash
set -e
curl -fL https://dl.fbaipublicfiles.com/paco/annotations/paco_lvis_v1.zip -o paco.zip
python split.py paco.zip
python dataset.py paco.zip
python sources.py boxes.json
python sources.py train.json
python sources.py other.json
python verify_images.py
g++ -O3 -march=native -shared -fPIC -fopenmp fast.cpp -o votes_native.so
python encode_cpu.py
python relations.py
python fast.py
python model.py
python hough.py
python consensus.py
python evaluate.py
python audit_peaks.py
python reverse.py
python fine.py
python sketch.py
python build.py
python test.py 1532
```

Omit compilation to use NumPy. The C++ implementation is intended for Linux. The optional fine.py batch uses Linux fork workers. Run from a directory with space for roughly 1 GB and several GB of RAM. There is no need to refit the vocabulary. Floating-point differences or ties can affect a refit. The source image array, grid and label conventions are in encode_cpu.py, relations.py and dataset.py. The readable NumPy reference is in blocks(). Update the native loop and the test if changing ring sizes. Annotated evaluation frames are never cropped or passed through a vehicle detector.
