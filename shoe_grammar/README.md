# Can a geometric grammar discover shoe parts?

**The clearest recurring structure was a vertical stack that often covers a boot shaft.** Two independent fits found the same four-disk rule. The rule appeared on 36 test products, including 34 knee-high boots. That covers 34 of 116 knee-high boots, so it misses most boots. The human interpretation comes after training.

Download [shoe_atlas.html](shoe_atlas.html) and open it locally. It starts at rule 51. Try **Remove**, then compare rules 31, 51 and 160 on the same boot. All 248 rules have examples in the atlas. Categories were hidden during rule induction and generation.

![Repeated vertical stacks and two other geometric patterns](families.png)

These are five exploratory selections after viewing test results. The 3-, 4- and 5-disk rules are nested. The counts overlap. Rule 102 often covers the back of a high-heeled shoe, but the narrow heel itself can disappear. Rule 35 can pick up part of a strap and also matches unrelated thin regions.

## What was supplied and what was learned

This is a non-neural, two-dimensional test of the grammar idea. We supplied the image scale and mask extraction, a disk primitive with integer radius 1–16 pixels, translation, union, quantization and a greedy search. A disk has signed distance equal to distance from its center minus its radius. Taking the minimum of these fields gives the same inside/outside test as the Boolean unions used here. We do not reconstruct hidden surfaces, fit a 3D model or infer materials.

1. [Prepare](data.py) a random colorway for each product ID in six catalog categories. Resize to fit inside 60 × 60 on a 64 × 64 canvas and close a thresholded foreground mask. One tiny mask was excluded. The product hash split leaves 13,846 training, 1,742 validation and 1,759 test products.
2. [Fit disks](encode.cpp) using the distance to the background. Select the disk covering the most new foreground pixels, penalizing each new background pixel twice. Stop below six points of gain or at 64 disks. The median program has 12 disks. This approximation loses some fine structure.
3. [Learn rules](grammar.py) by pairing nearby instructions across training programs. Each rule joins two existing symbols, possibly other rules. Each child starts at a pixel anchor. The second anchor has a learned coarse offset relative to the first. Individual shoes retain exact radii and offsets. A rule can occur at any position. We capped the vocabulary at 248 rules to fit 8-bit IDs alongside eight primitive types.
4. Rank pairs by the number of distinct training products containing them times estimated bits saved per merge. Choose the best pair, charge 24 bits for the definition, merge nonoverlapping instances and repeat. This is a heuristic approximation to minimum description length. Ranking omits some header costs and can miss better global combinations.
5. [Decode](codec.py) each test program and check equality of every disk with the original list, ignoring order. Replacing groups with calls preserves the disk reconstruction exactly. We report overlap with the source mask separately.

The test figures below come from this run on [UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) by Aron Yu and Kristen Grauman, for academic, non-commercial research. The repository contains no source photos or corpus of training masks. The gallery uses masks and generated geometric reconstructions. The previous experiments used the same product hash split.

## Does the grammar earn its cost?

| Test encoding | Mean bits per product before dictionary | Total reduction including dictionary |
|---|---:|---:|
| List of disks | 204.19 | — |
| Rules trained after shuffling radii within each product | 184.10 | 8.18% |
| Learned rules | 176.71 | 11.80% |

The full 5,960-bit dictionary is charged to the test set in each grammar run. Each image carries a flat fallback flag. The control preserves the distribution of centers and sizes within a shoe but breaks their correspondence during training. Both dictionaries parse the original test disks. The learned grammar saves 7.40 bits per test product over the control, with a paired product-bootstrap 95% interval of 6.91–7.85 bits. This interval conditions on these fitted dictionaries.

Mean intersection over union with the input mask was 0.946. A flat list truncated in original gain order to fit the learned program's per-image budget scored 0.928. This comparison omits shared dictionary cost and uses a simple truncation baseline. See [measurements](results_9.json).

### Are these useful features?

In [replication](replicated.json), 185 of 248 full-data trees appeared identically in **both** disjoint halves of training, including 31, 51, 102 and 35. The five-disk rule 160 reappeared in one half. Matching requires the same ordered expansion, primitive types and coarse displacements even if the numerical identifiers change.

A separate supervised logistic regression [probe](probe.json) used only counts and had no influence on the grammar. Mean recall across six classes was 53.5% using disk radii, 65.3% using rule counts, and 66.5% using counts from the shuffled dictionary. A generic vocabulary of spatial tests already carries considerable category information. This run shows no classification advantage for our compression objective over that control.

For each category below, we used validation data to select the largest excess occurrence rate over other categories. Rates and first matching examples come from test products. These high-frequency selections often look much less specific than the exploratory stack above. Each [audit](audit.json) counts a rule once per product, including nested uses, before applying the codec's flat fallback.

![Rules chosen by validation prevalence and evaluated on held-out products](discoveries.png)

## Can it generate?

[The sampler](generate.py) clusters coarse training silhouettes into 80 groups without labels. It chooses a group proportional to its size, averages three masks from that group and builds a program from scratch. It draws candidate roots from up to 24 other products in the same group. At each step it randomly chooses a candidate within 74%–100% of the best reduction in expected pixel error, using at most one call per source. The prototype and candidates come from stored examples. This tests recombination with a strong shape prior.

![First 32 generated programs in seed order](samples.png)

All 512 [draws](generation.json) gave different masks, none exactly matched a training disk reconstruction, and 98.2% formed one connected region with diagonal adjacency. Random choices from the same donor pool with the same number of calls yielded 62.9% connected masks. Exact uniqueness does not rule out near copies.

A more demanding [paired comparison](comparison.json) held all 128 targets and donor pools fixed and used the same greedy strategy in every condition.

| Vocabulary | Mean root calls | Mean target IoU | Mean encoded bits, excluding shared dictionary |
|---|---:|---:|---:|
| Individual disks | 9.20 | 0.9033 | 154.1 |
| Shuffled dictionary | 6.48 | 0.9032 | 195.9 |
| Learned grammar | 5.57 | 0.9028 | 197.0 |

The learned calls reduce the number of assembly decisions by about 39%. The sampled programs use more bits because each composite call can add several disks that must still encode their own corrections. The earlier compression test holds the disk list fixed. Here the methods can choose different disks for the same target. The objective measures agreement with a training-derived prototype, so this is a test of shape assembly, with no independent evidence of improved visual quality.

## Reproduce

From this directory, use Python 3.12, a C++17 compiler, Bash and DejaVu Sans. The complete run downloads the original dataset if needed, writes masks locally and regenerates the measurements. No GPU is required.

```sh
python -m pip install numpy scipy pillow scikit-learn
bash run.sh
```

The stored fits and [first 32 generated programs](programs.json) use zero-based pixel coordinates. Each call is a list of symbol, x, y and arguments. In [grammar.json](grammar.json) row zero defines symbol 8. Rows store left child, right child, horizontal and vertical offset bins, and training occurrence count. Primitive symbols 0–7 represent pairs of consecutive radii. Each terminal argument supplies the remaining radius bit. A composite argument carries two displacement corrections and the two child arguments. The decoder in [grammar.py](grammar.py) expands either kind.

For quick checks without the dataset, run `python test_codec.py` and `node check.cjs`. The second test exercises the bundled atlas in a simulated DOM and canvas. It checks every rule, placement and category shortcut. It does not verify browser layout.
