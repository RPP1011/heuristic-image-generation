# Learning parameterized shape programs

Open [shape_programs.html](shape_programs.html) locally. The first example uses **operation 14**. Move **Steps** between 1, 2 and 3 to reproduce the structure of the former rules 31, 51 and 160. Try a fourth step, bend the stroke or attach a second operation. The two previews use a shared scale. The original disk layout stays on the left.

![Five programs built from one learned operation](steps.png)

## What was learned

This non-neural experiment starts with the [previous 248 rules](../shoe_grammar/README.md) learned from 13,846 training silhouettes. It factors them into **98 operators** and **237 operator and ending combinations**. Nine operators occur in repeated runs across ten combinations. The 248 original instruction choices are still available. Counting operators alone would overstate compression.

Each old rule joins two smaller shapes at a coarse relative displacement. Treat the right shape as a function argument. All joins that share the same left shape and displacement bin now implement the same operation. When the right argument begins with the same operation, [the compiler](ops.py) replaces the chain with a loop. This discovers which subtrees repeat. The repeat construct, union of disks and rotation and scaling mechanism are supplied by the interpreter. There are no shoe-specific predicates, CAD templates or category labels in the fit.

The learned mean displacement for operation 14 is (+0.045, −8.183) pixels per step. A step places a disk of radius 5 or 6 pixels and advances the local coordinate frame. The continuation can itself be a program. In the original shaft family it adds a two-disk ending. Thus three steps produce five disks. This is a recurring 2D shape. It does not identify a physical boot part in 3D.

### Two execution modes

- **Exact** — [ops.py](ops.py) retains integer displacements and radius bits. [stream.py](stream.py) stores repeated definitions once, keeps one instruction ID per observed choice, and uses learned frequency tables for displacement corrections where the estimated saving justifies them. The encoded table contains everything the lossless decoder requires.
- **Editable** — [program.py](program.py) uses the mean step and two covariance eigenvectors scaled by their standard deviations. Each stamp updates the position, then rotates and scales the frame for the next stamp and ending. Terminal disks use their radius-bin midpoint. [motion.py](motion.py) estimates average turning angles and geometric mean radius ratios from adjacent stamps. [inverse.py](inverse.py) fits controls to an individual example. Counts beyond the observed range and new endings can introduce gaps, overlaps or implausible shapes.

For example, this program passes the result of a second operation as the ending of the first. Coordinates are in pixels, with positive y downward. Output is a list of (x, y, radius) triples to union.

```python
from program import Pen

pen = Pen()
stroke = dict(op=14, count=3, axes=[0, 0], turn=6, taper=.97,
              tail=dict(op=1, count=2))
disks = list(pen.run(stroke, at=36+39j))
```

A program may also supply a custom `head` subprogram to repeat, or use a literal list of local disks for either child. To execute a JSON export from the editor, use the same model version.

```python
import json
from pathlib import Path
from program import Pen

scene = json.loads(Path('shape.json').read_text())
disks = scene['fixed'] + list(Pen().run(scene['program'], complex(*scene['anchor'])))
```

## Results

### Exact reconstruction

All 17,347 compiled programs expanded to the original disk lists. Both new bitstreams decoded exactly on the validation and test splits. The figures charge the full dictionary to 1,759 test products. They measure a batched codec for disk lists. The original photo masks already lost some detail during disk fitting.

| Representation | Dictionary bits | Total bits per shoe |
|---|---:|---:|
| Previous binary rules | 5,960 | 180.095 |
| Shared operators and loops | 4,308 | 179.156 |
| Shared operators and learned offset frequencies | 5,169 | 177.651 |

The final reduction is 1.36%. [The comparison](scores.json) uses the same choice of flat list or parsed program for every method. The dictionary cost for the exact codec excludes optional editor statistics. Bit counts include the initial entropy state and assume a known batch size, codec version and bit boundaries.

### Predicting a longer run

For each of ten operator and ending pairs, [transfer.py](transfer.py) excludes whole training products with the maximum observed count for that pair when estimating its mean step. It then predicts the position of the ending in the longest test runs, given the starting anchor and count.

| Placement strategy | Mean endpoint error across 150 calls |
|---|---:|
| Coarse displacement bin center | 5.14 px |
| Mean of all steps in that bin, excluding the same products | 3.67 px |
| Mean of the shorter runs for that operator and ending | 3.44 px |

The shaft family was an exception. Its 14 longest test calls averaged 3.02 px error using the fitted step and 2.97 px using the bin center. The dictionary structure had already been induced on the full training split, including longer runs. This [test](transfer.json) measures spacing transfer conditional on a known structure and length. It does not test discovering a longer rule from scratch.

### Fitting one shape at a time

[shapes.py](shapes.py) compares only the active repeated region against its original disk union. Surrounding disks are excluded. There were 172 repeated top-level calls on the test split. This includes shorter lengths too, unlike the transfer test.

| Controls | Mean intersection over union |
|---|---:|
| Learned step, no turn or taper | 0.702 |
| Learned step, mean turn and taper | 0.658 |
| Individually fitted step | 0.861 |
| Individually fitted step, turn and taper | 0.889 |

The last two rows optimize on the very region being reconstructed. The fits start with regularized least squares, then each gets 32 local raster proposals. The four-control version also gets a similarity-fit initialization. Matching centers alone gave 0.766 for the four controls. Optimizing overlap mattered because scaling also changes the ending. See [all scores](shapes.json). These are fitting results, with no claim of improved realism or automatic generalization to unseen shapes.

## Reproduce

Run commands from this directory. The interactive editor and its tests use the committed model and examples. The parity test compares the Python and JavaScript geometry for all 248 original instructions and four variations on each of 61 test examples. Node uses a simulated DOM. Browser layout is not covered.

```sh
python test.py
```

For a refit, generate the earlier `masks.npz` and `disks.npy` using [the preceding experiment](../shoe_grammar/README.md). Keep its matching `grammar.json`. Install NumPy, SciPy and Pillow. Use Node.js for the parity check and DejaVu Sans for the figure. Then run `bash run.sh`. No GPU is required. The editor shows six examples per operator and ending combination, plus a selected boot with room for extension.

The experiments use [UT Zappos50K](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) by Aron Yu and Kristen Grauman for academic, non-commercial research. Only geometric reconstructions are shown.
