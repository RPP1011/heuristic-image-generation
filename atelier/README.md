# A wardrobe from noise

This small experiment generates grayscale 28 × 28 garments given a category and a random seed. It uses k-means, Gaussian sampling in PCA coordinates and a ridge regression decoder. A separate selection loop tries candidate models and keeps improvements independently for each class. There is no language model, neural network or gradient descent in fitting or sampling.

## Run the trained model

From the extracted atelier directory with Python 3.12, run the following.

```sh
python -m pip install numpy pillow
python generate.py --seed 123 --out samples.png
python generate.py --label 9 --count 8 --temperature 0.85 --seed 24 --out boots.png
python viewer.py .
```

Open fashion_lab.html locally in a browser for the interactive version. It embeds the baseline and selected weights, with no network requests. The browser uses a different random generator from Python. The preview accompanying the experiment uses seed 123 and 3× nearest-neighbor display scaling. The command line defaults to 4×.

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Class | T-shirt | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Ankle boot |

## The sampler

1. Separate each source image into signed distance to the foreground boundary and an intensity field. Extend the foreground brightness to nearby background pixels so an edge can move without dragging a dark halo with it.
2. Within a category, cluster thumbnails to find common styles. Small groups with fewer than max(10, rank+2) observations are dropped and probabilities renormalized. Fit a mean and principal axes for the joint fields in each retained style.
3. Sample a style in proportion to its group size. Draw independent standard normal coordinates and add a linear combination of the axes to its mean. Axis lengths are scaled by empirical standard deviations. Temperature scales the sampled offset, leaving the style distribution unchanged.
4. The pixel decoder uses local distance, slope, bend, brightness and interactions. Its 30 coefficients per class come from a direct ridge solve. The output is clipped to the display range. No training image is looked up during generation.

Start with draw() in generate.py, then separate(), fit_decoder(), fit() and consider() in train.py. For a new model family, keep the interface that returns samples shaped (n,28,28) in [0,1]. Update both the sampler and the viewer if the checkpoint schema changes.

## Training and continuing the search

Install the additional fitting dependencies with `python -m pip install -r requirements.txt`. Training automatically fetches the two small t10k gzip files if absent. To run without network access, place t10k-images-idx3-ubyte.gz and t10k-labels-idx1-ubyte.gz in data/ first.

To recreate the run, choose a fresh output directory.

```sh
python train.py --out run --rounds 12
python evaluate.py --out run
python viewer.py run
```

To continue from the supplied weights in a separate directory, run the following.

```sh
mkdir more
cp fashion.npz round_000.npz more/
python train.py --out more --rounds 5
python generate.py --model more/fashion.npz --out more.png
```

Each invocation adds rounds. The first 12 try fixed pairs of style count and rank. Later rounds draw new pairs and clustering seeds deterministically. Each trial refits a candidate using the original fit partition. This is model search, not updating weights on a stream of new data. Keep the dataset, splitting, features and scoring code fixed for resumed comparisons. Use a fresh run for changes to the metric. Only run one trainer per directory.

Each class must beat its incumbent on the same validation data and random seed. Nonfinite parameters are rejected. The trainer saves successful rounds as separate archives and replaces the active checkpoint atomically after a full write. A rejected round updates the search history only. Copy an earlier round file to fashion.npz in a new directory to roll back. The archive includes the baseline and the selected round. Intermediate archives are created by training locally.

## Evaluation

[Zalando Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion) by Han Xiao, Kashif Rasul and Roland Vollgraf supplied the images. This experiment repartitions the 10,000 images in the official t10k archive with seed 314159. Per class, 750 go to fitting, 125 to validation, and 125 to final evaluation. These are custom splits. Do not use this model to claim a standard benchmark result. No source images are bundled.

For each class, compare 500 generated images to 125 real ones. The score averages empirical 1-D Wasserstein distances across 157 pixel locations, 128 fixed Gaussian projections of intensities, and 128 fixed Gaussian projections of first differences weighted by two. It then averages across classes. Lower is better. This custom distance captures some aspects of appearance and variation. It can miss artifacts and is sensitive to the chosen features. Held-out evaluation uses fresh sample seeds. The auxiliary classifier is a five-nearest-neighbor vote on raw pixels fitted on the 7,500 fit images.

| Measurement | Pixel baseline | Selected | Real holdout |
|---|---:|---:|---:|
| Distance to held-out data | 0.07951 | 0.05369 | — |
| Nearest-neighbor label agreement | 78.94% | 86.14% | 82.00% |
| Within-class pixel spread | 0.1701 | 0.2031 | 0.2253 |
| Median RMSE to nearest fitting image | 0.1334 | 0.1221 | 0.1415 |
| Exact 8-bit matches to the fit set | 0/5000 | 0/5000 | 0/1250 |

The baseline is a single rank-12 Gaussian on raw pixels in each class. The selected model is much larger, so this comparison changes both capacity and representation. Label agreement measures whether typical class cues survive. A generator can score well by producing only obvious examples. The selected samples have less variation and closer neighbors than real holdout examples. Absence of exact duplicates does not rule out memorization. Sandals, thin straps and fine textures are common failure cases.

See history.json for each candidate and metrics.json for the final measurements. The search accepted 68 of 120 category proposals. Rounds 5 and 8 changed no categories. evaluate.py also presents a blank generator and a nonfinite candidate to each gate. It asserts the same object is kept and checks 64 seeded images per category for exact equality after blank proposals. This verifies the gate on obvious failures. Selection can overfit if repeated indefinitely. Preserve a fresh holdout for future experiments and do not use these results to tune another trial on the same final partition.
