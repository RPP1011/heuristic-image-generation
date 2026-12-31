# Can an independent sketch reader name the render?

This protocol is fixed before examining the drawings or scores. The primary outcome is **64-way top-1 accuracy over the 52 fresh nouns**. Top-5 is secondary. Report the first 12 development nouns separately and keep the same 64 candidate labels for every query. Each noun gets one vote. There is no selection of the best rendering per noun.

## Reader

Each method supplies one 128 × 128 grayscale drawing per noun. Zero means black ink and 255 means bare paper. Read every method in the supplied archive. Use only the image for recognition. Neither filenames, part groups, stroke order, predicted geometry, method names nor the requested noun enter the feature calculation. A noun indexes its 48 **independent test** gallery drawings. These examples are withheld from the generators. Their labels are used for grouping the gallery, and the query's true label enters only after all 64 candidate scores have been computed.

1. Convert grayscale to ink in [0, 1] and smooth with a Gaussian of standard deviation 1.5 pixels. Keep the original coordinate frame. Do not align, flip or crop any query or gallery entry.
2. Average ink in each of 16 × 16 non-overlapping spatial bins. Separately compute Sobel gradients, pooling magnitude by unsigned angle into eight circular bins with linear angle interpolation in each of 8 × 8 spatial cells.
3. Take the square root of each component in both histograms and normalize each histogram to unit Euclidean length. Concatenate the two blocks with equal weight and normalize again. A zero block stays zero.
4. Score each candidate by the mean cosine similarity to its three closest gallery drawings. This allows more than one way to draw a subject. Sort by decreasing score and share credit uniformly across exact ties. A totally blank query receives chance credit.
5. Save the target's rank, its score and the five leading candidates for each render. When reporting tied candidates by name, order them by the original vocabulary index. Fractional accuracy is independent of that order.

## Controls and interpretation

- Uniform guessing yields 1/64 for top-1 and 5/64 for top-5.
- The first fit example of each noun is an unselected single-sketch retrieval control. The supplied average and medoid use the same fit pool as the other methods.
- Reverse the gallery and query roles for a calibration check. Read all independent test sketches against the 48 drawings per noun from the fit set. Average these queries within noun first. This measures how well the same reader handles real drawings. It is neither a human baseline nor an upper bound.
- Use 10,000 bootstrap resamples of nouns within each reported split, with replacement. Use identical sampled indices for all methods and controls. Report percentile 95% intervals on mean accuracy and on all pairwise differences. A difference of 0.1 means ten percentage points. Intervals describe variability across the sampled noun list, conditional on these drawings and reader. They do not address multiple comparisons, other candidate vocabularies, alternative render seeds or human judgements.

The reader rewards similarity to the geometry of Quick Draw sketches. A visually incoherent render can retrieve similar sketches and a recognizable but unusual view can fail. This experiment cannot establish human recognizability, correctness of individual parts or transfer beyond these classes.

## Reproduction

Use native coordinates for the human drawings. Draw unclosed 4-pixel black strokes, including single-point dots, on 256 × 256 white paper and average each 2 × 2 block into one pixel. Use OpenCV's line rasterizer for these independent drawings. Feed the archived synthetic renders to the reader unchanged. The bootstrap uses NumPy's default generator with seed 1729.

After the generator outputs are frozen, run from `latent_programs/` with NumPy and OpenCV installed.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m partfirst.score
```

The inputs are `cache/partfirst/{train.json,test.json,renders.npz}`. The result is [score.json](../run/partfirst/score.json). Each split includes a summary and paired differences. The per-word section retains individual candidate lists for compact render queries and within-word calibration accuracy for human sketches.
