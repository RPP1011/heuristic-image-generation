# Can a local contact rule keep generated parts together?

[Sampler](part_generate.py) · [Matched draws and probabilities](../run/assembly_part_generate.json) · [Synthetic checks](test_part_generate.py)

Generate 128 pairs without an input image or shape target using only the previously fitted local vocabulary and its index of 2,048 training programs. This is unconditional recombination of stored words. It preserves some of each training layout. It does not invent new local density prototypes.

## Sampling

- Visit distinct training programs in random order with seed 58742. Keep one highest-mass word, breaking ties randomly, and one random other word. Replace the other three in descending mass order.
- For each replacement, find words of the same mass level from other training programs. Measure displacement in six coordinates, the box center and half-extents. Require distance at least 0.10. Choose a distance at a random zero-based rank from 16 through 159 among eligible candidates, or through the last candidate if fewer exist. Take up to 24 donor words within 10% of that distance. Use at most one word per donor row and exclude the entire selected donor pool from later steps. Discard an attempt if fewer than 32 candidates or eight eligible donors are available.
- Give both policies the same randomly ordered candidate pool. **Uniform** takes its first word. **Conditional** samples in proportion to exp(−E). E is the distance to the nearest existing box divided by 0.045 plus an intrusion penalty. Each existing box contributes five times the positive excess over 0.20 of the intersection volume divided by the smaller volume. Only retained and already sampled boxes enter this calculation. No image or fragmentation scores enter sampling.
- Discard both programs if either repeats a word or shares any three complete 32-bit words with any training program, regardless of order. Both have exactly two words in common with the anchor and preserve its five mass levels. The trace stores zero-based donor indices (five times the training row plus slot), choices and conditional probabilities. Equal choices between policies are allowed.

## Evaluation

Decode the resulting 20 bytes per object into 2,048 points with power 4. Evaluate [fragmentation](coherence.py) in 3D and in three [rendered views](render.py). The 3D measure is the fraction of points outside the largest component at connection radius 0.12. The image measure is the fraction of foreground pixels outside the largest eight-connected component. Report area as the fraction of foreground pixels. Average views first. Record mean distance from the anchor over five corresponding boxes and distance from the closest stored arrangement by symmetric mean nearest-box distance. These diagnostics measure box geometry without prototype ID. Compute paired 95% percentile intervals for conditional minus uniform over 10,000 resamples of the 128 pairs with seed 1188.

From `latent_programs` run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m assembly.part_generate
python -m unittest assembly.test_part_generate
```

The gallery at `cache/assembly/part_generate.png` shows the first seven accepted draws in order, each from the same three angles and at the same scale. The weights and seed suffice to regenerate it locally.

## Results

The sampler accepted 128 of 129 attempts. Each policy produced 128 distinct programs. All matched pairs differed. The intervals below are descriptive and refer to the difference between the policies, using percentage points for the first three rows.

| Metric | Uniform | Conditional | Difference interval |
|---|---:|---:|---:|
| Loose 3D points | 14.87% | 9.23% | −8.29 to −3.05 |
| Loose foreground pixels | 5.87% | 3.27% | −4.11 to −1.18 |
| Foreground area | 6.89% | 6.87% | −0.17 to +0.13 |
| Mean box distance to anchor | 0.2090 | 0.2092 | −0.0014 to +0.0019 |
| Nearest training arrangement distance | 0.1906 | 0.1919 | −0.0028 to +0.0054 |

Neighbor conditioning lowered 3D fragmentation in 67 pairs and image fragmentation in 74. In draw 04 the table-like structure has fewer detached supports. Draw 01 goes the other way, with 53.9% loose points after conditioning. In draw 03 the pieces connect more closely but the chair-like silhouette loses definition. Coarse box contact does not guarantee that the occupied surfaces touch. Low fragmentation can also reward merging distinct parts into a blob. The experiment measures physical proximity of recombined words, leaving semantic novelty, recognizability and function open.

![First seven matched draws](part_generate.png)
