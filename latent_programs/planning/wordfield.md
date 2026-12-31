# Can frozen word weights steer the image?

The planner drew more consistent colors and coarse spatial patterns for a given noun. **None of the four guided giraffes was recognizable.** Even agreement between the word weights and the final image can measure a field or a sky rather than the requested animal.

## Changing the program

[Generator](wordfield.py) · [Comparison](wordfield_compare.py) · [Tests](test_wordfield.py)

The original planner draws one of 512 layouts. This experiment computes a new 8 × 8 field from their weights. Every choice uses the existing vocabulary, count tables and split dictionaries. There are no reference images, extra training, example layers or object-specific drawing rules.

1. Start with the planner's prompt distribution over layouts. Multiply by each layout's prompt-to-marginal probability ratio clipped to [0.1, 8], then by its count divided by count plus 60. Normalize. This favors distinctive layouts with repeated support.
2. Compute the expected RGB difference from the unconditional mean. Separate each row's mean color from its horizontal variations. To a six-draw average of layouts, add 1.65 times the row-mean difference and 2.8 times the remaining difference, with a 20% horizontal reflection of that remaining term. Clip and round to RGB bytes. This allows up to 192 bytes of explicit root values for replay, compared with a 9-bit layout index. The root can also be regenerated from the prompt, seed and shared weights.
3. For each split, compare its learned four child offsets to the offsets implied by bicubic interpolation of the field. Add 2.2 times the planner's word vote and subtract 0.62 times log(1 + mean squared offset error) from its existing log probability. Resample with the original random draw. Texture sampling and decoding stay fixed. The constants are heuristic.

## What improved?

Use the same ten singular nouns with seeds 0 through 3. The scorer asks which of the ten **plural** words has the closest activation profile. Plurals only enter the scorer. Center generated vectors across the 40 draws, center plural prototypes across the ten candidates and compare by cosine. This is an internal consistency check with overlapping training data and shared weights. It cannot measure independent recognition.

| Correct plural out of 40 | Original | New root only | New root and split guidance |
|---|---:|---:|---:|
| Mean RGB | 8 | 16 | 16 |
| 8 × 8 RGB means from final pixels | 4 | 27 | 27 |
| 8 × 8 after subtracting each row's mean | 10 | 24 | 25 |
| 320 split choices | 14 | 18 | 31 |

Pixel comparisons use the expected layout under each plural. The split comparison uses the 320 one-hot decisions against the plural's log-ratio votes over the same choices. The four guided giraffe images matched “giraffes” on all four split and row-centered comparisons but only two full-layout comparisons. **Variation across seeds fell** from 34.9 to 12.0 RGB levels, measured by the average per-cell, per-channel standard deviation across the four seeds for each noun.

## Reproduce

Run from `latent_programs` with the existing planner weights and DejaVu Sans installed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m planning.wordfield "a giraffe" --seed 0
python -m planning.wordfield_compare
python -m unittest planning.test_wordfield
```

The first command writes `cache/planning/wordfield/generated.png` and `program.json` including the six sampled layout IDs and leading weights. The second writes all 40 paired results in `sheet.png` and individual predictions in `stats.json`. Columns pair the original and guided planner for each seed.
