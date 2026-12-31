# What does “a giraffe” activate?

The caption planner chooses a global layout, local contrast patterns and texture. It has no address for the animal, its neck, or the relationship between its legs. [Tracing the decisions](../run/plan_concepts.json) at pixel (64, 64) for seed 0 gives layout 313 and split 58. Replacing 58 with 3 changes 16 of 1,024 cells with other decisions fixed. Sampling downstream choices again changes 249. Neither operation edits a body part.

![Same prompt with six interventions and four seeds](giraffe.png)

The first three rows use the existing caption model. I could not identify a coherent giraffe in those outputs. The lower three use a larger 64 × 64 grid. Compare the last two against **Guidance off** to separate the effect of shape information from the grid change. Every row uses the same four seeds. No generation uses a reference image.

## What the interventions tell us

- [Stronger word votes](steer.py) change the learned split probabilities with a local divergence limit of 0.12 nats and a gain cap of six. On [16 paired trials](../run/plan_steer.json), a plural-word check rose from 11 to 16 correct. It still scored 16 when averaged over tile permutations. Removing this position-independent component improved the placement score from 9 to 16, but a separate scene check fell from 11 to 10. On [new pairs](../run/plan_steer_followup.json), the corresponding figures were 7 to 14 and 11 to 8. Both checks use overlapping training data.
- [Layout steering](wordfield.md) increased internal word agreement and reduced diversity. These [scores](../run/plan_wordfield.json) do not measure entity discovery. The [word weights](intent.py) vary contrast by position. Within a contrast band, the direct preference for one split over another is independent of position.
- [Supervised control](weight_control.py) uses shapes learned earlier from labeled outlines. It samples a shape family, then changes color and contrast before selecting splits on one shared grid. The last row chooses among 12 draws by smoothed contour length divided by the square root of area. This heuristic was chosen after seeing failures. Some samples suggest a long neck and body. Legs, spots and facial detail are unreliable. The supplied category and silhouette prior disqualify this as evidence of unsupervised discovery.

A separate [reconstruction diagnostic](giraffe_decode.py) used three COCO validation photos. With their 8 × 8 color guides and sampled finer details, mean absolute RGB error was 42.0 on the 0–255 scale. Supplying the first 64 observed splits reduced it to 34.9, another 256 to 26.8 and the actual texture codes to 14.3. Direct grid reconstruction reached 11.3. These numbers show what information the decoder can use when provided. Three selected examples cannot measure generalization.

## Reproduce

Run from `latent_programs/` using the frozen weights. The comparisons used CPU inference and no new Runpod spend.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m planning.giraffe
python -m planning.steer_run
python -m planning.steer_run --followup
python -m planning.wordfield_compare
python -m planning.giraffe_compare
python -m unittest planning.steer_test planning.test_weight_control planning.test_wordfield
```

The [comparison script](giraffe_compare.py) writes the sheet, hashes and control programs under `cache/planning/comparison/`. For the independent reconstruction diagnostic, place COCO 2017 annotations at `data/annotations_trainval2017.zip` and run `python -m planning.giraffe_decode`. It downloads three hash-checked photos and records their credits locally. The [representation audit](../SLOTS.md) covers the separate table and calibrated robot tests.
