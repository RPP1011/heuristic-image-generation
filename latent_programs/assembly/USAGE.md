# Where the 160 bits go

**All 1,024 learned options were used.** But 372 appeared on just one to five training rows each. Together these rare options accounted for 737 of 65,536 selections (1.12%). Eight of the 32 slots chose a single value on at least 80% of rows.

The [archive](../run/assembly.npz) contains 2,048 training programs per method. Each row stores 32 five-bit choices. Count a value separately in each slot. For PCA these values are quantization levels on global coefficients. For the two regional methods they select local density prototypes.

| Method | Never used | Used once | Used 1–5 times | Slots ≥80% one value | Sum of marginal entropies | Median effective choices per slot |
|---|---:|---:|---:|---:|---:|---:|
| Learned | 0 | 187 | 372 | 8 | 81.84 bits | 5.78 |
| Grid | 0 | 206 | 422 | 8 | 81.32 bits | 7.17 |
| PCA | 43 | 85 | 235 | 0 | 128.02 bits | 15.70 |

For each slot, compute H = −Σ p log₂ p from observed frequencies. Its effective number of choices is 2ᴴ. The sum ignores dependencies between slots. Every program still occupies 160 bits. There are 1,650 distinct learned codes among these 2,048 rows, versus 1,610 for grid and 2,046 for PCA.

## A concrete weight

Use zero-based indices. Slot 23 is the most concentrated learned slot. In 1,984 rows it selects option 0. The 1,024 bytes in `learned_bank[23, 0]` contain one nonzero byte. Offset 71 holds 1 at grid cell (20, 24, 7), giving a field value of 1/255. Option 1 occurs only on row 1,874. Its 255 nonzero bytes peak at 189 at offset 68, grid cell (20, 24, 4). The [decoder](program.py) maps offsets to the sorted flat cell indices assigned to slot 23. It raises field values to the fourth power before normalizing sampling probabilities.

## Spatial concentration

Average the normalized probabilities over training rows. The eight heaviest learned slots receive 73.55% of sampling mass and the eight lightest just 0.79%, although each slot owns the same number of cells. Grid gives 72.51% and 0.84%. Four learned regions split into disconnected pieces under face adjacency. Slots 0 and 4 each split 960/64 cells, slot 3 splits 896/64/64 and slot 26 splits 512/512. All grid regions are connected. These are properties of the partition itself.

Nonzero cells average 32.42% of each decoded learned field, 30.56% for grid and 43.72% for PCA. Ranking individual cells by mean sampling probability, the top quarter captures 94.54%, 94.50% and 97.05% respectively. PCA has no spatial slots. Concentrated spatial mass can coexist with varied code values.

**Interpretation.** Equal regional budgets allocate the same five bits to mostly empty regions as to frequently occupied ones. The counts suggest testing a variable budget at fixed total length. They cannot establish why a reconstruction failed or whether redistributing bits would improve it. These are training assignments, with no information about new inputs or semantic labels.

Run `OPENBLAS_NUM_THREADS=1 python -m assembly.weight_use` from `latent_programs`. [Audit script](weight_use.py) · [Counts, locations and example codes](../run/assembly_weight_use.json)
