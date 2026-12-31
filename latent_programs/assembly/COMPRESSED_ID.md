# How much identity survives the 20-byte code?

This diagnostic repeats [the rotation study](ROTATION_PROTOCOL.md) on the same 128 test identities. Only the gallery representation changes. Each query remains the independently sampled, rotated depth shell. No classifier, category information, correct rotation or paired index enters matching.

[Experiment script](compressed_id.py) · [Per-object ranks and codes](../run/assembly_compressed_id.json) · [Raw baseline](../run/assembly_identity.json)

## Comparisons

1. **Raw** reuses the original [identity test](reidentify.py) with its 128 raw source shells. Check that row IDs and shuffled gallery order match the new runs.
2. **Field** builds a smoothed 32³ density from each source shell with [fields](observe.py). [The decoder sampler](program.py) raises the nonnegative values to the fourth power, draws 2,048 stratified samples and adds within-cell jitter. This isolates the combined effect of the field construction and sampler before compression.
3. **Learned**, **grid** and **linear** each use the same smoothed source field. Apply the existing [projection rule](capacity.py), pack and unpack 32 five-bit choices, decode from the frozen weights and draw the same number of points. The first two assign a prototype to each of 32 learned or fixed spatial regions. The linear model quantizes 32 coefficients. The 20 bytes are the per-object payload. Each codec also requires shared decoder parameters.
4. For each field-based condition, run a sample-count check using every fourth decoded point in the deterministic sequence. The resulting 512 points are near the raw source median of 438.5, though raw counts vary from 104 to 607. Queries have 84–608 points with median 430. This controls count approximately. Individual objects still differ in sample count.

The [rotation-invariant geometry matcher](RECOGNIZE.md) ranks all sources for each query. For the full learned and linear conditions, independently [register](register.py) the five highest-ranked candidates and sort them by refined symmetric distance, retaining all lower ranks. Reranking uses the same procedure as the raw baseline. A correct identity outside the first five cannot be recovered. The raw baseline includes reranking too.

This is a follow-up on previously scored shapes. Report paired top-1 differences in the order shown, with descriptive 95% percentile intervals from 10,000 paired identity resamples using seed 991. No changes to the matcher or weights were selected on these results.

Run from `latent_programs` with the original gallery data and rotation reports present.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m assembly.compressed_id
```

## Results

With the original distance descriptor, **113 of 128** queries match the raw gallery. The full field and sampling step lowers that count to **72**. Passing through the learned code lowers it further to **20**. Using every fourth generated point gives 72 and 21 respectively. The number of generated points alone does little to explain the decline. Grid and linear codes also lose many matches.

Counts below are correct identities out of 128. Mean reciprocal rank (MRR) uses the full ranking before registration. The 512-point check repeats the descriptor search on a smaller sample. Registration is only run on the original raw or full decoded samples.

| Gallery | Top 1 | Top 5 | MRR | Top 1 at 512 points | Top 1 after registration |
|---|---:|---:|---:|---:|---:|
| Raw shell | 113 | 127 | .935 | — | 127 |
| Field without code | 72 | 109 | .686 | 72 | — |
| Learned | 20 | 47 | .277 | 21 | 41 |
| Grid | 17 | 43 | .255 | 13 | — |
| Linear | 9 | 29 | .156 | 10 | 26 |

| Paired top-1 difference | Percentage points | 95% interval |
|---|---:|---:|
| Field minus raw | −32.0 | −41.4 to −22.7 |
| Learned minus field | −40.6 | −50.8 to −30.5 |
| Linear minus field | −49.2 | −58.6 to −39.8 |
| Learned minus grid | +2.3 | −4.7 to +9.4 |
| Learned minus linear | +8.6 | +1.6 to +15.6 |
| Learned minus linear after registration | +11.7 | +3.1 to +21.1 |
| Learned minus raw after registration | −67.2 | −75.0 to −58.6 |

**The strongest bottleneck is getting the right identity onto the shortlist.** Registration recovers 41 of the 47 learned cases where the correct object was in the top five. It cannot recover the 81 missing identities. The learned gallery contains 120 distinct codes and the linear gallery has 128, so exact code collisions explain only a small part of the failure. The learned regions help over linear projection here. The gap over fixed grid regions is uncertain.

This measures identity available to one fixed matcher across different representations. Smoothing, sampling density and prototype choice can change local distance distributions. Only the gallery undergoes those changes, so part of the penalty may reflect a mismatch between decoded geometry and raw queries. The experiment does not establish how much identity a different matcher could extract, or whether changing the weights alone would resolve it.

## Processing both sides alike

An additional [diagnostic](domain.py) evaluates matched and mismatched preprocessing on the same 128 queries, with every fourth point retained from each generated cloud. The column names give the power applied to the field for sampling. The original power is four. With power two, sampling probabilities are proportional to the smoothed occupancy because the field itself is a square root. The final row gives the encoder the true pose solely to test sensitivity to the frame. That condition rotates the quantized target shell back into source coordinates, then constructs and compresses a fresh field. It cannot be used for blind retrieval.

| Gallery → query | Power 4, correct / 128 | Power 2, correct / 128 |
|---|---:|---:|
| Field → raw | 72 | 101 |
| Field → field | 96 | 106 |
| Learned program → raw | 21 | 32 |
| Learned program → field | 27 | 36 |
| Learned program → learned program | 14 | 20 |
| Learned program → learned program after supplied alignment | 75 | 80 |

Matching preprocessing helps a great deal with full fields. It is insufficient for the learned shape code. Re-encoding the query in its original orientation restores many matches, with a gap remaining even with the answer supplied. The [quarter-turn ablation](BUDGET.md) removes resampling as a confound. The [same-size memory experiment](MEMORY.md) tests reserving a few measurements for recognition directly.

Reproduce with `OPENBLAS_NUM_THREADS=1 python -m assembly.domain`. [All ranks](../run/assembly_domain.json)
