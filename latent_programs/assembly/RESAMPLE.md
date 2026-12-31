# Can the decoder close gaps without changing a part address?

[Protocol](RESAMPLE_PROTOCOL.md) · [128 programs and scores](../run/assembly_resample.json) · [Sampler](connected.py)

**The improvement was measurable but too small for the planned switch.** On 128 new identities, the disconnected fraction fell by .64 percentage points. The screen required a full point. The change also made nearest-surface distance and F1 slightly worse. The main generator still uses the original sampler.

## Intervention

Keep all five boxes, density IDs and per-piece sample counts fixed. Protect the closest existing point to each nearby piece. For each potential interface, draw additional candidates from the part's own density using a third power to reach thinner regions. Look for support from two samples on its own side and one across the gap. Offer at most four new points at each interface. Replace isolated points first, then redundant ones in dense neighborhoods. Each piece of at least ten points can change up to the greater of one point and 5% rounded down. The simpler control redistributes isolated points without proposing cross-part contacts.

| Mean over objects | Original | Isolated only | Contact |
|---|---:|---:|---:|
| Changed samples of 2,048 | 0 | 6.97 | 13.27 |
| Loose 3D points | 4.63% | 4.51% | 3.99% |
| Loose visible pixels | 2.58% | 2.41% | 2.25% |
| Foreground area | 6.807% | 6.784% | 6.790% |
| Mean distance | .04311 | .04360 | .04358 |
| 3D F1 | .89547 | .89407 | .89413 |
| Silhouette IoU | .68935 | .69005 | .69040 |
| Visible edit IoU | .43355 | .43450 | .43427 |

The 95% paired interval for reduced 3D fragmentation was .21 to 1.22 percentage points against the original. The gain over isolated resampling was .52 points (.09 to 1.08), clearing that secondary threshold. The effect was uneven. There were 68 improvements, 58 ties and two losses. Removing the largest gain, case 1171, leaves only .46 points of mean improvement. Case 1174 worsened by 5.27 points. The corresponding gain in silhouette overlap averaged just .105 percentage points. A few added samples can join large components under a .12 distance threshold without visibly repairing an object.

These were eligible ranks 1153–1280. The input uses six simulated depth images from half of each surface. The other half supplies the three oblique scoring views and evaluation click. Test labels are never used for sampling. All three decoders reuse the same subset of sample indices from the originally selected height band. This is an address-preserving resampling test. The [independent observation experiment](PERSIST.md) asks a different question about transporting a selection when the object turns.

From `latent_programs`, install the [assembly dependencies](README.md), run `python -m assembly.fetch`, then `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m assembly.resample_eval`. The evaluation uses existing weights and local CPU time.
