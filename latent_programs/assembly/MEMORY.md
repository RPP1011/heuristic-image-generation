# Can the same 20 bytes remember an object and draw it?

Additional probe fixed before accessing ranks 641–768. Use the disjoint shell observations and held-out scoring subset of the [rotation test](ROTATION_PROTOCOL.md). We observed poor identity retention after decoding on that earlier cohort. Instead of reconstructing all identity cues from the sampled field, devote exactly five of the existing 20 bytes to a simple rotation-invariant signature of the original observed shell.

- The first 15 bytes store 24 prototype IDs packed high bit first. The [eight least sampled slots](USAGE.md) use the defaults from the training index. Derive this shared layout from the frozen weights, with no object-specific metadata.
- The last five bytes store three sorted principal standard deviations and the 25th and 75th percentiles of distance to the shell centroid. Round to multiples of 1/255 with saturation to [0,1]. Compare signatures by L1. No learned scale, hidden gallery descriptors or per-object pose needed.
- Compare full 20-byte generation, 15-byte generation and the joint code. For the first two, match their decoded geometry against the rotated shell with the earlier invariant matcher, using every fourth generated point for speed. Compare an uncompressed raw gallery separately. No registration reranking. Score generation with the correct source association, three original oblique cameras, upright frame and the 768 reserved points. This isolates the effect of removing the eight regions from an identification mistake.
- Require a top-1 gain of .20 or more with positive lower paired 95% bound versus the full generative code and retention of mean silhouette IoU within .01. Compare 10,000 paired resamples of subjects with seed 197. Check individual losses before recommending a replacement. This tests an explicit division of labor at equal storage. The extra five bytes cannot generate anything alone.

## Results on 128 more identities

**The five measurements retained most of the identity signal at almost unchanged mean silhouette overlap.** This is a storage tradeoff. The signature bypasses the decoder and does not improve its surfaces or locate a semantic part.

| Gallery entry | Correct first match | In top five | Mean reciprocal rank | Silhouette IoU |
|---|---:|---:|---:|---:|
| Original shell | 108 / 128 | 126 / 128 | .906 | — |
| 20 bytes of shape | 24 / 128 | 55 / 128 | .305 | .6350 |
| 15 bytes of shape | 21 / 128 | 53 / 128 | .288 | .6337 |
| 15 bytes of shape + 5 bytes of measurements | 103 / 128 | 126 / 128 | .874 | .6337 |

Compared with 20 bytes devoted to shape, top-1 increased by .617 [.523, .703]. The joint representation recovered 82 misses and lost three correct identifications. Mean silhouette IoU changed by −.00125 [−.00285, +.00004]. Both screening checks passed. On object 729, however, overlap fell from .674 to .602. The lower-traffic slots can matter a great deal for a specific shape.

The original and reduced shape codes are matched via the rotation-invariant descriptor of their decoded geometry. The joint code is matched directly via its five measurements against the same measurements on the query. Those are different recognition rules. The original shell row uses the full invariant descriptor on the two observations. None of these scores establish recovery of the same identity from arbitrary photos. The known scale and common center, clean depth observations and limited gallery all help. For generation without a source observation the signature carries no additional evidence.

[Programs and ranked results](../run/assembly_memory.json) · [Code](memory.py) · [Weight audit](USAGE.md)

Reproduce from `latent_programs` with the [assembly dependencies](README.md). The first command reruns the test using the cached data. The second needs only the shared weights.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m assembly.memory
python -m assembly.replay --joint 8701d8813e067805dc06002000640013387343a9 --out cache/assembly/memory
```

The output JSON contains the original joint payload, the five byte values and the expanded 32-choice rendering code. Explicit edits affect the rendering. If the shape changes, the stored identity describes the original observation.
