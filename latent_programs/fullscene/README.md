# What makes the generator look like a collage?

The renderer **composites separate subject layers**. Even when a fresh silhouette and its surface come from a pooled model, the subject still occupies its own rectangular frame. A contact shadow and local exposure adjustment cannot infer how a person balances on a board, what a cat occludes on a bed, or where a bicycle touches a street.

For the experiment that removes layers altogether, see [single-grid generation](../continuum/README.md). Neither approach has solved full-scene generation.

## Compare the sources of structure

We generated all [12 prompts](examples.txt) with seeds 0, 1 and 2. These are demonstrations, with no official scores. [Programs, source IDs and RGB hashes](../run/fullscene_draws.jsonl) include unsuccessful draws.

| Mode | Shape and surface | Background |
|---|---|---|
| Original | One stored quantized subject and its annotated silhouette per layer | A stored plate with annotated subjects removed |
| Region remix | Same silhouette and detail IDs. A second subject supplies bounded shifts to color and gain in corresponding branches at two scales. | Two plates from one learned context. A low-cost seam joins them with local color adjustment. |
| Pooled | Sample a family, two shape coefficients and a reflection. Generate a surface using family statistics. | Sample from a distribution of whole-frame color fields, pattern frequencies and contrast spectra. |

The remix is a diagnostic for reusing detail. It still relies heavily on photo memory. It can make a compelling horse and place an airplane across a tower. Background context can be arbitrary, framing changes between methods and some original annotation masks include groups of objects. An unrecognized subject can leave an empty scene. None of these images establishes that a recognizable subject was induced from unlabeled pixels.

### Where identity disappears

A second comparison holds the pooled background, object boxes, lighting policy and color requests fixed. We restore the original silhouette, the original surface or both. The swap uses normalized box coordinates, extending colors outside the paint mask by nearest valid pixel. This introduces stretching artifacts and can mismatch poses. It is an intervention on the renderer, not a perfectly controlled test of human recognition.

For the seed-zero horse, the stored outline restores separated legs. The stored surface alone projects details into a shape without legs. The zebra loses its stripes unless the surface is restored. The bicycle recovers recognizable wheels with stored surface information even though the generated silhouette is too solid. Restoring both leaves implausible contact in the cat and bed example.

We checked silhouette complexity separately across 80 categories. For each class we used 40 sampled masks and up to 40 quality-ranked noncrowd annotations from distinct held-out photo IDs within the class. Scores average within each class first. At a long side of 96 pixels, a disk opening of radius 3 removes narrow structures, including some boundary irregularities. The percentage removed is a descriptive measurement, not a count of body parts. [Individual values](../run/fullscene_contours.json) cover 2,473 reference masks and 3,200 generated masks.

| Class-balanced mean | Reference | Pooled |
|---|---:|---:|
| Grid perimeter divided by square root of area | 6.44 | 5.27 |
| Fraction of mask lost under opening | 3.50% | 0.71% |
| Tight box occupied | 61.6% | 70.7% |

Shape averaging, 25 × 25 resolution, retaining only two modes and keeping the largest component can all suppress thin features. Different reference and fitting populations can contribute. The test does not isolate a single cause.

## What the new checkpoint contains

The [fit](fit.py) used 17,837 training photos. COCO supplied object classes and polygons. We kept up to 150 quality-ranked examples per class, one per photo per class. In total 11,429 examples contributed to 303 shape families. Reflection-aware clustering pools at least four examples per family. [Signed distance fields](shapes.py) store a mean and two quantized principal directions, with aspect and occupancy varying jointly. A registered 16 × 16 surface pools color and gain, frequencies for the 48 most active pattern IDs and RMS cosine coefficients of residual brightness. The sampler draws fresh coefficients independently. This loses spatial phase and texture alignment, including distinctive markings.

For the scene field we regroup each of 24 previously learned visual contexts into up to six layout subgroups, retaining at least eight examples per subgroup. All 144 retained subgroups pool 32 × 32 color statistics across **whole photos**, so they can include traces of existing subjects. No individual photo grids enter pooled inference. Group text scores are the terms from the [context study](../scenery/README.md). [Relative geometry rules](../relations/README.md) and the deterministic noun parser place layers. A common scale and center offset reserve visible space for the scene. This is still a manually designed composition mechanism.

Only four runtime data files totaling 1,924,599 bytes are needed for the pooled generator. They are [shape and surface weights](../run/fullscene.npz), [term scores](../run/fullscene_terms.json), [relation rules](../run/relation_rules.npz) and [detail atoms](../run/book.npy). [Counts](../run/fullscene_fit.json) are separate. The isolated replay test uses only those four files. Small family sizes warrant a nearest-source audit before claiming novelty.

## Next construction to test

The parallel design reviews suggest combining three ideas in the [single-grid model](../continuum/README.md).

1. **Preserve the requested structure.** Keep anonymous part types, attachment positions and distinct occurrence handles available when refining the grid. Learn candidates from recurring branches with consistent relative geometry. A hole, a joint or a contact should remain identifiable as the grid subdivides. Avoid averaging front and side views with incompatible structure.
2. **Share a primitive and distinguish its roles.** On the earlier [matched-color test](../run/branch_reuse_color.json), 1,414 of 4,567 comparisons tied in the tree. Estimate how much each neighboring piece predicts another piece hidden from the model. Compare to within-photo swaps matched on color, distance and size. Split a role only when the held-out prediction saves more bits than storing the extra rule costs. Test unseen combinations and motion before assigning semantic meaning.
3. **Generate local contrasts conditioned on those parts.** A coarse-to-fine decision can use the surrounding edge, requested subject and relative location within a part. Force the same starting layout and seed while changing just the subject or relationship. Test whether the visible structure follows the instruction, whether unrelated areas remain stable and whether a matched shuffled-role model performs equally well. Keep a separate audit of nearest training neighbors.

These are research proposals. Only the local color split predictor has been fitted. The part graph and role learning are open.

## Reproduction

From `latent_programs/`, generate an image without downloading source data.

```python
from fullscene.model import Generator

model = Generator()
image, program = model.generate("A horse standing in a grassy field", seed=0)
image.save("pooled.png")
program["layers"][0]["shape"]["coefficients"][0] = 0.8
model.render(program).save("edited.png")
```

To refit, follow [the single-grid setup](../continuum/README.md) through scenery extraction, retaining the committed scene context centers. The term scores can be extracted again from the earlier index using the command below. The full comparison also requires private banks rebuilt from the training data and DejaVu Sans. These commands overwrite the fitted results. Use the committed weights for comparable samples. The fit ran on Python 3.11. Draws used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0. Exact numerical results can vary with versions.

```sh
python -m fullscene.fit
python -c 'import json,pathlib as p; p.Path("run/fullscene_terms.json").write_text(json.dumps(json.load(open("run/scene_plates.json"))["terms"],sort_keys=True,separators=(",",":"))+"\n")'
python -m fullscene.contours
python -m regions.fit --materialize
python -m scenery.plates --materialize
python -m fullscene.study
python -m continuum.report
python -m fullscene.view
```

Open `cache/fullscene/gallery.html`. The offline gallery includes WebP previews of all combinations. PNGs, the memory banks and source photography stay outside Git. COCO 2017 annotations © COCO Consortium, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We rasterized and pooled silhouettes and computed class-level measurements. See [sources and separate photo rights](../regions/DATA.md).

Runpod CPU5c worker `64e3lbxq7ritfu` ran 02:20:43 to confirmed EXITED by 02:24:30 UTC on 2026-12-31. Eight vCPUs at $0.28/hour imply about $0.0176 compute including downloads. The billing query returned no pod records when checked. The separate single-grid run cost an estimated $0.0141. Both workers stopped. The estimates exclude unreported charges.
