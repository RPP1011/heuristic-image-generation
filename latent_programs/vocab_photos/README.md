# Editable subjects from labeled photos

[The contact sheet](../run/vocab_photos/subjects.png) shows all 47 selected templates rendered independently through Tabby and the existing 64-square codebook. Comparing canonical IDs with the current sketch bank gives 29 additional IDs and 18 existing subjects with a fitted color example. One example supplies one pose. Mouse here means a computer mouse.

**Supervision.** COCO train2017 supplied each label and outer silhouette. A manual review selected instances and assigned aliases. The fitter finds connected areas of similar color within a single silhouette. These regions permit local edits. They give no evidence that a leg, wheel or other anatomical part recurs across subjects. The proof provides a visual check of the fitted programs. It cannot measure recognition accuracy or demonstrate discovery from RGB alone.

## Offline use

From `latent_programs`, `vocab_photos.build.entries()` loads [the reduced programs](../run/vocab_photos/subjects.json) using only the standard library. Each contains an identity world, a subject group and its region groups. A background must be supplied by the scene compiler. The JSON contains 989 groups including roots, 944 surfaces and 21,918 outline vertices in 475,711 bytes. Ordinary gzip compression gives about 95 kB. These are the standalone source costs before shared packing. The PNG is a review artifact.

The example below changes two actual coordinates by hand. The cyan-green change should affect only the visible area of one donut region in the unquantized field. The subsequent translation should move the entire donut 8 output pixels.

```python
from tabby.program import edited, render
from vocab_photos.build import entries
from vocab_posters.proof import frame

scene = frame(entries()["donut"]["scene"])
recolored = edited(scene, {"surfaces/region_1/tone/base": [55, 240, 25]})
scale = scene["groups"]["world"]["scale"]
moved = edited(recolored, {"groups/subject/shift": [8 / scale, 0]})
before, after = render(scene), render(moved)
```

```sh
python3 -B -m unittest vocab_photos.test_subjects
python3 -B -m vocab_photos.proof
```

Tests check all source records against the frozen semantic exclusions, every visible surface and an exact shift of the full surface-ID field for each subject. They also check the isolated donut color edit before the codec, whose quantization can change adjacent pixels.

## Refit from the local research cache

The fit uses `cache/knowledge/annotations.zip`, existing `cache/inverse_frames/*-frame.rgb.png`, the training roster and the fixed [choices](picks.json). Use the repository Python dependencies with orjson and PyArrow. The measured run used NumPy 2.3.5 and OpenCV 5.1.0. Reading the full COCO annotation file takes several GB of RAM. No downloads or model training are involved.

```sh
python3 -B -m vocab_photos.select
python3 -B -m vocab_photos.fit
python3 -B -m unittest vocab_photos.test_subjects
python3 -B -m vocab_photos.proof
```

1. Begin with 2,000 training frames. Exclude all IDs in both `semantic_fit/pool.json` sections and `semantic_fit/roster.json`, leaving 1,797. Exclude people, crowds and instances occupying less than 1.5% of a frame. Rank by size, bounding-box fill, frame-edge contact and fragmentation. Up to eight candidates per category yielded 567 candidates from 484 images. Masked selection sheets stay in the ignored cache.
2. For each chosen image and annotation ID, map the original polygon to the 160-square full-frame coordinates using the rounded aspect-preserving dimensions and centered integer padding. Simplify the outline at 0.4 pixels. On a slightly eroded support, use bilateral filtering and seven seeded LAB clusters. Keep up to 20 connected regions by size and color contrast. Each editable surface gets its own fitted three-channel base and two linear slopes using Tabby's local coordinates.
3. Review the initial 58 decoded fits, inspect alternatives and rerender the final set. Rejected cake, cell phone, chair and dining table had poor views or broken silhouettes. Carrot, frisbee, hot dog, snowboard and surfboard were too ambiguous. The stop sign lost its lettering and the handbag retained a distracting mark. Swapping source instances improved the bear, bicycle, dog, donut, elephant, orange, potted plant, scissors and teddy bear. The retained plant, parking meter, sink and top-down umbrella still depend heavily on context. The keyboard loses key detail. Surface regions can span holes or include background colors.

The final 47 annotations come from 46 photos. Image 17409 supplies both the bottle and the wine glass. This is a supervised research set. [Photo source records and indexed terms](SOURCES.md) include multiple license types with use and redistribution restrictions. Check applicable rights before publishing derivatives.
