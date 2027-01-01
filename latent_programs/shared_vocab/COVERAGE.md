# What does the image encoder recognize?

> Historical experiment. Commands using the retired photo encoder or its training labels require the [archived code at f77fb3e](https://github.com/RPP1011/heuristic-image-generation/tree/f77fb3ef9cc8759a740e5a588133c213be18d5ca/latent_programs/shared_vocab).

This page records the first inventory pass. The [follow-up](RECURRENCE.md) evaluates the additional rules used in later runs. The commands below describe the archived experiment.

The [inventory report](../run/shared_vocab/coverage.json) covers all 4,932 local COCO train2017 photos. Most subjects remain unidentified. This is an in-sample development audit. The rules and cutoffs changed after inspection, including inspection of the extension set. There is no independent test estimate here.

## Three ways of measuring progress

| Measure | Prior structural rules | Selected rules | Including experiments |
| --- | ---: | ---: | ---: |
| Photos with no named visible piece | 3,535 | 3,433 | 3,408 |
| Photos with a matching COCO box | 272 | 310 | 329 |
| Photos with every non-crowd box matched | 1 | 26 | 31 |
| COCO object proposals | 699 | 743 | 775 |
| Matched boxes of 33,078 | 303 | 341 | 361 |
| Matched visible masks of 33,078 | 267 | 301 | 321 |

* **Any name** includes a sky, a horizontal slat field or a part, even if the label is wrong. The original 35 photos dropped from 23 to 18 without names. Only 12 of them have a box match. Only two have every non-crowd box matched.
* **Objects** use only the 80 COCO category IDs. 637 photos have a proposal. In 4,295 there is no such proposal. Of 743 predictions, 402 have no matching box. These include wrong labels, errors of extent, duplicate hypotheses and possible omissions in the annotations. No individual in a crowd gets credit.
* **Parts and background** need separate checks. An initial review of 35 photos supplied [441 additional regions](../run/shared_vocab/scene_notes35.json). Five match the requested role, parent role and outline. These are a wall, a person's head and three skies. For three more there is a role but no one-to-one placement match. In 433 cases the requested role is absent. Exact roles matter. A field of horizontal slats in photo 82568 is insufficient to identify window blinds, let alone the cat in front of them.

The data cover the 636 development, 1,364 reserved, 600 additional and 400 confirmation photos from the [prior study](GENERALIZATION.md), plus 1,932 other local photos. The original 35 overlap development. All photos contain at least one non-crowd instance. There are also 331 crowd annotations across 312 photos. Outside the 35, background and part coverage is largely unmeasured. A complete COCO match cannot certify a complete scene.

[Group review](crowd_review.py) decodes each original, column-major COCO run-length mask separately. It measures the union of the predicted visible footprints of the same category inside the group. Only 11 groups had any overlapping evidence. None reached 50% coverage. One unmatched individual proposal fell mostly inside a group. All groups remain unresolved. For 307 annotations, the archived area field differs from the foreground pixel count in the run lengths. Both values are preserved. Overlaps use the decoded mask.

## What changed in the encoder

[The search](object_shapes.py) receives the same full, unpadded luminance image for every category. It appends bounded polygons and parent links to the existing RGB room and silhouette searches. Independent candidates can coexist. A background pass reorders the sky and slat fields behind foreground pieces and remaps child indices. The trace keeps the rule, score and uncertainty separate from the latent. Scores are local measurements, not calibrated probabilities.

| Proposal | Non-crowd targets | Predictions | Box hits | Mask hits |
| --- | ---: | ---: | ---: | ---: |
| Person | 9,181 | 653 | 300 | 266 |
| Chair | 1,473 | 46 | 3 | 1 |
| Zebra | 217 | 26 | 21 | 17 |
| Stop sign | 46 | 10 | 10 | 10 |
| Floor toilet | 196 toilets | 5 | 4 | 4 |
| Traffic light | 427 | 3 | 3 | 3 |

* [Stripes](striped_shape.py) must repeat across a surface and persist along it. Test curvature and attachment of supports, with a separate truncation allowance. A station roof in 91063 passed the first version. Its grid shared a pair of perpendicular directions. Checking concentration around a rotated orthogonal grid removed three false alarms with no loss of the 21 box hits. Branches around a bird in 98674 still pass.
* [Signs](octagon_shape.py) require the border and aligned stroke evidence. [Signals](traffic_shape.py) require three lenses in a vertical housing. These narrow searches miss most distant and oblique examples. All three accepted lights survive reflection. Mild blur loses one and admits a striped tie. Treat them as tentative.
* [Floor fixtures](basin_shape.py) require a drain in a supported pan. A raised seat in 52068 is an experimental hit. The raised-seat rule also fired on kitchen fixtures. [Key rows](button_shape.py), [radial dials](dial_shape.py) and the raised-seat path remain experimental. Enabling all three adds 32 proposals and 20 matches on the inventory. They add six proposals and one match on the extension.
* [Sky](sky_shape.py) requires a broad opening above a sustained skyline, using local gradients, texture below and variation with elevation. 84 candidates passed. Inspection found sky in the photos, with errors around clouds and kites. All 84 survive reflection. Only 69 survive a 10% intensity increase. Small gaps and thin horizon strips are missed. [Slats](blinds_shape.py) use common endpoints, tilt and spacing. Fourteen fields in ten photos include shutters and other regular structures.

These are programmed detectors. Agents inspected development photos, proposed rules, tested failures and produced review outlines. Earlier person rules also use the [supervised directional tables](GENERALIZATION.md#what-is-learned). No pretrained model, gradient optimization, reference file or image ID enters the new detectors. The older RGB wrist and foliage paths are still present. Luminance contrast can still respond to shading.

## Separate perception from geometry

[Scoring](coverage_study.py) uses full frames with the longest side at 160 pixels, before 256-unit scene rounding. Rasterize each polygon in drawing order. A pixel belongs to the last piece covering it. Use the union of the visible pixels of a root and its descendants. Match each category independently, once per reference and prediction. First maximize the number of matches at intersection over union of at least 0.50, then break ties by overlap. Score boxes and masks independently. The catalog lookup, detailed appearance fit and final token decoder are outside these counts.

[Replay](replay_labels.py) projects the integer scene coordinates back into that same frame. It scores automatic estimates again, then repeats with manually or externally supplied geometry. Corrected objects keep their annotation identities. Every COCO annotation has a trace in the reference archive. A single contour is simplified to at most twelve vertices. The 3,174 multipart objects use a hull that can bridge gaps. Eighteen small shapes need a minimum rectangle after rounding. Crowds receive a group box. Smaller fragments generally draw after larger ones. These choices are approximations.

| Test | Box hits | Mask hits |
| --- | ---: | ---: |
| Measured automatic polygons | 341 | 301 |
| Quantized automatic latent | 339 | 301 |
| Corrected latent, each reference alone | 31,556 | 32,256 |
| Corrected latent, all visible pieces and children | 31,288 | 31,222 |

The automatic path rarely proposes the right object. Rounding accounts for a net loss of two box matches. In corrected scenes, overlapping pieces and child assignment cost 1,105 individual mask matches and recover 71. This is a geometric diagnostic. It says nothing about photorealism. The corrected labels never count as detections. The [supplemental check](review_parts.py) measures each requested piece alone because a background or contributing part may be occluded. It checks the parent role without verifying which instance of that parent owns the piece.

### Edit control

Use the reference latent for photo 82568 with the shared library. Moving the cat by (8, 4) changes eight expanded transforms including both eyes and the collar tag. The other seven stay fixed. On the automatic latent for 63958 both detected legs follow the zebra. The same [test suite](test_coverage.py) also exercises a directly written zebra beside a stop sign without the image encoder.

```python
import json
from zipfile import ZipFile
from shared_vocab.library import Library

lib = Library()
with ZipFile("references.zip") as archive:
    z = json.loads(archive.read("82568/latent.json"))
moved = lib.edit(z, "cat", move=[8, 4])
print(lib.describe(moved)["entities"])
```

## Reproduce the audit

Use the research checkout from `latent_programs/` with the local image caches, COCO annotation archive, the packages in [the runtime guide](README.md) and orjson. The archive provides the original train annotations and the category names in the validation metadata. It is only opened for evaluation. The prior image exports are in `cache/inverse_frames` and the additional originals in `cache/contours`. None of the photos ship in the runtime.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
archive=cache/knowledge/annotations.zip
out=cache/label_audit
mkdir -p "$out"
python3 -B -m shared_vocab.coverage_study "$archive" "$out" --jobs 2
python3 -B -m shared_vocab.label_targets "$archive" "$out/references.zip"
python3 -B -m shared_vocab.review_parts "$out/automatic.zip" "$out/parts.json"
python3 -B -m shared_vocab.replay_labels "$archive" "$out"
python3 -B -m shared_vocab.crowd_review "$archive" "$out"
python3 -B -m shared_vocab.review_queue "$out"
python3 -B -m unittest shared_vocab.test_coverage
```

The recorded audit reused cached per-rule passes. On 32 photos, re-running all branches gave the same latents under all three settings. The JS compiler verified every entity binding in both archives. The time-consuming step was the prior structural search, about fourteen minutes on this local CPU. There was no paid compute.

The [review queue](review_queue.py) prioritizes images with no named pieces, then the original review set and the largest proportion of missing instances. Every image remains open for broader review. Use `errors.jsonl` for exact references, detections and missed IDs, `replay_errors.jsonl` for corrected geometry failures and `queue.jsonl` for the next cases. A missing role means that the final proposal list lacks that category anywhere in the image. A localization or count failure means there is at least one proposal of that category. It does not identify a specific internal cause. Inspect intermediate proposals before changing a rule.
