# Encode individual photographs as editable scenes

[Paired examples](../run/inverse_probe/pairs.png) · [Batch measurements](../run/inverse_probe/summary.json) · [Scene format](../SCENE_FORMAT.md)

## Batch conversion

The unit is a **photo and a proposed subject region**. The [existing split](../partfirst/photos/PROTOCOL.md) contains 2,418 training observations across 2,000 photographs and 80 words. Multiple subjects can share a source photo. Only training IDs enter this batch. The old localizer used words and evidence from the wider collection, so the experiment assumes weak foreground support. This is a conditional reconstruction diagnostic on the training photos. It cannot establish detection accuracy, semantic understanding or generalization to new photographs.

1. Read COCO training images from the original six cached shards. Verify the JPEG digest and dimensions against the photo ledger. Use the [old weak support and GrabCut refinement](../partfirst/photos/data.py) to obtain a 160 × 160 crop and mask.
2. Pass **only the RGB crop and mask** to [the encoder](batch.py). The [region extractor](../partfirst/photos/regions.py) smooths RGB, clusters foreground colors in Lab and finds connected components. It keeps up to 36 large regions of at least 18 pixels each. The external contours are simplified at 0.94-pixel tolerance.
3. Map each contour and pivot to a 256-unit scene. An independent neutral backdrop and flat mean-tone subject silhouette provide the control. Each additional region gets an area-ordered depth, parent, editable placement, color and vertical shading slope. All regions move with the subject. The polygons, pivots, colors and bindings all count toward the scene size.
4. Replay through the shared renderer. The source crop and mask are kept only for diagnostics. Each scene can render independently. Raw inputs, masks, word labels and photo IDs are absent from the scene. Setting `groups.subject.shift` to `[16, 0]` moves the whole subject ten pixels in a 160-pixel replay. Changing `surfaces.region_1_color.tone.base` edits one region in a scene that contains it.

All 2,418 training observations produced a complete crop, mask and scene. The JSON files contain 79,113 local regions in total and occupy 33,592,966 bytes before compression. Every scene has at least one local region.

The procedure can lose holes, merge small or similar-colored features, reverse depth order and retain background inside a weak mask. Geometry is paid for separately in each scene. A color region can split a physical object or span several parts. These programs are candidates for testing reusable primitives across images. Repeating a number like `region_1` across programs carries no correspondence claim.

## Run

Use the same Python dependencies and local data cache as the [photo study](../partfirst/photos/README.md) and Node.js. Run from `latent_programs/`.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m inverse_probe.batch
python3 -B -m unittest inverse_probe.test_batch
python3 -B -m inverse_probe.measure
python3 -B -c 'from inverse_probe.measure import pairs, OUT; pairs(OUT / "pairs.png")'
python3 -B -m inverse_probe.export /tmp/photo-scenes
```

`cache/inverse_probe/index.json` lists each ID and word, number of local regions, scene bytes and foreground area. The corresponding files use the stem `{id}-{word}` with suffixes `.json`, `.rgb.png` and `.mask.png`. For an interrupted run of the same encoder version, add `--resume` to the batch command. It checks each cached triple and re-encodes incomplete observations. Cached triples should only be reused under the same code and inputs.

The export command packages all scene JSON files with their scores in `scenes.zip`. Open `inspector.html` in a modern browser to compare against source thumbnails or edit a scene offline. Thumbnails are only in the viewer. They never enter the rendering call.

The [evaluation](measure.py) replays every saved program twice through the [shared browser renderer](replay.mjs). The control keeps just the subject silhouette and background. Measure mean absolute RGB error on the proposed foreground, then intersection over union of the visible subject with that support. The mask already supplied the base contour. High overlap here checks conversion fidelity and cannot independently validate localization. The example sheet samples eight ranks from the 1st to the 99th percentile by full-scene RGB error.

## Why the encoder keeps each image's own geometry

A separate [diagnostic](PROTOCOL.md) tried fitting only a prototype ID, rotation, scale and translation from the existing bank. A generated image of each of the 80 subjects recovered its ID every time. Mean silhouette overlap was 0.952 versus 0.483 with the correct ID and neutral placement. The overlap remained 0.952 when adding the same 12° rotation to the fitted and hidden codes.

The real crops exposed a different problem. The left column below uses the 80 photos around which the original bank was built. The right uses a second training photo for each word. Both are in-sample. Every row uses the original localized crop.

| Input to the frozen-bank matcher | Anchor IDs recovered | Other IDs recovered |
| --- | ---: | ---: |
| RGB with rectangle-initialized GrabCut | 32/80 | 1/80 |
| RGB and previous weak foreground | 80/80 | 3/80 |
| Previous foreground alone | 80/80 | 2/80 |

With the previous support and RGB, the second group averaged 0.753 mask overlap even though the selected ID was usually wrong. Correctly fitting one synthetic program or matching an outline offers little evidence of recovering the subject on another photo. For the batch we retain each observation independently.

[Per-image outputs](../run/inverse_probe/report.json) · [Matcher](run.py) · [Renderer bridge](decode.mjs)

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m inverse_probe.run
echo '[[0,12,75,16,0]]' | node inverse_probe/decode.mjs --scene
```

The second command bypasses inference with a manually set bank ID, angle in degrees, scale percent and x/y shift in scene units. The bank is needed to expand a five-number code. The independent JSON batch has no such dependency.
