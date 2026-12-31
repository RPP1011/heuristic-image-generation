# Five views, one scene format

Each row shows the original 256 × 256 **decoded reconstruction** and one
program edit. Click the subject for its full JSON. The changes are small
[patches](../SCENE_FORMAT.md) applied before rendering.

| Scene | Reconstruction | Edited view | Change |
| --- | --- | --- | --- |
| [Snowboarder](../run/folio/jump/scene.json) | ![Jump](../run/folio/jump/image.png) | ![Turned hand](../run/folio/jump/edit.png) | [Rotate the hand](../run/folio/jump/edit.patch.json) about the wrist. The fingers follow. |
| [Soup](../run/folio/soup/scene.json) | ![Soup](../run/folio/soup/image.png) | ![Moved garnish](../run/folio/soup/edit.png) | [Move the garnish](../run/folio/soup/edit.patch.json) with the leaf edges. |
| [Bus](../run/folio/bus/scene.json) | ![Bus](../run/folio/bus/image.png) | ![Paint](../run/folio/bus/edit.png) | [Change the paint](../run/folio/bus/edit.patch.json) on the body, hatch and their colored details. |
| [Rowboat](../run/folio/boat/scene.json) | ![Boat](../run/folio/boat/image.png) | ![Moved gull](../run/folio/boat/edit.png) | [Move the second gull](../run/folio/boat/edit.patch.json) along the rail. |
| [Dining room](../run/folio/room/scene.json) | ![Room](../run/folio/room/image.png) | ![Larger clock](../run/folio/room/edit.png) | [Scale the clock](../run/folio/room/edit.patch.json) around its center. |

## What the program supplies

I chose five existing COCO training photos for their different subjects,
light and materials. I wrote the group attachments, pivots, boundaries,
light positions, grain settings and mark guides for each view. The four
gulls reuse one body and wing design. The window bays and chair slats
also use explicit repeated geometry. No discovery of these groups is
implied.

[The fitter](fit.py) solves for color coefficients on the supplied
surfaces, locates connected regions of light, dark or color difference
from that first estimate, simplifies their outlines and solves for color
again. The number and threshold of these regions depend on the supplied
material. The garnish includes a manually specified area for nearby leaf
edges that otherwise stayed behind when moved. The scene files contain
all fitted geometry and color. The experiment used local CPU computation,
no gradient descent and no Runpod spend.

One surface wins at each sample. There is no RGB cutout or finishing
pass. The whole field goes through the same book as the cat and zebra.
The [checks](../run/folio/report.json) measure mean absolute RGB error on
the fitting view in 0–255 units. No changes were observed outside the
4 × 4 blocks touched by each intervention. Each program is specific to one
photograph. Text generation, automatic geometry recovery and new views
are untested. The face, small lettering, picture frames and feather
detail are simplified, and material textures differ from the photographs.
The high-resolution render makes polygon edges more apparent.

## Reproduce

Use NumPy, SciPy, Pillow and opencv-python-headless from the directory
containing codec.py. These commands require no source photos.

```sh
python3 -m tabby.program run/folio/boat/scene.json boat.png --tokens boat.tokens.json
python3 -m tabby.large run/folio/boat/scene.json large.png --size 1024
python3 -m tabby.large run/folio/boat/scene.json moved.png --size 1024 --patch run/folio/boat/edit.patch.json
python3 -m folio.check
```

To refit, place the COCO train2017 JPEGs in `cache/quality` under their
numeric IDs with no leading zeros, for example `58481.jpg`. See
[sources.json](sources.json) for image IDs, SHA-256 digests and crop
boxes in left, top, right, bottom order. Run `python3 -m folio.fit`
and then `python3 -m folio.check` to recompute same-view errors.
To refit one view, pass its name, for example `python3 -m folio.fit bus`.
