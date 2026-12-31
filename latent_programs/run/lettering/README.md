# Editable type

![Rear badge before and after the single string edit](comparison.png)

The first panel is the original [bus](../folio/bus/scene.json). For the
second, [the example builder](../../tabby/text_examples.py) replaces
the fitted marks with one text surface attached to the plate. I read
the wording from the source photo and supplied the frame by hand.
The third panel uses the [rename patch](rename.patch.json). The crops
come from direct 1024 × 1024 renders. The original bus remains unchanged.

A second example uses [three strings on a road sign](scene.json).
The [sign patch](sign.patch.json) changes the route, destination and
distance. The sign's angle and lettering use the same parent group.

![Sign at 256 pixels](sign.png)

Run from the directory containing codec.py with NumPy, Pillow with
FreeType, SciPy and opencv-python-headless. The examples and tests
work offline. See the [format guide](../../SCENE_FORMAT.md#editable-text).

```sh
python3 -m tabby.program run/lettering/scene.json sign.png
python3 -m tabby.large run/lettering/scene.json cafe.png --patch run/lettering/sign.patch.json
python3 -m tabby.large run/lettering/bus.json bus.png --size 1024
python3 -m tabby.large run/lettering/bus.json coastal.png --patch run/lettering/rename.patch.json
python3 -m unittest tabby.test_lettering
```
