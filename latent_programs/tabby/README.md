# Sleeping tabby, window and seat

[Decoded scene](../run/tabby/tabby.png) · [Full structural state](../run/tabby/scene.json) · [Checks](../run/tabby/report.json)

This is a one-view inverse study of the sleeping cat in DreamLite2, Figure 3,
row six, last column. I laid out the group hierarchy, silhouettes, initial
markings, and local materials from the reference. I reused the fitted sill.
A finite path search tracks light and dark curves within 3.5 pixels of
the initial guides. Ridge regression estimates RGB shading on each visible
surface. I set contrast and light accents during visual iteration. No
gradient descent, general text generation or automatic part discovery
is claimed. The structures and fits are specific to this view.

Run in latent_programs or from the extracted zip. Dependencies are
NumPy, Pillow, SciPy and opencv-python-headless. The archive needs
no network access or source photos for replay.

```sh
python3 -m tabby.program run/tabby/scene.json cat.png
python3 -m tabby.program run/tabby/scene.json turned.png --patch run/tabby/head.patch.json --save-scene turned.json
python3 -m tabby.program run/tabby/scene.json smooth.png --smooth
python3 -m tabby.check
```

Groups are attached by parent. Each transformation acts around pivot,
using pixel shifts, degrees counterclockwise, and uniform scale in the
rest view. The head has both ears, both eyes, and the muzzle as children.
The JSON surfaces resolve visibility by depth. They have polygon or smooth
outlines in rest coordinates. Marks specify width followed by successive
x, y pairs. Light spots specify center, radii and optional angle. Grain
parameters specify amplitude, spatial scale, orientation, aspect and seed.
Tone vectors give base RGB and signed changes across each feature.
The contact term uses distance to the projected geometry of the named
group, with a directional offset. Visibility selects one surface at
each sample, then one scene field is encoded and passed to the original
decoder. There are no pasted RGB examples or image finishing steps.

For refitting only, pass the [original embedded JPEG](../one_to_one/README.md)
to `python3 -m tabby.fit path/to/tabby.jpg`. The SHA-256 is checked.
The reference is never read by the compiler. The checks verify exact
replay, edit locality and ordering. Same-view metrics are only computed
when the reference is present. The grain loses some exact color fidelity.
Fine hairs and whiskers, stripe contrast, latch and thin window edges
remain imperfect. Large pose changes may expose missing back surfaces.
The local CPU experiment incurred no Runpod charges.
