# What a pose edit changes

A scene is a program with typed fields. Each layer references a quantized appearance grid and a binary mask. A pose edit adds joint positions to the program. A change of verb proposes a pose and object location. These operations have different meanings.

[Four example programs](example.json) · [Renderer](skin.py) · [Development failures](../run/articulation.json) · [Training sources](../actions/DATA.md)

| Operation | Field written | Fields preserved |
|---|---|---|
| Move the ball | Ball center in normalized canvas coordinates, from (0.299, 0.116) to (0.240, 0.895) | Actor, both appearance references and both sizes |
| Tint the ball cyan | RGB values in 1,452 cells of the effective ball grid | Detail pattern IDs, gain indices, silhouette and pose |
| Rotate a shoulder | Target elbow and wrist in the native crop | Torso, lengths, ball coordinates and appearance grids |
| Request another action | Borrow limb directions, then predict an object center | Appearance references, actor frame, object size |

In the [codec](../codec.py), each 4 × 4 patch stores five integers. RGB channels range from 0 to 31, the pattern ID from 0 to 255 and the gain index from 0 to 15. The decoder scales RGB by 255/31, adds the signed detail pattern multiplied by its gain to all channels, then clips. For example, the ball's cell at zero-based row 20 and column 24 changes from `[23, 5, 10, 104, 1]` to `[4, 25, 27, 104, 1]`. The [tint operation](../regions/palette.py) works on a copy. It leaves the stored ball unchanged.

## Direct control

Run from `latent_programs/` with the [action model and its two appearance caches](../actions/README.md#run-locally). The following code uses the original COCO region bank. No new training, neural generator or external judge is involved. Additional Runpod cost for this experiment was **$0**.

```python
from articulation.model import RigModel

m = RigModel()
p = m.compile("a person throwing a ball", 1)
q = m.turn(p, 6, -65)
q = m.turn(q, 8, -70)
q = m.turn(q, 11, 45)
q = m.turn(q, 13, 20)
m.render(q).save("pose_only.png")  # The ball stays beside the old hand.
r = m.change_action(p, "kick")
m.render(r).save("automatic.png")
```

Angles are clockwise in image coordinates. The [manual demonstration](demo.py) adds a ball offset of (−0.075, −0.030) from the moved ankle. This offset and the four angles were hand-selected after looking at the outputs. Neither the direct edit nor the automatic example tests generalization. The `role` on a manually edited program describes its source. The decoder reads `rig.target` and the layer fields. The operation list records how the pose was obtained. The automatic path records a new role, donor and rule contributions.

`m.reach(p, 10, [12, 55])` requests a wrist position in the actor's original pixel frame. [Inverse kinematics](kinematics.py) clamps unreachable targets, preserves link lengths and keeps the original bend when possible. `m.place(p, [0.24, 0.895])` instead uses normalized canvas coordinates. The example actor is 104 × 192 pixels before display scaling.

[Ownership](partition.py) uses paths through foreground pixels to assign a static region and up to eight moving regions. COCO annotators supplied the keypoints and mask. The [surface map](skin.py) rotates samples after texture decoding, blends local rotations near joints and interpolates stretched edges up to three pixels. The grid itself stays fixed. An angle edit can move a sleeve but cannot reveal a hidden arm, reconstruct fingers or recover an occluded background. Moving material is drawn ahead of static material. Limbs can collide and edits can leave the canvas.

For a verb change, [transfer](transfer.py) tries original and mirrored poses from the requested role library, excluding the actor and object source photographs. It ranks by torso-relative angles, proportions and visibility, then limits movement and rejects some new crossings or folds. It can abstain and keep the pose. The [placement rules](../actions/context.py) still recompute the ball location. In this example, donor 555564 changes the legs slightly and the ball lands by the knee. The hand-built kick visibly extends the leg but stretches the hip and leaves the other foot off the ground. There is no learned, general-purpose kick direction.

## Connectivity stress test

[Audit](audit.py) the 143 training templates. Of 572 possible arm and leg chains, 378 had three visible landmarks. Of those, 377 had both projected lengths at least four pixels, at least eight owned pixels on each link and a connected source. Each trial turned one shoulder, elbow, hip or knee ±45°. A pass requires a single 8-connected component with alpha at least 128 within two native pixels of all three target points. Rigid rotation and the blended renderer passed the same **1,482 of 1,508** trials and failed the same 26. All 143 zero edits preserved native RGBA bytes. Maximum length drift was below 3 × 10⁻¹⁴ pixels.

There is no connectivity gain from blending in this test. A torso or another limb can provide a connecting path even if the intended joint looks wrong. This diagnostic says nothing about action recognition, image quality or held-out benchmark scores. The existing benchmark model is unchanged.

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s articulation
python -m articulation.audit
python -m articulation.demo
```

Open `cache/articulation/inspector.html` for 121 precomputed manual combinations plus ball-only and automatic edits. Each view exports the program for the full 1,024-pixel render. The viewer uses compressed 600-pixel previews. The same command writes `comparison.png` and `programs.json` in that folder. Photo-derived previews stay local. The actor comes from COCO training photo 191093 and the ball from 499168.
