# What made the cat reconstruction work

## The original run

The target was the embedded JPEG of the sleeping cat in DreamLite2, Figure 3, row six, last column. The SHA-256 of the original image is `127ccaca24cba38e2b21dd8b0ee6cb60cc563482a6bf86c333ff01ac269f69a3`. The source is used for refitting only.

1. Read `latent_programs/tabby/geometry.json`. The scene was laid out by hand, including the fitted sill profile. The room, window, seat and garden form the setting. The cat carries the tail, legs, haunch and head. The head in turn carries the ears, eyes and muzzle. The program records joint pivots and occlusion depths.
2. Read `tabby/refine.py` under `latent_programs/`. The original run chose which guides to move from cat-specific mark names. It sampled 29 offsets along each normal, scored center-versus-flank contrast and used dynamic programming to keep the path smooth. It also adjusted grain and added localized leaf highlights.
3. Read `tabby/fit.py`. Visible samples alone constrain each surface. Solve the local tone model by regularized least squares and round the coefficients. The published fitter adds hand-chosen contrast and highlight gains for this view. The generic skill reuses the same spatial features, regularization scales and path follower. It takes explicit polarities and omits cat-specific gain rules.
4. Read `tabby/program.py`. It resolves integer ownership at 512 × 512, evaluates the winning material in its local coordinates and reduces to 256 × 256 before compiling. The structural scene is 52,585 bytes, with 17 groups, 31 surfaces and 234 markings. Its SHA-256 is `5bd7fd322bc02fab2e67c19c61062f6b405e4cd20f3731f860e46923e7c95663`. A token grid contains 64 × 64 cells of five integers, specifying RGB5, a pattern ID and a gain ID.
5. Compare `run/tabby/report.json`. The full decoded view has RGB MAE 13.04 on a 0–255 scale. Disabling grain gives 12.52. Removing both grain and marks gives 15.49. Grain was a visual choice. The head edit changes 3,794 pixels while preserving the sampled tail. Translation preserves all 10,640 checked interior pixels. The tail edit has zero changes outside its codec blocks. These are exact regression checks for this fixture.

## A second reference with different geometry

The worked example uses COCO train2017 000000040971.jpg. The entire 640 × 480 view fits inside `[0, 32, 256, 224]`. The manually supplied geometry contains a breaker, wet sand, bird body, legs, foot, wing, head, bill and eye. The camera and shore stay fixed when the head turns. The archive can replay the fitted scene without the JPEG.

```sh
tool=.agents/skills/latent-reconstruction/scripts/reconstruct.py
study=latent_programs/run/inverse_probe/shore
python3 "$tool" fit --source /path/to/000000040971.jpg \
  --geometry "$study/geometry.json" --patch "$study/edit.patch.json" \
  --out /tmp/shore-refit
cd latent_programs
python3 -m tabby.program run/inverse_probe/shore/scene.json /tmp/shore-replay.png
```

In the guide below the path lies on the head surface. It follows a light brow. The mark width and points use the same units as the outline.

```json
{
  "marks": {"brow": [0.75, 130, 100.5, 134, 98, 138, 98, 141.5, 100.5]},
  "polarity": {"brow": 1}
}
```

This is a one-view inverse fit. A turning head can reveal surfaces that were unobserved. Thin features can disappear in the token grid. A small overall error can coexist with a weak eye or missing bill. Inspect those details and check the edit locally.
