---
name: latent-reconstruction
description: Reconstruct a still reference as an editable, full-frame scene JSON in Heuristic Image Generation using the sleeping tabby workflow. Use for cat-style inverse rendering, named parts and materials, manual latent construction, marking and lighting fits, spatial edits, and independent replay through the 64 by 64 token decoder.
---

# Reconstruct a full view as a structural latent

Use the reference as evidence for an editable scene. Preserve its framing, relative sizes, occlusions, lighting and contacts. Deliver a scene that can be changed and decoded after the source is removed. A successful same-view match alone says little about whether a part is reusable.

## Get oriented

Work from the repository root. Read `AGENTS.md`, `latent_programs/SCENE_FORMAT.md` and [the worked examples](references/worked-examples.md). Use Python with NumPy, Pillow, SciPy and OpenCV. No GPU, network access or gradient descent is required. The fixed decoder needs `latent_programs/run/book.npy`.

```sh
export OPENBLAS_NUM_THREADS=1
tool=.agents/skills/latent-reconstruction/scripts/reconstruct.py
```

Use a fresh output directory for each run. Keep diagnostic photos and temporary results outside version control. Resolve a relative input path from the directory where the command is launched.

## Reproduce the sleeping cat

- Run `python3 "$tool" replay --out /tmp/tabby-replay` for a source-free verification using the published structural scene.
- Run `python3 "$tool" cat --out /tmp/tabby-refit` for the actual fit. The default source is `latent_programs/cache/one_to_one/check.jpg`. To use a separately supplied copy, add `--source /path/to/original.jpg`. The original fitter verifies the embedded JPEG digest. A PNG preview or screenshot changes the fit. If the JPEG is absent, run the source-free check and identify which result still needs the original.
- Both commands use an isolated output tree. Inspect `run/tabby/{scene.json,tokens.json,tabby.png,report.json}` under the selected output. Check the head, body and tail edits and the no-grain and no-mark controls there. The cat command checks the fitted scene byte for byte. Both compare decoded pixels with the published cat and run the original edit checks.

## Reconstruct another image

1. **Prepare the complete view.** Run `python3 "$tool" prepare --source photo.jpg --out /tmp/view`. Inspect `reference.png` and `bounds.json`. The guide is 512 square. Divide positions and widths by two to author in 256-unit coordinates. Keep all four edges. Neutral padding accounts for non-square references. A zoom can help inspect a detail, but keep its position in the original coordinate system.
2. **Write an initial geometry program.** Start with a full-canvas ground and the large background surfaces. Place the main silhouette using landmarks such as the head center, support line and contact points. Name groups by the part a person should be able to move. Put each child on the group it should follow and choose the pivot at the joint. Declare a unique depth for every surface. Use one photo-wide description with common visibility. The example `latent_programs/run/inverse_probe/shore/geometry.json` is a compact guide. Surface tones can be omitted during fitting. Supply tones for surfaces that are entirely hidden.
3. **Test the coarse geometry first.** Fit and decode a version with the main masses and no details. Compare the outline, proportions, negative space and foreground ordering with the complete reference. Fix geometry before spending parameters on shading. Automatic region extraction via `python3 -m inverse_probe.frames` from `latent_programs/` with an input file and `--output draft.json` can seed this step. Inspect it critically. A cluster of colors is only a candidate part.
4. **Refine one feature at a time.** Save each geometry revision separately. Add supports, face landmarks, boundaries and cast shadows where their absence causes a visible mismatch. Give a surface `rounded: true` for curvature and named elliptical `light` terms for diffuse accents. Use `shadow_from` for a contact that must follow a group. Use a shared `stripes` pattern if stripes are the desired property. Reserve individual `marks` for distinctive paths. Add grain last.
5. **Fit without baking in the reference.** For a mark, encode `[width, x0, y0, x1, y1, ...]` in the original rest frame. An optional surface `polarity` map assigns a mark −1 for a dark ridge or +1 for a light ridge. The fitter searches up to 3.5 units on either side of each guide with a smoothness cost. Unlisted paths stay fixed. Use identity transforms for guided fitting. Apply pose changes afterwards. Avoid shading names reserved by the renderer, including `base`, `down`, `across` and `contact`.
6. **Compare revisions.** Run the fit command below, first without a patch if needed. Inspect `direct.png`, `decoded.png`, `error_x3.png`, `no_grain.png` and `no_marks.png`. The no-marks control also disables grain. Compare it with no-grain to isolate marks. Direct errors implicate the structural fit. Additional decoded errors expose codec loss. Check small identity-bearing features separately from full-frame RGB error. Retain a simpler description when a more detailed one has no useful effect.

```sh
python3 "$tool" fit --source photo.jpg --geometry geometry.json \
  --patch edit.patch.json --out /tmp/reconstruction-v1
```

## Verify and deliver

Use an edit that tests an intended relationship. Move the parent and inspect its children. Verify a separate sibling stays fixed. Recolor one surface and check the silhouette. Count changes beyond the union of old and new footprints, allowing the affected 4 × 4 codec blocks and an explicitly modeled cast shadow. The generic command checks that an edit is visible. It cannot determine whether the right children moved. Inspect those relationships or write assertions like `latent_programs/tabby/check.py`.

The fitter saves `scene.json` and reads it back before compiling. The only decoder input is `tokens.json` plus the fixed book. Confirm independent replay, including when a token file is moved to another directory.

```sh
cd latent_programs
python3 -m one_to_one.replay /tmp/reconstruction-v1/tokens.json /tmp/replayed.png
```

Return the editable geometry, fitted scene, token grid, decoded view, at least one patch and its render, and concise findings. Distinguish supplied structure, estimated parameters, code shared across scenes and remaining failure cases. Count all per-scene parameters. A reference photo, pixel residual, pasted crop or cached image must never be required by the renderer. Preserve the original benchmark and its split.
