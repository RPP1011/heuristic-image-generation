# What can a structural scene render?

The planner can emit the JSON latent directly. The image encoder should infer the same structure from an observation. Surface visibility and material evaluation produce a direct RGB render. The optional block codec maps that field to integer tokens and back. The frozen photo encoder chooses a single class from airplane, bird, clock, giraffe, laptop and pizza. The planner, that classifier and the separate 64-subject sketch experiment currently have different inventories.

## Teal blouse

The caption was “A woman wearing a teal blouse against a plain teal background, looking at the camera with a gentle smile.” The reference is the 244 × 356 panel embedded in [DreamLite2 v3](https://arxiv.org/pdf/2612.12225v3#page=5), figure 2a, PDF object 1121. It is a generated image. The portrait in portrait.py is a new manual construction using the same scene schema. It uses visual alignment, color probes and comparisons against the reference during authoring. It needs no image during generation, no parameter optimizer and no new decoder weights. Neither reference pixels nor a residual image are in the manual scene.

The first two images in comparison.png show the earlier six-example transfer planner and the previous manual construction. Only the revised portrait was deliberately matched to this exact composition. Pixel error here measures same-view reconstruction. It cannot measure prompt quality, identity, realism or the ability to learn new subjects.

| RGB error against the paper, 0–255 RMSE | Full 244 × 356 | Face | Fixed decoder viewport |
| --- | ---: | ---: | ---: |
| Earlier manual, decoded | 51.89 | 77.86 | 51.27 |
| Revised, direct | 11.82 | 13.49 | 11.15 |
| Revised, decoded | 11.80 | 13.56 | 11.27 |
| Paper pixels through standard codec | 4.14 | 5.38 | 4.58 |
| Best attainable block reconstruction | 4.09 | 5.35 | 4.53 |

At native resolution the scene and its decoded version differ by 4.62 RMSE. Their errors relative to the reference are correlated, so the table cannot assign percentages of perceived realism to the two stages. Quantization can smooth a misaligned edge by accident. The skin, gaze, jaw, hair and fabric are already imperfect in the direct scene. The decoded eyes and lips lose further local definition. The renderer may impose other limits, but the pixel control bypasses it and tests only the block codec.

The native path samples a square field at 356, takes its central 244 columns and quantizes 8-bit RGB in 89 × 61 blocks. The fixed path uses the original 64 × 64 grid and the 256 × 256 decoder. The control edge-pads the reference horizontally by 56 pixels on each side before area reduction. Metrics cover columns [40,216) of the fixed image. Face rectangles are specified in metrics.json. Every panel of the comparison sheets is at its measured size except the explicitly doubled view in faces.png.

Each 4 × 4 block shares one of 256 patterns at one of 16 gains. For each pair, ceiling.py tries all 32 base levels independently for each channel after decoder clipping and rounding. It selects the minimum summed squared error over shared pairs. This yields the exact minimum for this book, alignment, resolution and squared error objective. Only files in the control folders use reference-derived portrait tokens.

The new scene has 11 groups, 25 surfaces, 461 curve marks and 236 local light terms. The readable JSON occupies 222,690 bytes. Most of the detail is specific to this woman. A single blouse base-tone edit changed 18,256 pixels, all confined to the touched codec blocks. A dense hand-authored portrait demonstrates capacity, with no evidence of automatic generalization.

## Two red pandas

[DreamLite2 v3](https://arxiv.org/pdf/2612.12225v3), figure 3, row 7, object 1181, 545 × 545. The direct codec preserves the animals. The unmodified six-way photo encoder chooses a clock. Its score of 0.346 is a ranking score. Its JSON is in red-pandas/encoder. The baseline clock can have lower RGB error than an illustrated scene of the right subject.

The separate guided test uses one manually supplied head at (190,210), one requested repeat, and a scene-specific guide for the bodies, paws, branch and forest. The search only sees the first head program fitted to the observation and the complete RGB frame. It compares masked normalized correlations of that structural head over 13 scales in two orientations, suppressing centers within one template width of the seed. The winning second center is (324,246), with scale 1.05 and horizontal reflection. A local contrast search adjusts both noses and the eye positions. The full-frame fit estimates the tone terms, with robust estimates for small dark features. Both heads expand from one geometry definition in pandas.py. The exported JSON contains the expanded parameters for each instance. No subject images enter replay.

The score was 0.773 versus 0.495–0.646 for seven other panels. It is one within-image reuse demonstration, with a forced second match and no calibrated rejection threshold. This is insufficient to identify unseen pandas across photos. The new path leaves the production classifier unchanged. The guided illustration still loses fur, paw anatomy and forest detail. The reported edit rotates the right head only. Rendered pixels may change within its old or new 4 × 4 blocks.

## Replay

In the supplied ZIP, work in latent_programs. The commands below assume Python 3.12 with NumPy, Pillow, SciPy and OpenCV. PyMuPDF is required only for the optional PDF control. To read the existing scene and tokens independently, run

```sh
export OPENBLAS_NUM_THREADS=1
python3 -B -m unittest teal_study.test_study
python3 -B -m tabby.program ../results/scene.json /tmp/teal.png
python3 -B -m one_to_one.replay ../results/tokens.json /tmp/strict.png
python3 -B -m dream_manual.grids ../results/matched.tokens.json /tmp/matched.png
python3 -B -m tabby.program ../results/red-pandas/guided/scene.json /tmp/pandas.png
python3 -B -m tabby.program ../results/red-pandas/guided/scene.json /tmp/turned.png --patch ../results/red-pandas/guided/edit.patch.json
```

To regenerate the manual portrait, controls, and separate guided panda study, run

```sh
python3 -B -m teal_study.study /tmp/teal-repro
python3 -B -m teal_study.study /tmp/teal-repro --compare ../results/control-matched/reference.png ../results/previous.scene.json ../results/planner.scene.json
python3 -B -m teal_study.diagnose /tmp/panda-repro ../results/red-pandas/reference.png ../results/red-pandas/prior.png
python3 -B -m teal_study.pandas /tmp/panda-repro
python3 -B -m teal_study.check_search /tmp/panda-repro /path/to/dreamlite-v3.pdf
```

The separate masked-stroke trial and score table are in scene_denoise and run/scene_denoise. It tests the estimate of one omitted sketch stroke on existing Quick, Draw! data. It does not train a diffusion network or evaluate text-to-image generation.
