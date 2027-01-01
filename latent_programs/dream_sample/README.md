# Six DreamLite2 prompts rendered with Postcard

The source for the prompts is [DreamLite2, v3](https://arxiv.org/pdf/2612.12225v3), figures 1, 2a, 3, 8a and 11. The pool in `prompts.json` contains 14 complete text-to-image prompts. I excluded editing instructions and truncated prompts and normalized line breaks. The selection in `selected.json` uses Python's `random.Random(261212225).sample(range(14), 6)` in draw order. Scene seed 2024 stays fixed for all six.

## What the results show

The project's browser planner rejected prompts 1–5. For the sixth it produced a mug without the requested inscription. See `baseline/results.json` and `baseline/6.png`.

After the draw I wrote four sets of scene rules for portraits, pottery, the cat at the window and the glacial lake. They read a limited set of attributes from each prompt and supply the composition, materials and geometry. The results show what these authored scenes can express with the existing renderer. They do not measure generalization to unseen prompts. The style is illustrated throughout, even when the prompt calls for photorealism. No DreamLite2 model or reference image enters the rendering pipeline.

Each numbered folder contains the original prompt and parsed attributes in `plan.json` and the editable geometry in `scene.json`. Two rendering paths start from that same scene.

- `field-1024.png` samples the scene directly at 1024 × 1024. These are the images in `sample.jpg`.
- `tokens.json` stores a 64 × 64 × 5 grid compiled from the scene. The original decoder uses that grid and the shared codebook to generate `decoded.png` at 256 × 256. See `decoder.png` for all six.

For the landscape, `4/panorama.png` also shows a 2048 × 1024 viewport taken from the JavaScript renderer's 2048-square render. The square version keeps the entire composition.

## Replay

Run from `latent_programs` in the repository or the extracted archive. This run used Python 3.12 with NumPy, SciPy, OpenCV and Pillow. The sheet also uses Node.js 24 and system DejaVu Sans regular and bold fonts.

```sh
python3 -m dream_sample.generate ../reproduction
python3 -m dream_sample.sheet ../reproduction
```

The second command runs the original browser planner, renders the wide lake, verifies the saved scene, tokens and decoded pixels for each prompt, and builds both sheets. To recompile just the saved cat in the archive, run the following from the same directory.

```sh
python3 -m tabby.program ../3/scene.json ../cat.png --tokens ../cat-tokens.json
```

The bundled Open Sans fonts have their license and attribution in `latent_programs/tabby/fonts`.
