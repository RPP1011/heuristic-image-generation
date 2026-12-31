# Which image errors come from the decoder?

**The same latent program produces substantially different images under different rendering rules.** On eight calibrated household objects, changing the renderer increased average silhouette overlap from .840 to .896 and visible part recolor overlap from .621 to .673 compared with our previous depth-weighted method. The number of excess pixels increased. Keep the new rule available as an option.

[Protocol and frozen file hashes](PROTOCOL.md) · [Per-view scores](../run/stills_surface.json) · [Shared renderer](surface.py) · [Real-photo comparison](REAL.md) · [Studio generator](studio.py)

![Error by object and renderer](results.png)

The [unseen-object follow-up](../assembly/README.md) freezes this renderer and learns a quantized shape vocabulary across 2,048 identities. It includes a reference-free sampler and an edit replay tool.

## Why isolate rendering?

A wrong pose, a wrong set of points attached to a part and a poor projection of a correctly posed surface can look similar. Holding the first two fixed lets us measure the last. None of the improvements here count as new discoveries of entities, semantics or structure. The model still needs an object-specific calibration. A meaningful test of a reusable part would withhold the target part's own observations, hold the decoder fixed and measure how well a program learned from other identities predicts its shape, attachments and appearance across views.

## What changed

Reuse [the earlier joint fits](../joints/README.md) unchanged. Read the 12 rest RGB and depth views, check the sample fingerprint, apply the full fitted transform and round to the same 8-bit positions and RGB5 colors as the earlier methods. Each of up to 16,384 samples also has a source sector and part membership. Render four different test cameras at the second position. Depth at both positions was available for the original fit. No target images, reference meshes or foreground masks enter the render.

The [surface rule](surface.py) projects into a 256 × 256 grid. At each occupied location, use the nearest point's part and discount other samples with greater depth or a less similar camera. Allow limited expansion on sparse surfaces. Bridge a gap when opposite sides support it along a horizontal, vertical or diagonal line. For the gated version the support samples must also agree with the nearest part and lie within .09 scene radii of its depth. Close enclosed holes of up to 192 grid cells. The hole closure can fill actual openings. Interpolate color with depth-weighted Gaussian filtering and average down to 128 × 128. The support decision is independent of color. Neighbor colors can still bleed across a boundary.

## Evaluation

Development used the laptop and drawer. The other eight objects were excluded from tuning this rule and appeared in earlier studies. Each contributes four camera views. All methods use the same positions, controls, colors and cameras. The first two methods are earlier renderers. The next three isolate different coverage rules using the new color calculation. The ungated comparison removes both the part and depth tests for bridging.

| Method | Area error ↓ | Foreground RGB ↓ | SSIM ↑ | Silhouette IoU ↑ | Recolor IoU ↑ | Missing pixels ↓ | Excess pixels ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Soft | 60.12 | 21.09 | .798 | .809 | .592 | 16.5 | 525.6 |
| Depth-weighted | 41.10 | 33.85 | .823 | .840 | .621 | 429.1 | 92.3 |
| Narrow | 37.42 | 23.14 | .838 | .877 | .669 | 137.8 | 207.9 |
| Wide | 51.28 | 18.81 | .800 | .818 | .625 | 18.3 | 490.4 |
| Ungated | 37.50 | 18.88 | .859 | .885 | .660 | 20.5 | 273.5 |
| Surface | **34.64** | 19.00 | **.866** | **.896** | **.673** | 22.9 | 234.8 |

Area error sums absolute RGB channel differences over the full frame, then divides by three times the reference foreground area. This counts errors on both sides of the boundary. Foreground RGB scores only the reference object. SSIM uses the full frame with a uniform background. For the edit, paint the inferred moving part pink. Count a change of at least 32 in any channel. Compare against the visible moving surface determined by the two evaluation meshes and reference alpha. This measures the footprint of an edit, not how natural its color looks.

- **Optional use passed.** Area error fell on eight objects versus soft and six versus depth-weighted. The paired 95% intervals for improvement were 14.45 to 37.89 and −0.84 to 12.71 respectively. The second interval includes zero, so the stricter replacement gate failed.
- **The part and depth checks helped together.** Relative to ungated, area error fell by 2.86 and recolor IoU rose by .013, both improving on every object. This test does not separate their individual contributions.
- **Some errors moved elsewhere.** False recolor pixels increased from 88.5 to 163.0 per view relative to depth weighting. The chair had fewer holes but worse area error, 54.25 versus 52.46. The knife's incorrect slide persisted, with recolor IoU only .033. A different projection cannot fix that motion.
- **Real photographs remain difficult.** The independent [uCO3D test](REAL.md) changed the RGB stereo reconstruction while keeping rendering fixed. Whole-image error moved from 24.05 to 23.89. All paired intervals included zero. The household result does not establish comparable gains on real images.

## Reproduce

From `latent_programs`, use the Python 3.12 [joint setup](../joints/README.md#replay-and-inspect) and [additional evaluation meshes](../joints/PHOTO.md). The comparison sheet needs DejaVu Sans. Use the [separate stereo instructions](REAL.md) for uCO3D.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest stills.test_surface
python -m stills.eval --confirm
python -m stills.board
```

The sheet at `cache/stills/comparison.png` shows the first test camera for every evaluation identity. Each row uses the same crop and scale across methods. The script also writes `stills/results.png`.

### Offline still studio

After the [robot calibration through the probe capture](../transfer_pose/README.md#reproduce), run `python -m stills.studio`. Open `cache/stills/studio.html` offline, choose a model, then edit joint bytes, color, camera or gap filling. Save a PNG or expand **Inspect this render** to save and reload JSON. The optional `python -m stills.check_studio` uses Chromium and Playwright.

The studio contains 18 separate calibrated point models and their transforms. The names are for display. It stores signed 16-bit rest coordinates relative to the scene frame, then quantizes coordinates after posing. Its interactive 256 × 256 JavaScript preview uses one front point per grid cell, a simplified opposing-support rule and a different framing camera. Research scores above are from the Python renderer only. Source images, meshes, compiled models and rendered examples stay in the local cache. The Git repository contains code, input program references, measurements and the numerical chart.

The earlier per-object fits ran on Runpod. These experiments reused their weights, with local CPU evaluation and **$0 additional Runpod cost**.
