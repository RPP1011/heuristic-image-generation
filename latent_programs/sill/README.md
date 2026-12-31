# Can we recover one feature and keep it fixed?

[Open the local viewer](../run/sill/inspect.html) · [Editable state](../run/sill/shade.json) · [First test](PROTOCOL.md) · [Shadow test](SHADE.md)

This development study uses the illuminated sill in the [DreamLite2 tabby](../one_to_one/README.md),
Figure 3, row 6, last column. The reference is the full published image
reduced once to 256 square. Only one edge is modeled. The choice of region,
the family of profiles, the names of the stops and the attachment of the
shadow to the top and lip were supplied. The positions, slope, colors,
width change and shadow parameters are estimated from RGB. No category
specific renderer, background image or stored residual is used.

## Read or edit the state

- The parent axis passes through (152, 117.54). It descends 0.2246 pixels
  per pixel to the right. The section widens by 14% over 96 horizontal
  pixels. Move its center to move the stops and attached shadow together.
- A cross section has six stops in order. Offsets are vertical pixels
  relative to the parent at its center. Colors are sample values in
  RGB units at the center. Each rgb_change is the change over 96 horizontal
  pixels. A continuous piecewise linear model interpolates these values.
- The shadow extends from 42 to 108 pixels right of the parent center.
  Its strength ramps over 16 pixels at each end, reaching a 62-level
  reduction on the top and lip. Removing shade gives the previous stage.
  This is a fitted brightness change. No occluder or light path was inferred.

The compiler projects this one field into 4,096 shared token cells and
passes them to the unchanged decoder. Values outside the measured edge
continue the endpoint colors and have no scene interpretation. The viewer
shows matching crops and optionally restricts both to the scoring band.
Its left image is only used for comparison and scoring.

## Checks after decoding

On the 24 omitted columns, measured within a 21-pixel band around the
same fixed line, mean absolute errors were as follows.

| Stage | Channel levels out of 255 | Edge position in pixels |
|---|---:|---:|
| Horizontal step | 40.77 | 1.38 |
| Fitted slope | 38.44 | 0.29 |
| Recess and sunlit strip | 8.01 | 0.29 |
| Taper and color drift | 7.60 | 0.29 |
| Local shadow | 7.60 | 0.29 |
| Inverse fitted to every pixel, for scale only | 5.35 | 0.13 |

The slope helps position far more than appearance. Adding the transverse
profile makes the largest difference. The fourth stage **increased**
color error on the separate right extension from 28.78 to 30.00. After
inspecting this failure, we fitted a local light change on either side of
another gap. Its error fell from 36.69 to 20.96 inside that 16-column gap.
Position error there fell from 1.63 to 1.50 pixels. Every pixel left of
column 192 remained identical. The shadow remains imperfect, especially
by the vertical frame.

Raising the center coordinate by 8 pixels translated the entire section
by 8 pixels on overlapping rows. Dimming two stops in stage four
changed 3,115 pixels on the full test canvas, including 820 outside
their direct footprint but within touched 4 by 4 cells. No other cells
changed. Subcell independence is limited by this codebook.

This tests interpolation and locality within one inspected image.
The two strips were excluded from fitting. They are not independent
scenes. Neither object discovery nor generalization follows from this.
All results use local CPU inference with zero Runpod expense.

## Reproduce

Use the extracted folder or the repository's latent_programs directory.
For replay install NumPy and Pillow. Only the program, decoder, compiler
and run/book.npy are needed. The standalone HTML works offline.

```sh
python3 -m sill.program run/sill/shade.json replay.png
```

To refit, install SciPy. The archive includes the evaluation reference.
In the repository, if it is missing, regenerate it using one_to_one.inverse
as described in that study. Optional browser checks need Playwright
and Chromium at /usr/bin/chromium.

```sh
python3 -m sill.assess
python3 -m sill.shade
python3 -m sill.view
python3 -m unittest sill.test_section
```

[scores.json](../run/sill/scores.json) and [shade-scores.json](../run/sill/shade-scores.json)
retain the training columns, interpolation, extrapolation and edit results.
