# One tabby, one token grid

This is an inverse test on the sleeping tabby in [DreamLite2, Figure 3,
row 6, rightmost column](https://arxiv.org/pdf/2612.12225#page=7).
The image is supplied to the inverse test. There is no prompt, object
recognizer, training, compositing, or change to the decoder. The recovered
state does not demonstrate text-to-image generation.

## Replay without the photograph

From the extracted package or the repository's latent_programs directory,
with NumPy and Pillow installed, run

```sh
python3 -m one_to_one.replay
```

This reads run/one_to_one/state.json and run/book.npy and writes replay.png.
No access to the paper, cache, or target is needed. The SHA-256 of the decoded
row-major RGB bytes is
`c3bd8cba1d694e591d0c0b0da9dda07c1a8141fd9b14bc2b6517edd2e91f8d6f`.
To read your own file, pass two positional arguments for input JSON and output PNG.

## Reading the state

The only key is tokens. The 64 rows have 64 cells each.
Cell tokens[y][x] describes the 4 by 4 block starting at pixel (4x, 4y)
in the 256 by 256 image. Indices start at zero. Each cell holds
five integers in order.

| Index | Meaning | Range |
|---|---|---|
| 0–2 | Red, green and blue base values | 0–31 |
| 3 | Pattern in the shared book | 0–255 |
| 4 | Index in the shared gain table | 0–15 |

For example, tokens[42][48] is [15,12,10,201,11]. Index 11 gives a gain
of 42. For each pixel the decoder multiplies its channel base by 255/31,
adds the pattern value times the gain to each channel, clips to [0,255]
and rounds. The state contains no explicit objects, parts, depth or
lighting. A cell describes local appearance. The patterns and gain table
are fixed for the whole model.

## Refit only if needed

Install PyMuPDF in addition to NumPy and Pillow. Put the paper at
cache/discovery/dreamlite.pdf, then run `python3 -m one_to_one.inverse`.
The embedded 545-square JPEG is verified by hash and reduced once to the
decoder's native size with Lanczos. For every cell the search enumerates all
256 patterns and 16 gains, minimizing over the 32 legal levels per channel.
For fixed pattern and gain these channel choices are independent. Cells
are independent too. Thus the solution minimizes squared RGB error under
the existing decoder, including its rounding and saturation. It need not
be unique. The solver checks every cell against the actual decoded pixels.

The ordinary image encoder reaches 31.46 dB PSNR. Exhaustive search
improves 926 of 4,096 cells and reaches 31.48 dB with mean absolute error
4.61 out of 255 per channel. Fine fur and foliage remain visibly softer.
This is a single reference reconstruction. No Runpod charge was incurred.
