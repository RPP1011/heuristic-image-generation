"""Local exposure matching and a short, directionless ground shadow.

Assumes the bottom of the matte is a support surface. No light direction,
depth, or object category is inferred. Disable both effects for floating
objects or ordinary alpha compositing with amount=0.
"""

import numpy as np
from PIL import Image, ImageChops
from scipy.ndimage import gaussian_filter1d


def _contact(alpha, xs, ys):
    """Estimate a narrow contact and a softer penumbra from column bases."""
    h, w = alpha.shape
    solid = alpha >= max(1, 0.45 * alpha.max())
    valid = solid.any(axis=0)
    base = h - 1 - solid[::-1].argmax(axis=0)
    # Ignore an isolated trailing pixel when establishing ground level.
    ground = np.percentile(base[valid], 99)
    size = min(w, h)
    depth = np.maximum(0, ground - base)
    weight = valid * np.exp(-((depth / max(1, h * 0.065)) ** 2))
    weight *= alpha[base, np.arange(w)] / 255

    shade = np.zeros((len(ys), len(xs)), dtype=np.float32)
    pad = max(0, -xs[0], xs[-1] + 1 - w)
    # Smooth both contact strength and height so transparent gaps between
    # legs receive no invented high contact point.
    moments = np.pad(np.stack((weight, weight * base)), ((0, 0), (pad, pad)))
    for spread, height, strength in ((0.018, 0.009, 0.35), (0.075, 0.028, 0.17)):
        sigma = max(1.0, spread * w)
        filtered = gaussian_filter1d(moments, sigma, mode="constant", truncate=3)
        coverage, height_sum = filtered[:, xs + pad]
        center = height_sum / np.maximum(coverage, 1e-8)
        dy = (ys[:, None] - center - 0.75) / max(1, height * size)
        shade += strength * coverage * np.exp(-0.5 * dy**2)
    return shade, float(ground)


def composite(background, patch, xy, amount=1.0):
    """Paste a scaled RGBA patch onto an RGB canvas and return (RGB, trace).

    Amount in [0, 1] controls the lighting effects, never the object opacity.
    support_box is the tight half-open box of RGB differences from background.
    """
    amount = float(amount)
    if not 0 <= amount <= 1:
        raise ValueError("amount must be in [0, 1]")
    out = background.convert("RGB")
    trace = {
        "support_box": [0, 0, 0, 0],
        "amount": amount,
        "gain": 1.0,
        "ground_y": None,
        "shadow_peak": 0.0,
    }
    bounds = patch.getchannel("A").getbbox()
    if bounds is None:
        return out, trace
    patch = patch.crop(bounds)
    x, y = int(xy[0]) + bounds[0], int(xy[1]) + bounds[1]
    w, h = patch.size
    visible = max(0, x), max(0, y), min(out.width, x + w), min(out.height, y + h)
    left, top, right, bottom = visible
    if left >= right or top >= bottom:
        return out, trace
    mask = patch.getchannel("A")
    if not mask.crop((left - x, top - y, right - x, bottom - y)).getbbox():
        return out, trace

    # Read and write only the clipped neighborhood of the subject.
    padx = int(3 * max(1.0, 0.075 * w) + 0.5)
    pady = int(4 * max(1.0, 0.028 * min(w, h)) + 1)
    x0, y0 = max(0, x - padx), top
    x1, y1 = min(out.width, x + w + padx), min(out.height, y + h + pady)
    region = out.crop((x0, y0, x1, y1))
    layer = region.copy()
    if amount:
        alpha = np.asarray(mask)
        # Use a common RGB multiplier to preserve hue. Protect highlights
        # by limiting the per-pixel gain to the remaining channel headroom.
        scene = np.median(np.asarray(out.crop(visible).convert("L")))
        source = np.average(np.asarray(patch.convert("L")), weights=alpha.astype(float))
        gain = 1 + amount * float(np.clip((scene - source) / 700, -0.13, 0.13))
        rgb = np.asarray(patch.convert("RGB"), dtype=np.float32)
        rgb *= np.minimum(gain, 255 / np.maximum(1, rgb.max(axis=2, keepdims=True)))
        patch = Image.fromarray(np.rint(rgb).astype(np.uint8))

        # Locate contacts before clipping to the canvas. An overhanging
        # foot should never land on an artificial image boundary.
        shade, ground = _contact(
            alpha, np.arange(x0 - x, x1 - x), np.arange(y0 - y, y1 - y)
        )
        shade *= amount
        pixels = np.asarray(region) * (1 - shade[..., None])
        layer = Image.fromarray(np.rint(pixels).astype(np.uint8))
        trace.update(gain=gain, ground_y=y + ground, shadow_peak=float(shade.max()))
    layer.paste(patch, (x - x0, y - y0), mask)
    changed = ImageChops.difference(layer, region).getbbox()
    if changed:
        a, b, c, d = changed
        trace["support_box"] = [a + x0, b + y0, c + x0, d + y0]
        out.paste(layer, (x0, y0))
    return out, trace
