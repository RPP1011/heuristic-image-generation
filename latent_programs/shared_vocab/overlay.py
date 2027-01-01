"""Source evidence chart for inspection only. Never called by the renderer."""

from PIL import Image, ImageDraw, ImageFont

from .observe import read_image
from .residual import verify_photo


def font(size, bold=False):
    try:
        return ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
    except OSError:
        return ImageFont.load_default()


def chart(source, photo, title="Input evidence"):
    rgb = read_image(photo)
    verify_photo(rgb, source)
    # Only omit the old exporter's constant padding. Map original pixel edges
    # to this diagnostic display. Never crop individual detections.
    x, y, r, b = source["content_box"]
    ratio = 384 / max(r - x, b - y)
    w, h = round((r - x) * ratio), round((b - y) * ratio)
    frame = Image.fromarray(rgb[y:b, x:r]).resize(
        (max(1, w), max(1, h)), Image.Resampling.BICUBIC
    )
    left, top = (416 - w) // 2, 48
    entities = source["entities"]
    out = Image.new("RGB", (416, top + h + 22 + max(1, len(entities)) * 34), "#ffffff")
    out.paste(frame, (left, top))
    draw = ImageDraw.Draw(out)
    ink = "#132738"
    draw.text((16, 13), title, fill=ink, font=font(18, True))
    colors = ["#53e8f7", "#ffcd49", "#f88cce", "#aafa88", "#aca8ff", "#ff9371"]
    areas = []
    for i, row in enumerate(entities):
        evidence = row["evidence"]
        color = colors[i % len(colors)]
        boxes = [evidence["box"]] if "box" in evidence else evidence["segments"]
        for a, c, d, f in boxes:
            bounds = (
                left + (a - x) * w / (r - x),
                top + (c - y) * h / (b - y),
                left + (d - x) * w / (r - x),
                top + (f - y) * h / (b - y),
            )
            if "box" in evidence:
                l, t, u, v = bounds
                path = [(l, t), (u, t), (u, v), (l, v), (l, t)]
            else:
                path = bounds
            draw.line(path, fill=ink, width=5)
            draw.line(path, fill=color, width=3)
        # Prefer the outside of the first box or line. Offset crowded labels.
        a, c = boxes[0][:2]
        cx = left + (a - x) * w / (r - x)
        cy = top + (c - y) * h / (b - y)
        px = max(left + 13, cx - 11)
        py = max(top + 12, min(cy - 9, top + h - 12))
        while any(abs(px - u) < 22 and abs(py - v) < 22 for u, v in areas):
            px += 22
        areas.append((px, py))
        key = top + h + 25 + i * 34
        for u, v in [(px, py), (28, key)]:
            draw.ellipse(
                (u - 11, v - 11, u + 11, v + 11), fill=color, outline=ink, width=2
            )
            draw.text((u, v), str(i + 1), anchor="mm", fill=ink, font=font(13, True))
        name = row["name"]
        origin = {
            "assigned": "reviewed",
            "catalog": "catalog match",
            "geometry": "geometry only",
        }[row["source"]]
        if evidence.get("unverified"):
            origin = "unverified"
        if evidence.get("matched_part"):
            origin += " via " + evidence["matched_part"].replace("_", " ")
        draw.text((48, key - 1), name, anchor="lm", fill=ink, font=font(15, True))
        draw.text((400, key - 1), origin, anchor="rm", fill="#3e586b", font=font(12))
    if not entities:
        draw.text((16, top + h + 17), "No accepted entities", fill=ink, font=font(15))
    return out
