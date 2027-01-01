"""Source evidence chart for inspection only. Never called by the renderer."""

from PIL import Image, ImageColor, ImageDraw, ImageFont

from .observe import read_image
from .residual import evidence_mask, verify_photo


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
    if any(row["kind"] in ("piece", "content") for row in source["entities"]):
        return outline_chart(source, rgb)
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
    surfaces = [e for e in entities if "spans" in e["evidence"]]
    entities = [e for e in entities if "spans" not in e["evidence"]]
    if entities:
        surfaces = []
    out = Image.new(
        "RGB",
        (416, top + h + 22 + max(1, len(entities) + bool(surfaces)) * 34),
        "#ffffff",
    )
    out.paste(frame, (left, top))
    draw = ImageDraw.Draw(out)
    ink = "#132738"
    draw.text((16, 13), title, fill=ink, font=font(18, True))
    colors = ["#53e8f7", "#ffcd49", "#f88cce", "#aafa88", "#aca8ff", "#ff9371"]
    if surfaces:
        # In a crowded view, color only exact measured pixels and keep
        # boxes/lines readable. Look up a face by name for an isolated view.
        overlay = rgb[y:b, x:r].copy()
        for i, row in enumerate(surfaces):
            color = ImageColor.getrgb(colors[i % len(colors)])
            for line, start, end in row["evidence"]["spans"]:
                overlay[line - y, start - x : end - x] = color
        if len(surfaces) == 1:
            item = surfaces[0]
            mask = evidence_mask(source["size"], item["evidence"])[y:b, x:r]
            overlay[~mask] //= 4
            label = f"{item['name']}   /   {item['evidence']['pixels']:,} pixels"
        else:
            label = f"{len(surfaces)} measured surfaces   /   select by ID"
        tinted = Image.blend(
            Image.fromarray(rgb[y:b, x:r]), Image.fromarray(overlay), 0.64
        )
        out.paste(tinted.resize(frame.size, Image.Resampling.NEAREST), (left, top))
        draw.text(
            (16, top + h + 25 + len(entities) * 34),
            label,
            fill=ink,
            anchor="lm",
            font=font(15, True),
        )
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
    if not entities and not surfaces:
        draw.text((16, top + h + 17), "No accepted entities", fill=ink, font=font(15))
    return out


def outline_chart(source, rgb):
    """Use the visible union of each assembly, with holes from nearer objects."""
    import cv2
    import numpy as np

    x, y, r, b = source["content_box"]
    scale = 832 / max(r - x, b - y)
    w, h = round(scale * (r - x)), round(scale * (b - y))
    rows = [row for row in source["entities"] if row["kind"] == "piece"]
    projected = not rows
    if projected:
        rows = [row for row in source["entities"] if row["kind"] == "content"]
    roots = {}
    groups = {}
    for row in rows:
        root = roots.get(row.get("parent"), row["id"])
        roots[row["id"]] = root
        groups.setdefault(root, []).append(row)
    focus = len(groups) == 1
    groups = (
        list(groups.values()) if not focus or projected else [[row] for row in rows]
    )
    groups.sort(key=lambda group: min(group[0]["evidence"]["polygon"][::2], default=0))
    out = Image.new("RGB", (w + 48, h + 116 + 36 * ((len(groups) + 1) // 2)), "#fbfbf8")
    draw = ImageDraw.Draw(out)
    ink = "#152938"
    title = (
        rows[0]["name"].capitalize()
        if focus
        else "Object outlines"
        if any(row["role"] for row in rows)
        else "Detected frames"
    )
    draw.text((24, 16), title, font=font(24, True), fill=ink)
    draw.text(
        (24, 52),
        "Projected illustration"
        if projected
        else "Reviewed geometry"
        if any(row["evidence"]["method"] == "reviewed outline" for row in rows)
        else "RGB rules   /   estimated outlines"
        if any(row["evidence"]["method"] == "RGB rules" for row in rows)
        else "Four supported edges per frame",
        font=font(15),
        fill="#486272",
    )
    base = cv2.resize(rgb[y:b, x:r], (w, h), interpolation=cv2.INTER_CUBIC)
    palette = ["#66f2df", "#ffca58", "#99baff", "#ff9cbd", "#c6fa88", "#79d9ff"]
    labels = []
    for j, group in enumerate(groups):
        mask = np.zeros((b - y, r - x), np.uint8)
        for row in group:
            for line, a, d in row["evidence"]["spans"]:
                mask[line - y, a - x : d - x] = 1
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        color = palette[j % len(palette)]
        paths = [
            cv2.approxPolyDP(c, max(1.7, scale * 0.9), True)
            for c in contours
            if cv2.contourArea(c) > 14
        ]
        for thickness, c in [(4, ink), (2, color)]:
            cv2.drawContours(
                base, paths, -1, ImageColor.getrgb(c), thickness, cv2.LINE_AA
            )
        if mask.any():
            dist = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[
                1:-1, 1:-1
            ].copy()
            for xx, yy, _ in labels:
                cv2.circle(dist, (xx, yy), 26, 0, -1)
            if not dist.any():
                dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            cy, cx = np.unravel_index(dist.argmax(), dist.shape)
            labels.append((int(cx), int(cy), color))
        else:
            labels.append((-1, -1, color))
        col = j % 2
        rownum = j // 2
        anchor = (40 + col * (w // 2), h + 108 + 36 * rownum)
        draw.ellipse(
            (anchor[0] - 12, anchor[1] - 12, anchor[0] + 12, anchor[1] + 12),
            fill=color,
            outline=ink,
            width=1,
        )
        draw.text(anchor, str(j + 1), anchor="mm", fill=ink, font=font(13, True))
        name = group[0]["name"]
        if group[0]["evidence"].get("uncertain"):
            name += " ?"
        if focus and name == "laptop":
            name = "laptop base"
        if len(group) > 1:
            name += f"   (+{len(group) - 1} parts)"
        draw.text(
            (anchor[0] + 22, anchor[1]),
            name,
            anchor="lm",
            font=font(16, True),
            fill=ink,
        )
    out.paste(Image.fromarray(base), (24, 80))
    for j, (cx, cy, color) in enumerate(labels):
        if cx < 0 or len(groups) == 1:
            continue
        cx += 24
        cy += 80
        draw.ellipse(
            (cx - 12, cy - 12, cx + 12, cy + 12), fill=color, outline=ink, width=2
        )
        draw.text((cx, cy), str(j + 1), anchor="mm", fill=ink, font=font(13, True))
    return out
