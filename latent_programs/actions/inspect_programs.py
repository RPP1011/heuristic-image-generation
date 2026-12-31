"""Build a local, self-contained viewer for paired action interventions."""

import base64
import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from actions.model import ActionModel

# Illustrations only. No result here enters the training or test measurements.
EXAMPLES = (
    ("ball", ("throw", "kick", "hold", "catch")),
    ("skateboard", ("jump", "hold", "carry", "look")),
    ("book", ("read", "hold", "carry", "look")),
    ("bicycle", ("ride", "hold", "carry", "look")),
    ("cup", ("drink", "hold", "carry", "look")),
    ("surfboard", ("surf", "hold", "carry", "look")),
    ("apple", ("eat", "hold", "catch", "throw")),
    ("chair", ("sit", "hold", "carry", "look")),
)


def clause(verb, noun):
    form = {
        "kick": "kicking",
        "hold": "holding",
        "catch": "catching",
        "throw": "throwing",
        "jump": "jumping on",
        "carry": "carrying",
        "look": "looking at",
        "read": "reading",
        "ride": "riding",
        "drink": "drinking from",
        "surf": "surfing on",
        "eat": "eating",
        "sit": "sitting on",
    }[verb]
    article = "an" if noun[0] in "aeiou" else "a"
    return f"a person {form} {article} {noun}"


def layer(program, slot):
    return next(l for l in program["layers"] if l["slot"] == slot)


def render(model, p):
    im = model.render(p).resize((420, 420))
    stream = BytesIO()
    im.save(stream, format="JPEG", quality=90)
    return {"program": p, "jpg": base64.b64encode(stream.getvalue()).decode()}


def panel(model):
    dest = Image.new("RGB", (1064, 1420), "#f7f7f2")
    draw = ImageDraw.Draw(dest)

    def text(x, y, s, n=20):
        draw.text(
            (x, y), s, font=ImageFont.truetype("DejaVuSans.ttf", n), fill="#16332c"
        )

    text(32, 24, "What changes when the verb changes?", 40)
    text(
        33,
        88,
        "Same object code across each row. The middle image also keeps the original pose.",
    )
    for i, s in enumerate(
        ("Original action", "New verb, fixed pose", "New verb, new actor")
    ):
        text(32 + 337 * i, 152, s, 22)
    for i, (noun, old, new, seed) in enumerate(
        (
            ("ball", "throw", "kick", 1),
            ("book", "read", "carry", 1),
            ("skateboard", "jump", "hold", 2),
        )
    ):
        orig = model.compile(clause(old, noun), seed)
        fixed = model.retarget(orig, new)
        changed = model.compile(clause(new, noun), seed)
        top = 200 + i * 395
        text(32, top, f"{noun}    /    {old} → {new}    /    seed {seed}")
        for j, p in enumerate([orig, fixed, changed]):
            dest.paste(model.render(p).resize((321, 321)), (32 + j * 337, top + 39))
    text(
        32,
        1383,
        "Illustrative programs only   ·   COCO photographs with V-COCO training roles   ·   Separate source masks",
        17,
    )
    dest.save("cache/actions/compare.png")


def main():
    model = ActionModel()
    panel(model)
    programs = {}
    for noun, verbs in EXAMPLES:
        for seed in range(3):
            base = model.compile(clause(verbs[0], noun), seed)
            for verb in verbs:
                aligned = model.compile(clause(verb, noun), seed)
                locked = model.retarget(base, verb)
                assert (
                    layer(base, "actor")["annotation"]
                    == layer(locked, "actor")["annotation"]
                )
                for p in (aligned, locked):
                    assert (
                        layer(p, "object")["annotation"]
                        == layer(base, "object")["annotation"]
                    )
                    assert layer(p, "object")["image"] != layer(p, "actor")["image"]
                programs[f"{noun}/{seed}/{verb}"] = [
                    render(model, locked),
                    render(model, aligned),
                ]
    with Path("run/region_atlas.json").open() as f:
        sources = json.load(f)["sources"]
    records = {str(a["image"]): [a["url"], a["license"]] for a in model.actors.values()}
    for im, src in sources.items():
        records[im] = [src["flickr_url"], src["license"]]
    packed = json.dumps(
        {
            "examples": dict(EXAMPLES),
            "programs": programs,
            "actors": model.actors,
            "sources": records,
        },
        separators=(",", ":"),
    ).replace("</", "<\\/")
    page = (
        Path(__file__).with_name("viewer.html").read_text().replace("__DATA__", packed)
    )
    Path("cache/actions/inspector.html").write_text(page)


if __name__ == "__main__":
    main()
