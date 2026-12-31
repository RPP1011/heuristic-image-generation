"""Exploratory breakdown of pointing agreement alongside every new term's outputs."""

import io
import json
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont

from discovery.review import SET, tasks

from .data import ROOT
from .points import summary


def breakdown(rows, lessons):
    # The same photo can appear in several rows and with different partners.
    return {
        word: summary([r for r in rows if word in r[1:3]], set(lessons))["panels"][
            "any_lesson"
        ]
        for word in lessons
    }


def run():
    rows = json.loads((ROOT / "pairs.json").read_bytes())
    terms = breakdown(rows, SET["lessons"])
    (ROOT / "by-lesson.json").write_text(json.dumps(terms, indent=1) + "\n")
    lookup = {(t[0], s): k for k, (kind, t, s) in tasks().items() if kind == "novel"}
    chart = Image.new("RGB", (1576, 1404), "#f8f7f2")
    ink = "#123b3d"
    label = "#475d5d"
    draw = ImageDraw.Draw(chart)

    def text(x, y, words, size=17, bold=False, color=ink):
        font = ImageFont.truetype(
            "DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
        )
        draw.text((x, y), words, fill=color, font=font)

    text(32, 18, "After eight examples per word", 34, True)
    text(
        32,
        67,
        "Percent of two-word assignments agreeing with pointing in fresh photos, averaged by photo. Chance is 50%.",
        21,
    )
    text(
        32,
        98,
        "Each image uses only the word and seed. No human recognition scores have been collected.",
        19,
        color=label,
    )
    for x in [32, 804]:
        text(x, 150, "Word and evidence", 16, True)
        for j, seed in enumerate(SET["seeds"]):
            text(x + 206 + 135 * j, 150, f"Seed {seed}", 16, True)

    with ZipFile(ROOT / "images.zip") as source:
        for i, (word, t) in enumerate(terms.items()):
            x = 32 + (i // 8) * 772
            y = 184 + (i % 8) * 145
            mean, lo, hi = t["means"][2]
            text(x, y + 3, word, 23, True)
            text(x, y + 39, f"{mean:.1%}", 23, color="#026755")
            text(x, y + 78, f"95% CI   {lo:.0%} – {hi:.0%}", 16, color=label)
            text(x, y + 102, f"{t['photos']} photos", 16, color=label)
            for j, seed in enumerate(SET["seeds"]):
                name = lookup[word, seed] + ".png"
                full = Image.open(io.BytesIO(source.read(name)))
                chart.paste(
                    full.resize((128, 128), Image.Resampling.LANCZOS),
                    (x + 206 + 135 * j, y),
                )
            print(word, t["photos"], round(mean, 3), round(lo, 3), round(hi, 3))
    text(
        32,
        1357,
        "Exploratory intervals resample photos. Words can share photos and assignment scores. Each score depends on both words.",
        18,
        color=label,
    )
    chart.save(ROOT / "lessons.png")


if __name__ == "__main__":
    run()
