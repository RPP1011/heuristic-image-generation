"""Compare pixel encoding with the frozen photo encoder."""

import sys
from pathlib import Path

from codec import encode
from confluence.code import book, decode
from dream_manual.grids import expand, quantize
from semantic_fit.encode import encode as infer
from semantic_fit.encode import export, load, load_skill
from teal_study.study import grid, image, measure, save, sheet, store


def compare(out, source, manual_path):
    out.mkdir(parents=True, exist_ok=True)
    a = image(source)
    store(out / "reference.png", a)
    b = expand(grid(out / "reference.tokens.json", quantize(a)))
    store(out / "roundtrip.png", b)
    skill = load_skill()
    ref, bounds = skill.reference(out / "reference.png")
    print("native", measure(a, b), "encoder input", ref.shape, ref.min(), ref.max(), bounds, flush=True)
    frame = ref.reshape(256, 2, 256, 2, 3).mean((1, 3)).astype("f")
    store(out / "input.png", frame)
    strict = decode(grid(out / "fixed.tokens.json", {"tokens": encode(frame[None], book())[0].tolist()}))
    store(out / "fixed.png", strict)
    p, decision = infer(*load(Path("run/semantic_fit/v2/model")), ref, bounds)
    export(out / "encoder", p, decision, ref, skill)
    print(decision, flush=True)
    pred = image(out / "encoder/decoded.png")
    manual = image(manual_path)
    store(out / "prior.png", manual)
    data = {
        "native_roundtrip": measure(a, b),
        "strict_roundtrip": measure(image(out / "input.png"), strict),
        "automatic": measure(image(out / "input.png"), pred),
        "previous_manual": measure(image(out / "input.png"), manual),
    }
    save(out / "metrics.json", data)
    print(data)
    sheet(
        out / "comparison.png",
        "Red pandas   /   What reaches the decoder?",
        "All panels are 256 × 256. The last three use the same fixed codebook. Only the last two go through scene JSON.",
        [
            ("DreamLite2 at 256 px", image(out / "input.png")),
            ("Direct pixel round trip", strict),
            ("Image encoder · " + decision["subject"], pred),
            ("Earlier manual scene", manual),
        ],
    )


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
