"""After-fit inspection of the information retained at each step, on training data."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fit import OUT, SUPPORT, aligned, normalize
from .score import raster


def iou(a, b):
    return np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b))


def run():
    library = json.loads((OUT / "library.json").read_bytes())
    groups = {}
    data = {}
    words = library["words"]
    # Preserve the first six names, plus four examples flagged in the gallery.
    panel = words[:6] + ["fork", "keyboard", "cat", "zebra"]
    size = 90
    sheet = Image.new("RGB", (905, 64 + (size+6)*len(panel)), "#ffffff")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("../docs/fonts/OpenSans-Regular.ttf", 15)
    pen.text((10,8),"Training supports and fitted shapes",font=font,fill="#19344b")
    for x, title in enumerate(["Central","Near 1","Near 2","Near 3","Average*","Target","First","All parts"]):
        pen.text((106+(size+9)*x,34), title, font=font, fill="#19344b")
    for name, p in library["programs"].items():
        groups.setdefault(str(p["parts"]),[]).append(name)
        observations = np.stack([normalize(np.load(SUPPORT / f"{uid}-{name}.npy")) for uid in p["ids"]])
        field, selected, flip = aligned(observations)
        assert [p["ids"][i] for i in selected] == p["selected"] and p["reflected"] == flip.tolist()
        neighbors = observations[selected].copy()
        neighbors[flip] = neighbors[flip, :, ::-1]
        target = field >= .45
        full, first = (m >= .5 for m in raster(p["parts"]))
        central = neighbors[0] >= .5
        data[name] = {
            "nearest_agreement":float(np.mean([iou(central,u>=.5) for u in neighbors[1:]])),
            "central_to_target":iou(central,target),
            "first_to_target":iou(first,target),
            "full_to_target":iou(full,target),
            "added_area":int(np.count_nonzero(full & ~first)),
            "fraction_new":float((full & ~first).sum()/max(1,full.sum())),
        }
        if name not in panel:
            continue
        y=59+(size+6)*panel.index(name)
        pen.text((10,y+size/2),name,font=font,fill="#19344b",anchor="lm")
        for i, field in enumerate([*neighbors[:4],field,target,first,full]):
            pixels=np.where(field[...,None],1.,0.) if field.dtype==bool else field[...,None]
            rgb = np.array([240,245,244]) - pixels*np.array([213,172,138])
            tile = Image.fromarray(rgb.round().astype("uint8")).resize((size,size),Image.Resampling.NEAREST)
            sheet.paste(tile,(106+(size+9)*i,y))
    sheet.save(OUT / "stages.png")
    changed = [v for w,v in data.items() if len(library["programs"][w]["parts"])>1]
    out = {
        "unique_programs":len(groups),
        "collisions":[v for v in groups.values() if len(v)>1],
        "mean":{k:float(np.mean([row[k] for row in data.values()])) for k in data[words[0]]},
        "median_fraction_new_with_extra_parts":float(np.median([v["fraction_new"] for v in changed])),
    }
    print(out)
    out["terms"] = data
    (OUT/"diagnosis.json").write_text(json.dumps(out,indent=1)+"\n")


if __name__ == "__main__":
    run()
