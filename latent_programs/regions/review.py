"""Build the offline results browser after running regions.replay."""

import argparse
import base64
import json
from pathlib import Path


def build(folder):
    scores = json.loads((folder / "audit.json").read_text())
    atlas = json.loads(Path("run/region_atlas.json").read_text())
    sources = {
        r["annotation"]: atlas["sources"][str(r["image"])]
        for rows in atlas["classes"].values()
        for r in rows
    }
    verdicts = {}
    for line in (folder / "results.jsonl").read_text().splitlines():
        result = json.loads(line)
        path = Path(result["filename"])
        verdicts[int(path.parts[-3]), int(path.stem)] = result
    groups = {}
    for line in (folder / "programs.jsonl").read_text().splitlines():
        r = json.loads(line)
        i, k = r["id"], r["sample"]
        v = verdicts.pop((i, k))
        group = groups.setdefault(
            i, {"id": i, "text": v["prompt"], "tag": v["tag"], "shots": []}
        )
        jpg = Path(f"cache/thumbs/{i}-{k}.jpg").read_bytes()
        group["shots"].append(
            {
                "image": base64.b64encode(jpg).decode(),
                "ok": v["correct"],
                "reason": v["reason"],
                "program": r["program"],
                "hash": r["rgb_sha256"],
            }
        )
    if (
        verdicts
        or len(groups) != 553
        or any(len(g["shots"]) != 4 for g in groups.values())
    ):
        raise ValueError("Incomplete results")
    data = {"scores": scores, "groups": list(groups.values()), "sources": sources}
    template = Path(__file__).with_name("review.html").read_text()
    Path("cache/region-review.html").write_text(
        template.replace("__RUN__", json.dumps(data).replace("</", "<\\/"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
