"""Embed the actual endpoint programs and all layer swaps in the geometry editor."""

import base64
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from discovery.geometry import basis

from .scene import ROOT


def read(p):
    return json.loads(p.read_bytes())


def build():
    # Deduplicate the exact serialized groups. No rendered image in this page.
    groups = {}
    states = {}

    def add(name, z):
        ids = []
        for g in z["groups"]:
            s = json.dumps(g, separators=(",", ":"))
            ids.append(groups.setdefault(s, len(groups)))
        z["groups"] = ids
        states[name] = z

    for path in sorted((ROOT / "states").glob("*.json")):
        if "order-" not in path.name and not path.stem.endswith("-written"):
            add(path.stem, read(path))
    for w in ("bird", "zebra"):
        with ZipFile(ROOT / (w + "-bands.zip")) as f:
            for name in f.namelist():
                if name.endswith(".json"):
                    add(w + "-band-" + name[:5], json.loads(f.read(name)))

    bank, book = basis()
    evidence = read(ROOT / "color.json")
    data = {
        "states": states,
        "bands": read(ROOT / "bands.json")["examples"],
        "parts": [json.loads(k) for k in groups],
        "bank": bank.flatten().tolist(),
        "book": book.flatten().tolist(),
        "forward": read(ROOT / "scores.json")["examples"]["airplane-1049"],
        "inverse": read(ROOT / "inverse.json"),
        "color": {w: evidence[w + "-1049"] for w in ["laptop", "frisbee"]},
    }
    raw = json.dumps(data, separators=(",", ":")).encode()
    payload = base64.b64encode(gzip.compress(raw, mtime=0)).decode()
    page = Path("discovery/editor.html").read_text()
    studio = Path("assemblies/studio.html").read_text()
    tile = studio[
        studio.index(" const rgba=") : studio.index("let state,uri;")
    ].replace("192", "side")

    def section(left, right, new):
        nonlocal page
        a = page.index(left)
        page = page[:a] + new + page[page.index(right, a) :]

    section("<title>", "</title>", "<title>Find the missing level · Heuristic Learning")
    section("<h1>", "<main>", Path("bisect_pose/panel.html").read_text())
    section("<details><summary>Available words", "</section>", "")
    section(
        '<form id="textform"',
        '<div class="row"><label for="gi">',
        '<select id="case" hidden></select><button id="reset" hidden></button>',
    )
    section(
        "const {cases,bank,book,language}",
        "const $=id",
        """(async()=>{
const binary=Uint8Array.from(atob('"""
        + payload
        + """'),n=>n.charCodeAt(0));
const file=new Blob([binary]).stream().pipeThrough(new DecompressionStream('gzip'));
const {states,parts:pool,bank,book,forward,inverse,color,bands}=await new Response(file).json();
const cases={};
for(const [name,scene] of Object.entries(states)){
 cases[name]={...scene,groups:scene.groups.map(i=>pool[i])};
}
""",
    )
    section(
        "__WORDPLAN__",
        "</script>",
        Path("bisect_pose/panel.js").read_text()
        + "\n})().catch(e=>document.getElementById('report').textContent=e.message);",
    )
    page = (
        page.replace("__CODEC__", tile)
        .replace(">6000)", ">8704)")
        .replace("f.size>3000000", "f.size>5000000")
        .replace("under 3 MB", "under 5 MB")
        .replace('id="outline" checked', 'id="outline"')
    )
    (ROOT / "inspect.html").write_text(page)


if __name__ == "__main__":
    build()
