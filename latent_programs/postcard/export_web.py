"""Package the static Pages folder as a ZIP and as one offline HTML file."""

import argparse
import base64
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

SITE = Path(__file__).resolve().parents[2] / "docs"


def uri(mime, data):
    return "data:" + mime + ";base64," + base64.b64encode(data).decode()


def standalone():
    html = (SITE / "index.html").read_text()
    css = (SITE / "studio.css").read_text()
    for face in (SITE / "fonts").glob("*.ttf"):
        css = css.replace("./fonts/" + face.name, uri("font/ttf", face.read_bytes()))
    html = html.replace('<link rel="stylesheet" href="./studio.css">', "<style>"+css+"</style>")
    # Map each module exactly once, even for shared or nested dependencies.
    imports = {}
    for module in sorted(SITE.rglob("*.mjs")):
        def resolve(match):
            path = (module.parent / match[1]).resolve().relative_to(SITE)
            return 'from "postcard/' + path.as_posix() + '"'
        source = re.sub(r'from "(\.[^"]+\.mjs)"', resolve, module.read_text())
        imports["postcard/"+module.relative_to(SITE).as_posix()] = uri("text/javascript", source.encode())
    assets = {name:uri("application/octet-stream", (SITE/name).read_bytes())
              for name in ["book.npy", "fonts/codepoints.txt", "prompt-memory.json", "vocabulary.json"]}
    notices = "\n".join((SITE/path).read_text() for path in
                        ("CREDITS.txt", "fonts/NOTICE.txt", "fonts/LICENSE.txt", "WORDNET-LICENSE.txt"))
    body = (
        '<script type="text/plain" id="notices">' + notices + '</script>\n'
        '<script>globalThis.postcardAssets=' + json.dumps(assets) + '</script>\n'
        '<script type="importmap">' + json.dumps({"imports":imports}) + '</script>\n'
        '<script type="module">import "postcard/studio.mjs"</script>'
    )
    return html.replace('<script type="module" src="./studio.mjs"></script>', body)


def export(dest):
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "postcard-studio.html").write_text(standalone())
    with ZipFile(dest / "postcard-pages.zip", "w", ZIP_DEFLATED) as archive:
        for f in sorted(SITE.rglob("*")):
            if f.is_file() and (f.suffix in {".mjs", ".html", ".css", ".npy", ".ttf", ".txt", ".json"}
                                or f.name == ".nojekyll"):
                archive.write(f, f.relative_to(SITE))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    export(parser.parse_args().destination)
