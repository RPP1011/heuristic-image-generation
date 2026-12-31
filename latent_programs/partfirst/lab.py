"""Build the single-file offline lab from frozen programs and the shared JS modules."""
import base64
import json
from pathlib import Path
import re
import sys

from .fetch import OUT

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]


def package(dest):
    data={name:json.loads((OUT/(name+".json")).read_bytes())
          for name in ("pixels","strokes","consensus","unaligned")}
    data["photos"]=json.loads((OUT/"photos/programs.json").read_bytes())
    modules={}
    def collect(path):
        path=path.resolve()
        name=path.relative_to(ROOT).as_posix().removeprefix("latent_programs/")
        if name not in modules:
            def replace(m):
                return 'from "'+collect(path.parent/m[1])+'"'
            source=re.sub(r'from "(\.[^"]+\.mjs)"',replace,path.read_text())
            modules[name]="data:text/javascript;base64,"+base64.b64encode(source.encode()).decode()
        return name
    collect(BASE/"lab.mjs")
    html=(BASE/"lab.html").read_text().replace("__IMPORTS__",json.dumps(dict(imports=modules)))
    contents=json.dumps(data,separators=(",",":")).replace("<",r"\u003c")
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(html.replace("__DATA__",contents))
    print(dest,dest.stat().st_size,"bytes")


if __name__=="__main__":
    package(Path(sys.argv[1]))
