"""Export a standalone editor or run a loopback-only text planner for new prompts."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from codec import GAIN
from pigments.data import WORDS

from . import field
from .code import book
from .generate import constraints
from .joint import vocabulary

HERE = Path(__file__).parent
EXAMPLES = [
    "A small yellow bird above a large blue boat. A red car left of the boat.",
    "A red airplane above a blue airplane. A small white clock right of the red airplane.",
    "A small green apple left of a large brown bear. A yellow banana below the apple. A red umbrella above the bear.",
    "A large green tree right of a blue bicycle. A small red hat above the bicycle.",
]


def row(prompt, seed, mode):
    if (
        not isinstance(prompt, str)
        or len(prompt) > 500
        or prompt.count(".") > 12
        or type(seed) is not int
        or not 0 <= seed <= 9999999
    ):
        raise ValueError(
            "Use up to 500 letters and 12 sentences with a seed from 0 to 9999999."
        )
    problem, meta = constraints(prompt, seed, mode=mode)
    return {"prompt": prompt, "seed": seed, "meta": meta, "problem": problem}


def export(prompts=(), seed=1049):
    _, basis, atoms = field.tensors()
    weights = {
        "edge": field.EDGE,
        "tie": field.TIE,
        "obs": field.OBS,
        "env": field.ENV,
        "steps": field.STEPS,
        "basis": basis.ravel().tolist(),
        "atoms": atoms.ravel().tolist(),
        "gains": GAIN.tolist(),
        "book": book().ravel().tolist(),
    }
    rows = [
        row(p, seed, mode) for p in prompts or EXAMPLES for mode in ("light", "coupled")
    ]
    payload = json.dumps(
        {
            "weights": weights,
            "rows": rows,
            "words": ", ".join(WORDS) + ".  " + ", ".join(sorted(vocabulary())) + ".",
        },
        separators=(",", ":"),
    )
    return (
        (HERE / "editor.html")
        .read_text()
        .replace("__SOLVER__", (HERE / "solver.js").read_text())
        .replace("__DATA__", payload.replace("<", r"\u003c"))
    )


def handler(html, *, planner=row):
    class Editor(BaseHTTPRequestHandler):
        def send(self, status, body, content="application/json"):
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", content + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/":
                return self.send_error(404)
            self.send(200, html, "text/html")

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if (
                self.path != "/prompt"
                or self.headers.get("Origin") != origin
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(403)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 4096:
                    raise ValueError("Prompt too long.")
                request = json.loads(self.rfile.read(n))
                result = planner(request["prompt"], request["seed"], request["mode"])
            except (KeyError, ValueError, TypeError) as exc:
                self.send(400, json.dumps({"error": str(exc)}))
            else:
                self.send(200, json.dumps(result, separators=(",", ":")))

    return Editor


def main(*, builder=export, planner=row, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("prompts", nargs="*")
    parser.add_argument("--seed", type=int, default=1049)
    parser.add_argument("--out", type=Path, default=Path("studio.html"))
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    opts = parser.parse_args()
    try:
        page = builder(opts.prompts, opts.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if opts.serve:
        with HTTPServer(
            ("127.0.0.1", opts.port), handler(page, planner=planner)
        ) as server:
            print(
                f"Open http://127.0.0.1:{server.server_port}/ locally. Ctrl-C stops the planner.",
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    else:
        opts.out.parent.mkdir(parents=True, exist_ok=True)
        opts.out.write_text(page)


if __name__ == "__main__":
    main()
