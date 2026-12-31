"""Type a prompt into the local editor. No request or scene is stored by the server."""

import argparse
import re
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from .data import WORDS
from .generate import strip, swatches
from .studio import build


def editor(prompt, seed):
    if not re.fullmatch("[A-Za-z ]{1,120}", prompt):
        raise ValueError("Use English letters and spaces, up to 120 characters.")
    if not re.fullmatch("[0-9]{1,10}", seed) or int(seed) >= 2**32:
        raise ValueError("The seed must be an integer between 0 and 4294967295.")
    bare, phrases = strip(prompt)
    if len(phrases) == 2 and bare.split()[1] not in ("left", "right", "above", "below"):
        raise ValueError("Use left of, right of, above or below.")
    with TemporaryDirectory() as d:
        page = build([("scene 1", (prompt, int(seed)))], Path(d)).read_text()
    form = f"""
    <form class="row" action="/" method="get">
      <input style="min-width:0;flex:1 1 250px" aria-label="Prompt" name="prompt" required maxlength="120" value="{escape(prompt)}">
      <label>Seed <input type="number" min="0" max="4294967295" name="seed" required style="width:125px" value="{seed}"></label>
      <button type="submit" class="primary">Generate</button>
    </form>
    <details><summary>Supported words</summary>
    <p>Choose a subject with an optional color. Use left of, right of, above or below to link two subjects. Save your edits before generating again.</p>
    <p><b>Subjects</b> &nbsp; {", ".join(sorted(swatches()))}</p>
    <p><b>Colors</b> &nbsp; {", ".join(WORDS)}</p></details>
    """
    return page.replace("</h1>", "</h1>" + form, 1)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in {
            f"{h}:{self.server.server_port}" for h in ["localhost", "127.0.0.1"]
        }:
            self.send_error(400, "Open the printed loopback address")
            return
        route = urlsplit(self.path)
        if route.path != "/":
            self.send_error(404)
            return
        try:
            q = parse_qs(route.query, keep_blank_values=True, max_num_fields=2)
            page = editor(
                q.get("prompt", ["a red boat left of a blue cat"])[0],
                q.get("seed", ["23"])[0],
            )
            status = 200
        except ValueError as e:
            status = 400
            page = f'<!doctype html><meta charset="utf-8"><title>Prompt help</title><p>{escape(str(e))}</p><a href="/">Return to the editor</a>'
        data = page.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8075)
    port = parser.parse_args().port
    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
