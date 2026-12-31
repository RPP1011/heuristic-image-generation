"""Exercise a valid multi-sentence submission and a rejected modifier on loopback."""

import json
from http.client import HTTPConnection
from http.server import HTTPServer
from threading import Thread

from .field import infer
from .generate import plan
from .studio import export, handler


def run():
    with HTTPServer(("127.0.0.1", 0), handler(export())) as server:
        t = Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            c = HTTPConnection(*server.server_address, timeout=12)
            c.request("GET", "/")
            page = c.getresponse()
            assert page.status == 200 and b"promptform" in page.read()
            headers = {
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{server.server_port}",
            }
            for text, status in [
                (
                    "A green bear right of a yellow cat. A large dog below the bear.",
                    200,
                ),
                ("a luminous car", 400),
            ]:
                c.request(
                    "POST",
                    "/prompt",
                    json.dumps({"prompt": text, "seed": 3943, "mode": "coupled"}),
                    headers,
                )
                answer = c.getresponse()
                assert answer.status == status
                payload = json.loads(answer.read())
                if status == 200:
                    assert infer(payload["problem"]) == plan(text, 3943, mode="coupled")
                else:
                    assert "luminous" in payload["error"]
            c.close()
        finally:
            server.shutdown()
            t.join()


if __name__ == "__main__":
    run()
