"""Reference generation worker speaking MeshMind's worker protocol.

It answers POST /v1/generate with a GLB built by the *procedural* generator, and says so in its headers
(X-MeshMind-AI-Generated: false). It exists to exercise the protocol end to end without a GPU. To plug in
a real model, keep this request/response shape and swap the body of `_generate` for a call into your
image-to-3D pipeline (for example TRELLIS.2 on a CUDA machine); see docs/real-model-worker.md.

Run:  python -m meshmind.reference_worker --port 8790   (binds 127.0.0.1 only)
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import generate
from .errors import MeshMindError
from .glb import write_glb

MAX_BODY = 32 * 1024 * 1024


def _generate(body: dict) -> bytes:
    mesh, _ = generate.procedural(str(body.get("brief", "")), int(body.get("seed", 0)))
    return write_glb(mesh, generator="meshmind-reference-worker")


class Handler(BaseHTTPRequestHandler):
    server_version = "meshmind-reference-worker/0.1"

    def log_message(self, *args):  # keep the demo output quiet
        pass

    def do_POST(self):
        if self.path != "/v1/generate":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            self.send_error(413)
            return
        try:
            body = json.loads(self.rfile.read(length))
            glb = _generate(body)
        except (json.JSONDecodeError, MeshMindError, ValueError) as e:
            msg = json.dumps({"error": getattr(e, "code", "bad_request")}).encode()
            self.send_response(422)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            self.wfile.write(msg)
            return
        self.send_response(200)
        self.send_header("Content-Type", "model/gltf-binary")
        self.send_header("Content-Length", str(len(glb)))
        self.send_header("X-MeshMind-Model", "reference-procedural")
        self.send_header("X-MeshMind-Model-Revision", generate.TEMPLATE_VERSION)
        self.send_header("X-MeshMind-AI-Generated", "false")
        self.end_headers()
        self.wfile.write(glb)


def start_in_thread(port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8790)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"reference worker (procedural, not AI) on http://127.0.0.1:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
