"""Generation adapters.

* `procedural` (default, always available): turns a short brief into a parametric prop (crate, barrel or
  rock) with seeded variation. It is NOT AI generation and every output says so in its manifest. It
  exists so the whole studio works on any laptop with no GPU and no model.
* `worker`: calls an image-to-3D / text-to-3D worker you run yourself (for example a TRELLIS.2 wrapper on
  a CUDA machine) over HTTP. Only loopback or private-network addresses are allowed unless you opt in.
  The worker's GLB goes through exactly the same bounded import and validation as an uploaded file.
"""

from __future__ import annotations

import base64
import ipaddress
import json
import os
import re
import socket
import urllib.error
import urllib.request
from urllib.parse import urlparse

import numpy as np

from . import fixtures
from .canonical import sha256
from .errors import InvalidInput, WorkerUnavailable
from .mesh import Mesh

TEMPLATE_VERSION = "procedural-v2"
CATEGORIES = {
    "crate": ("crate", "box", "container", "cargo", "case"),
    "barrel": ("barrel", "keg", "drum", "cask", "tun"),
    "rock": ("rock", "stone", "boulder", "pebble", "crag", "ore"),
    "orb": ("orb", "sphere", "ball", "globe"),
    "pillar": ("pillar", "column", "post", "pylon"),
    "pedestal": ("pedestal", "plinth", "podium", "altar"),
    "chest": ("chest", "trunk", "coffer"),
    "anvil": ("anvil", "forge"),
    "table": ("table", "desk", "bench"),
    "signpost": ("signpost", "sign", "marker", "waypost"),
    "stool": ("stool", "seat"),
    "fence": ("fence", "railing", "barrier", "palisade"),
}
TINTS = {
    "dark": (0.6, 0.6, 0.6),
    "weathered": (0.85, 0.85, 0.8),
    "rusty": (1.0, 0.75, 0.6),
    "mossy": (0.75, 0.95, 0.7),
    "red": (1.0, 0.6, 0.55),
    "blue": (0.6, 0.7, 1.0),
    "pale": (1.15, 1.15, 1.15),
}
MAX_BRIEF = 500
MAX_WORKER_RESPONSE = 64 * 1024 * 1024


def classify_brief(brief: str) -> str:
    words = re.findall(r"[a-z]+", brief.lower())
    for cat, keys in CATEGORIES.items():
        if any(w in keys or w.rstrip("s") in keys for w in words):
            return cat
    raise InvalidInput(
        "generate.unsupported_category",
        "The procedural generator only makes: " + ", ".join(CATEGORIES) + ". Connect a model worker for other props.",
    )


def procedural(brief: str, seed: int = 0) -> tuple[Mesh, dict]:
    brief = brief.strip()
    if not brief or len(brief) > MAX_BRIEF:
        raise InvalidInput("generate.brief", f"Brief must be 1-{MAX_BRIEF} characters.")
    cat = classify_brief(brief)
    words = set(re.findall(r"[a-z]+", brief.lower()))
    tint = [1.0, 1.0, 1.0]
    styles = sorted(w for w in words if w in TINTS)
    for w in styles:
        tint = [min(1.0, a * b) for a, b in zip(tint, TINTS[w], strict=False)]
    if cat == "crate":
        sx = 0.8 + (seed % 5) * 0.08
        mesh = fixtures.crate(n=16, size=(sx, 0.7 + (seed % 3) * 0.1, 0.6 + (seed % 4) * 0.05))
        params = {"size_x": sx}
    elif cat == "barrel":
        mesh = fixtures.barrel(seed=seed)
        params = {}
    elif cat == "rock":
        mesh = fixtures.rock(seed=seed)
        params = {}
    else:
        mesh = fixtures.CORPUS_FLAT[cat]()
        params = {"template": cat}
    if cat != "crate" and seed:
        # Seeded proportions (seed 0 keeps the template's own shape). Round props keep X = Z.
        rng = np.random.default_rng(int(seed))
        k = 1.0 + rng.uniform(-0.14, 0.14, 3)
        if cat in ("barrel", "orb", "pillar", "stool"):
            k[2] = k[0]
        lo, hi = mesh.bounds()
        pivot = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
        mesh.positions = (mesh.positions - pivot) * k + pivot
        if mesh.normals is not None:
            mesh.normals = None
            mesh.compute_normals()
        params["proportions"] = [round(float(x), 4) for x in k]
    for m in mesh.materials:
        m.base_color_factor = (tint[0], tint[1], tint[2], 1.0)
        m.origin = "procedural"
    recipe = {
        "adapter": "procedural",
        "template_version": TEMPLATE_VERSION,
        "brief": brief,  # literal, never rewritten
        "category": cat,
        "style_words": styles,
        "seed": int(seed),
        "params": params,
        "ai_generated": False,
    }
    return mesh, recipe


def _check_worker_url(url: str, allow_remote: bool) -> None:
    u = urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise InvalidInput("worker.url", "Worker URL must be http(s)://host[:port].")
    if allow_remote:
        return
    try:
        infos = socket.getaddrinfo(u.hostname, u.port or (443 if u.scheme == "https" else 80))
    except socket.gaierror:
        raise WorkerUnavailable("worker.unreachable", "Worker host name does not resolve.", retryable=True) from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not (ip.is_loopback or ip.is_private):
            raise InvalidInput(
                "worker.not_private",
                "Worker must be on this machine or a private network. Set MESHMIND_ALLOW_REMOTE_WORKER=1 to opt in.",
            )


def call_worker(url: str, brief: str, *, image_png: bytes | None = None, seed: int = 0, timeout: float = 600,
                token: str | None = None) -> tuple[bytes, dict]:
    """POST a generation request to a self-hosted worker. Returns (glb_bytes, recipe)."""
    allow_remote = os.environ.get("MESHMIND_ALLOW_REMOTE_WORKER") == "1"
    _check_worker_url(url, allow_remote)
    body = {"brief": brief[:MAX_BRIEF], "seed": int(seed)}
    if image_png is not None:
        body["image_png_b64"] = base64.b64encode(image_png).decode("ascii")
    req = urllib.request.Request(url.rstrip("/") + "/v1/generate", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read(MAX_WORKER_RESPONSE + 1)
            headers = {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as e:
        raise WorkerUnavailable("worker.http_error", f"Worker answered HTTP {e.code}.", retryable=e.code >= 500) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
        raise WorkerUnavailable("worker.unreachable", "Could not reach the generation worker.", retryable=True) from None
    if len(data) > MAX_WORKER_RESPONSE:
        raise InvalidInput("worker.too_large", "Worker output is larger than the 64 MiB limit.")
    recipe = {
        "adapter": "worker",
        "brief": brief,
        "seed": int(seed),
        "image_sha256": None if image_png is None else sha256(image_png),
        "model": headers.get("x-meshmind-model", "unknown")[:120],
        "model_revision": headers.get("x-meshmind-model-revision", "unknown")[:120],
        "ai_generated": headers.get("x-meshmind-ai-generated", "true").lower() == "true",
    }
    return data, recipe
