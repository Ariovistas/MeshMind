"""Canonical identity (plan S04 / DATA): sorted-key UTF-8 JSON with quantized decimals, hashed with SHA-256."""

from __future__ import annotations

import hashlib
import json
import math


def _normalize(obj):
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite number in canonical JSON")
        q = round(obj, 9)
        return int(q) if q == int(q) and abs(q) < 2**53 else q
    if isinstance(obj, dict):
        return {str(k): _normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    if hasattr(obj, "tolist"):
        return _normalize(obj.tolist())
    raise TypeError(f"not canonicalizable: {type(obj).__name__}")


def canonical_json(obj) -> bytes:
    return json.dumps(_normalize(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_hash(obj) -> str:
    return hashlib.sha256(canonical_json(obj)).hexdigest()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
