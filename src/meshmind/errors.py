"""Typed errors. Every failure carries a stable code, a safe message and whether a retry could help."""

from __future__ import annotations

# CLI exit codes from the plan (S04 / INTERFACE, "CLI parity").
EXIT_OK = 0
EXIT_INVALID = 2
EXIT_QUALITY = 3
EXIT_WORKER = 4
EXIT_INTERNAL = 5


class MeshMindError(Exception):
    """A typed, user-safe failure."""

    exit_code = EXIT_INVALID
    http_status = 400

    def __init__(self, code: str, safe_message: str, *, retryable: bool = False, detail: dict | None = None):
        super().__init__(f"{code}: {safe_message}")
        self.code = code
        self.safe_message = safe_message
        self.retryable = retryable
        self.detail = detail or {}

    def to_dict(self) -> dict:
        out = {"code": self.code, "safe_message": self.safe_message, "retryable": self.retryable}
        if self.detail:
            out["detail"] = self.detail
        return out


class InvalidInput(MeshMindError):
    """Bad file, bad config or a request that can never succeed as sent."""


class QualityGateFailed(MeshMindError):
    exit_code = EXIT_QUALITY
    http_status = 422


class WorkerUnavailable(MeshMindError):
    exit_code = EXIT_WORKER
    http_status = 503


class NotFound(MeshMindError):
    http_status = 404


class Conflict(MeshMindError):
    http_status = 409
