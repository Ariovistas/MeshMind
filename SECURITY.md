# Security

MeshMind is a **single-user local tool**. It is built so that the files it reads, the workers it talks to and the
browser it serves cannot hurt the machine it runs on. It is not built to be exposed to a network.

## What it defends against

| Threat | Defence |
|---|---|
| Malicious or huge GLB files (uploads and worker output) | Bounded reader: file, JSON, triangle, vertex, texture and node caps, node depth limit; extensions, external and data URIs, sparse accessors and out-of-range indices refused. Every worker result is re-read and re-validated before it commits. |
| Malicious images | Type sniffed from bytes, not the name; dimension and size caps; decoded and re-encoded, metadata stripped. |
| Another web page driving the studio (CSRF, DNS rebinding) | Loopback bind; Host header allow-list (`localhost`, `127.0.0.1`, `::1`); Origin check; per-process token required on every write and never sent on reads. |
| Script injection in the studio | CSP `default-src 'self'; img-src 'self' blob: data:; style-src 'self'`, no inline scripts or styles; text is set with `textContent`. |
| A crashed or late worker publishing stale output | Leases and fencing tokens; a late attempt gets `job.stale_attempt`. |
| Unknown workers | Push-mode workers must be loopback or private unless `MESHMIND_ALLOW_REMOTE_WORKER=1`; pull-mode endpoints need `MESHMIND_WORKER_TOKEN` and are closed without it. |
| Running a model that was never reviewed | Registry admission refuses unpinned weights, uncleared licences or missing hardware before a job exists. |
| Tampered export bundles or backups | Independent verifier (safe names, no symlinks, digests, GLB validity, budgets, review binding, qualification); backups re-hashed on verify and restore, path traversal refused. |
| Silent edits to history | Revisions, artifacts, reviews and exports are append-only (SQLite triggers). |

## Docker

The container binds `0.0.0.0` only because `MESHMIND_CONTAINER=1` is set, and `compose.yaml` publishes it on
`127.0.0.1`. The Host check still applies. Do not publish the port on a public interface or put the studio behind
a reverse proxy that rewrites the Host header.

## Secrets

The repository contains no credentials. The session token is generated per process. Tokens in tests
(`tok`, `worker-test-token`) are test values.

## Reporting

Please report a vulnerability privately through the repository's security advisories ("Report a
vulnerability" on GitHub) rather than a public issue. Include the version (`meshmind --version`) and steps to
reproduce.
