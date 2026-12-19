# Operations

## Workspace layout

```text
<workspace>/
  meshmind.sqlite3     SQLite (WAL) metadata
  blobs/ab/abcdef...   content-addressed files (meshes, textures, reports, bundles)
  models/*.json        optional operator model profiles
```

Set the workspace with `--workspace` or `MESHMIND_HOME` (default `meshmind-workspace`).

## Integrity check

`meshmind fsck` re-hashes every blob, checks that every artifact points at an existing blob, and that every
revision's parents and every export's revision exist. Exit `0` when clean.

## Garbage collection

`meshmind gc` is a dry run that lists blobs no artifact, export or pin refers to and that are older than the
grace period (`--grace`, default 1 hour). `meshmind gc --apply` deletes them. Pin a blob to keep it with
`meshmind.ops.pin(ws, digest, reason)`.

## Backup and restore

```bash
meshmind backup ws-backup.zip              # consistent SQLite snapshot + blobs + manifest of digests
meshmind verify-backup ws-backup.zip       # re-hashes every entry against the manifest
meshmind restore ws-backup.zip restored-ws # refuses a non-empty target, then runs fsck on the result
```

Restore refuses paths that would escape the target directory and any entry whose digest does not match.

## Recovery after a crash

On start, `meshmind serve` runs job recovery: any `RUNNING` job whose lease expired becomes `LOST` and is
re-queued with a new fencing token. Nothing a dead attempt wrote can be published.

## Docker

`docker compose up --build` keeps the workspace on the `meshmind-data` volume. Back it up with
`docker compose exec studio meshmind backup /data/backup.zip` and copy the file out with `docker cp`.
