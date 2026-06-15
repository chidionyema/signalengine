"""
Cloud persistence bridge — Phase 4 (spec Part 17).

Provides two primitives:
  • ``S3Sync`` — hourly snapshot of DuckDB files to S3 or S3-compatible storage
    (AWS S3, GCS, MinIO, Cloudflare R2).  Snapshots are timestamped so the
    full history is preserved and a specific point-in-time can be restored.
  • ``CloudRestore`` — on startup, pulls the latest snapshot so the daemon is
    stateless (it boots from the latest cloud state rather than local files).

Design decisions:
  • Append-only snapshots: we upload the complete DuckDB file each hour, not a
    WAL delta.  DuckDB's columnar format means small files (a few MB per hour
    of metrics); appending is simpler and avoids WAL replay complexity on restore.
  • No boto3 required: uses the lighter-weight ``s3fs`` if available, falling
    back to raw ``boto3`` for full AWS SDK features (MFA, STS, etc.).
  • Idempotent: restoring twice does not corrupt state (downloads are overwrite-safe).
  • Offline-safe: if the cloud is unreachable the daemon starts with local state
    and retries on the next schedule tick.

Usage:
  # Hourly sync in the daemon loop:
  >>> sync = S3Sync(bucket="my-signal-engine-backups", prefix="prod/")
  >>> sync.snapshot(local_path=Path("data_store"), db_names=SNAPSHOT_DBS)

  # On startup (before any DuckDB write):
  >>> restore = CloudRestore(bucket="my-signal-engine-backups", prefix="prod/")
  >>> restore.restore_all(local_path=Path("data_store"), db_names=SNAPSHOT_DBS)
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# DuckDB files managed by the signal engine.
SNAPSHOT_DBS = [
    "obs.duckdb",
    "fits.duckdb",
    "llm_features.duckdb",
    "oms.duckdb",
]

# Timestamps are UTC ISO strings for sortable S3 keys.
_UTC = datetime.datetime.now(datetime.UTC).astimezone(datetime.UTC)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")


def _utc_date() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")


# ---------------------------------------------------------------------------
# Backend abstraction (s3fs > boto3)
# ---------------------------------------------------------------------------

def _s3_client() -> Any:
    """Return an S3 client using the best available driver."""
    # Prefer s3fs (simpler API, asyncio-compatible)
    try:
        import s3fs  # type: ignore[import-not-found]

        return s3fs.S3FileSystem(
            key=os.environ.get("AWS_ACCESS_KEY_ID", ""),
            secret=os.environ.get("AWS_SECRET_ACCESS_KEY", ""),
            client_kwargs={
                "endpoint_url": os.environ.get("AWS_ENDPOINT_URL"),  # for MinIO/R2
            },
        )
    except Exception:
        pass

    # Fall back to boto3
    try:
        import boto3  # type: ignore[import-not-found]

        kwargs: dict[str, Any] = {"service_name": "s3"}
        endpoint = os.environ.get("AWS_ENDPOINT_URL")
        region = os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        if endpoint:
            kwargs["endpoint_url"] = endpoint
        else:
            kwargs["region_name"] = region
        return boto3.client(**kwargs)
    except Exception as exc:
        raise ImportError(
            "neither s3fs nor boto3 is available; install one with:\n"
            "  pip install s3fs   # or\n"
            "  pip install boto3"
        ) from exc


# ---------------------------------------------------------------------------
# S3Sync — upload DuckDB snapshots
# ---------------------------------------------------------------------------

class S3Sync:
    """
    Upload timestamped snapshots of DuckDB files to S3-compatible storage.

    Each upload goes to:
      {prefix}snapshots/{date}/{timestamp}_{db_name}

    A lightweight manifest at ``{prefix}manifest.json`` records the latest
    snapshot timestamp per database so ``CloudRestore`` can find the newest
    files without listing the full bucket.
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "signal-engine/",
        manifest_key: str | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.rstrip("/") + "/"
        self.manifest_key = manifest_key or f"{self.prefix}manifest.json"
        self._client = None  # lazily initialised
        self._using_s3fs = False

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _s3_client()
            self._using_s3fs = hasattr(self._client, "pipe")  # s3fs vs boto3
        return self._client

    def _object_key(self, db_name: str, ts: str) -> str:
        date = ts[:8]  # YYYYMMDD from YYYYMMDD_HHMMSS
        return f"{self.prefix}snapshots/{date}/{ts}_{db_name}"

    def snapshot(
        self,
        local_path: Path,
        db_names: list[str] | None = None,
        ts: str | None = None,
    ) -> dict[str, str]:
        """
        Upload one snapshot of each DuckDB file.

        Args:
            local_path:  directory containing the .duckdb files (e.g. ``data_store/``).
            db_names:    list of filenames to snapshot; defaults to ``SNAPSHOT_DBS``.
            ts:          timestamp string for the snapshot key; defaults to UTC now.

        Returns ``{db_name: s3_key}`` for every successfully uploaded file.
        """
        db_names = db_names or SNAPSHOT_DBS
        ts = ts or _utc_now()
        uploaded: dict[str, str] = {}

        for db_name in db_names:
            src = local_path / db_name
            if not src.exists():
                logger.debug("skipping non-existent file: %s", src)
                continue
            if src.stat().st_size == 0:
                logger.debug("skipping empty file: %s", src)
                continue

            key = self._object_key(db_name, ts)

            try:
                if self._using_s3fs:
                    # s3fs: write via a local temp copy to avoid open-file issues
                    tmp = src.with_suffix(".tmp")
                    shutil.copy2(src, tmp)
                    self.client.put(tmp, f"{self.bucket}/{key}")  # type: ignore[attr-defined]
                    tmp.unlink(missing_ok=True)
                else:
                    # boto3
                    self.client.upload_file(str(src), self.bucket, key)

                uploaded[db_name] = key
                logger.info("uploaded snapshot: %s -> s3://%s/%s", db_name, self.bucket, key)
            except Exception as exc:
                logger.warning("failed to upload %s: %s", db_name, exc)

        # Write the manifest so restore can find the latest snapshot.
        manifest = self._read_manifest()
        for db_name, key in uploaded.items():
            manifest[db_name] = {"key": key, "ts": ts, "uploaded_at": _utc_now()}
        self._write_manifest(manifest)

        return uploaded

    def _read_manifest(self) -> dict[str, Any]:
        """Read the current manifest from S3 (returns {} if missing or stale)."""
        key = self.manifest_key
        try:
            if self._using_s3fs:
                try:
                    content = self.client.cat(f"{self.bucket}/{key}")  # type: ignore[attr-defined]
                    return json.loads(content.decode())
                except FileNotFoundError:
                    return {}
            else:
                resp = self.client.get_object(Bucket=self.bucket, Key=key)
                body = resp["Body"].read()
                return json.loads(body.decode())
        except Exception:
            return {}

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        key = self.manifest_key
        content = json.dumps(manifest, indent=2).encode()
        try:
            if self._using_s3fs:
                self.client.pipe(  # type: ignore[attr-defined]
                    f"{self.bucket}/{key}", content
                )
            else:
                self.client.put_object(Bucket=self.bucket, Key=key, Body=content)
            logger.info("manifest updated: s3://%s/%s", self.bucket, key)
        except Exception as exc:
            logger.warning("failed to write manifest: %s", exc)


# ---------------------------------------------------------------------------
# CloudRestore — pull the latest snapshot from S3
# ---------------------------------------------------------------------------

class CloudRestore:
    """
    On startup, restore DuckDB files from the latest S3 snapshot.

    Precedence:
      1. If a local .duckdb file already exists and is non-empty, skip restore
         (local state is newer than anything in the cloud).
      2. Otherwise download the latest snapshot for each database from S3.

    This makes the daemon stateless: it always boots from the latest available
    state regardless of whether it was restarted on the same machine or a new one.
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "signal-engine/",
        manifest_key: str | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.rstrip("/") + "/"
        self.manifest_key = manifest_key or f"{self.prefix}manifest.json"
        self._client = None
        self._using_s3fs = False

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = _s3_client()
            self._using_s3fs = hasattr(self._client, "pipe")
        return self._client

    def restore_all(
        self,
        local_path: Path,
        db_names: list[str] | None = None,
    ) -> dict[str, str]:
        """
        Restore the latest snapshot of each database from S3.

        Args:
            local_path:  directory to write the restored .duckdb files.
            db_names:    list of filenames to restore; defaults to ``SNAPSHOT_DBS``.

        Returns ``{db_name: local_path}`` for every successfully restored file.
        """
        db_names = db_names or SNAPSHOT_DBS
        manifest = self._read_manifest()
        restored: dict[str, str] = {}

        for db_name in db_names:
            local = local_path / db_name
            # Skip if local file exists and is non-empty (local is newer).
            if local.exists() and local.stat().st_size > 0:
                logger.debug(
                    "skipping restore for %s (local file exists, %d bytes)",
                    db_name, local.stat().st_size,
                )
                continue

            entry = manifest.get(db_name)
            if not entry:
                logger.debug("no manifest entry for %s; skipping restore", db_name)
                continue

            key = entry.get("key", "")
            if not key:
                logger.debug("empty S3 key for %s; skipping restore", db_name)
                continue

            try:
                local.parent.mkdir(parents=True, exist_ok=True)
                tmp = local.with_suffix(".tmp")

                if self._using_s3fs:
                    data = self.client.cat(f"{self.bucket}/{key}")  # type: ignore[attr-defined]
                    tmp.write_bytes(data)
                else:
                    self.client.download_file(self.bucket, key, str(tmp))

                tmp.replace(local)  # atomic on POSIX
                logger.info(
                    "restored: s3://%s/%s -> %s (%d bytes)",
                    self.bucket, key, local, local.stat().st_size,
                )
                restored[db_name] = str(local)
            except Exception as exc:
                logger.warning("failed to restore %s from %s: %s", db_name, key, exc)

        return restored

    def _read_manifest(self) -> dict[str, Any]:
        key = self.manifest_key
        try:
            if self._using_s3fs:
                try:
                    content = self.client.cat(f"{self.bucket}/{key}")  # type: ignore[attr-defined]
                    return json.loads(content.decode())
                except FileNotFoundError:
                    return {}
            else:
                resp = self.client.get_object(Bucket=self.bucket, Key=key)
                body = resp["Body"].read()
                return json.loads(body.decode())
        except Exception:
            return {}


# ---------------------------------------------------------------------------
# Convenience: hourly snapshot helper (call from the daemon scheduler)
# ---------------------------------------------------------------------------

def hourly_snapshot(
    local_path: Path,
    db_names: list[str] | None = None,
    bucket: str | None = None,
    prefix: str = "signal-engine/",
) -> dict[str, str] | None:
    """
    Run one hourly snapshot if ``CLOUD_SYNC_ENABLED=true`` and ``AWS_BUCKET`` is set.

    Returns None if cloud sync is disabled or the bucket env var is absent;
    returns the snapshot result dict otherwise.
    """
    if os.environ.get("CLOUD_SYNC_ENABLED", "").lower() not in ("1", "true", "yes"):
        logger.debug("CLOUD_SYNC_ENABLED not set; skipping snapshot")
        return None

    bucket = bucket or os.environ.get("AWS_BUCKET") or os.environ.get("S3_BUCKET")
    if not bucket:
        logger.warning("AWS_BUCKET / S3_BUCKET env var not set; skipping snapshot")
        return None

    sync = S3Sync(bucket=bucket, prefix=prefix)
    return sync.snapshot(local_path=local_path, db_names=db_names)


def restore_on_startup(
    local_path: Path,
    db_names: list[str] | None = None,
    bucket: str | None = None,
    prefix: str = "signal-engine/",
) -> dict[str, str]:
    """
    Restore from S3 on process startup if ``CLOUD_SYNC_ENABLED=true``.

    Safe to call unconditionally: it only restores if the env var is set.
    """
    if os.environ.get("CLOUD_SYNC_ENABLED", "").lower() not in ("1", "true", "yes"):
        return {}

    bucket = bucket or os.environ.get("AWS_BUCKET") or os.environ.get("S3_BUCKET")
    if not bucket:
        return {}

    restore = CloudRestore(bucket=bucket, prefix=prefix)
    return restore.restore_all(local_path=local_path, db_names=db_names)
