"""Private original-byte storage with server-side streaming fingerprint verification."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Protocol
from urllib.parse import urlparse
from uuid import uuid4


class OriginalStorageError(RuntimeError):
    """The configured private object store could not complete an operation."""


class OriginalTooLargeError(OriginalStorageError):
    """The actual byte stream exceeds the configured original size limit."""


@dataclass(frozen=True)
class StoredOriginal:
    key: str
    size: int
    sha256: str


class OriginalStorage(Protocol):
    def put(self, key: str, stream: BinaryIO, *, max_bytes: int) -> StoredOriginal: ...

    def get(self, key: str) -> BinaryIO: ...

    def delete(self, key: str) -> None: ...


def _safe_key(key: str) -> str:
    path = PurePosixPath(key)
    if (not key or path.is_absolute() or any(part in {"", ".", ".."} for part in key.split("/"))
            or "\\" in key or "\x00" in key):
        raise ValueError("An original object key must be a safe relative path.")
    return path.as_posix()


class _FingerprintReader:
    """A synchronous file-like reader for boto3, including an actual-byte limit."""

    def __init__(self, stream: BinaryIO, max_bytes: int) -> None:
        self.stream = stream
        self.max_bytes = max_bytes
        self.digest = hashlib.sha256()
        self.size = 0

    def read(self, size: int = -1) -> bytes:
        request = size if size >= 0 else self.max_bytes - self.size + 1
        chunk = self.stream.read(min(request, self.max_bytes - self.size + 1))
        self.size += len(chunk)
        if self.size > self.max_bytes:
            raise OriginalTooLargeError(
                f"Original bytes exceed the {self.max_bytes}-byte upload limit.",
            )
        self.digest.update(chunk)
        return chunk


class LocalOriginalStore:
    """Development/self-hosted storage outside the public static directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve(strict=False)
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.root.is_dir():
            raise ValueError("The original object directory must be a directory.")

    def _path(self, key: str) -> Path:
        candidate = (self.root / _safe_key(key)).resolve(strict=False)
        if not candidate.is_relative_to(self.root):
            raise ValueError("The original object path escapes the private storage root.")
        return candidate

    def put(self, key: str, stream: BinaryIO, *, max_bytes: int) -> StoredOriginal:
        destination = self._path(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.uploading")
        digest = hashlib.sha256()
        size = 0
        try:
            with temporary.open("xb") as output:
                while True:
                    chunk = stream.read(min(1024 * 1024, max_bytes - size + 1))
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > max_bytes:
                        raise OriginalTooLargeError(
                            f"Original bytes exceed the {max_bytes}-byte upload limit.",
                        )
                    digest.update(chunk)
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            # A bound original is immutable. Concurrent uploads use unique staging IDs;
            # the database identity check decides which one can be attached.
            os.replace(temporary, destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return StoredOriginal(key=key, size=size, sha256=digest.hexdigest())

    def get(self, key: str) -> BinaryIO:
        return self._path(key).open("rb")

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


class S3OriginalStore:
    """S3-compatible private storage; credentials come from boto3's standard chain."""

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "portrait-craft",
        region: str | None = None,
        endpoint_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        if not bucket or len(bucket) > 63:
            raise ValueError("A valid S3 bucket name is required.")
        if endpoint_url:
            endpoint = urlparse(endpoint_url)
            local = endpoint.hostname in {"localhost", "127.0.0.1", "::1"}
            if endpoint.scheme not in {"http", "https"} or (endpoint.scheme == "http" and not local):
                raise ValueError("Non-loopback S3 endpoints must use HTTPS.")
            if endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
                raise ValueError("S3 endpoint credentials and query parameters are not accepted.")
        self.bucket = bucket
        self.prefix = _safe_key(prefix).strip("/") if prefix else ""
        if client is None:
            try:
                import boto3
            except ImportError as exc:
                raise OriginalStorageError("Install the object-storage dependencies for S3 support.") from exc
            client = boto3.client("s3", region_name=region, endpoint_url=endpoint_url)
        self.client = client

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{_safe_key(key)}" if self.prefix else _safe_key(key)

    def put(self, key: str, stream: BinaryIO, *, max_bytes: int) -> StoredOriginal:
        reader = _FingerprintReader(stream, max_bytes)
        object_key = self._key(key)
        try:
            self.client.upload_fileobj(
                reader, self.bucket, object_key,
                ExtraArgs={"ContentType": "application/octet-stream"},
            )
        except Exception as exc:
            if isinstance(exc, OriginalTooLargeError):
                raise
            raise OriginalStorageError(f"S3 original upload failed: {exc}") from exc
        return StoredOriginal(key=key, size=reader.size, sha256=reader.digest.hexdigest())

    def get(self, key: str) -> BinaryIO:
        try:
            return self.client.get_object(Bucket=self.bucket, Key=self._key(key))["Body"]
        except Exception as exc:
            raise OriginalStorageError(f"S3 original download failed: {exc}") from exc

    def delete(self, key: str) -> None:
        try:
            self.client.delete_object(Bucket=self.bucket, Key=self._key(key))
        except Exception as exc:
            raise OriginalStorageError(f"S3 original cleanup failed: {exc}") from exc
