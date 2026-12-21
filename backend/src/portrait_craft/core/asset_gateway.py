"""Unified AssetRef resolution and content-addressed chunked upload gateway.

Bridges all three Portrait Craft deployment topologies through a single asset contract:
  - `local_path`: same-machine desktop sidecar / local path via PathGuard
  - `nas_path`: LAN RTX 5090 workstation reading zero-copy SMB/NFS studio shares
  - `object_key`: remote thin-client / cloud SaaS uploading 2K proxies or selected RAW originals
                  with SHA-256 instant deduplication and S3/local backing storage.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from portrait_craft.core.original_storage import LocalOriginalStore, OriginalStorage
from portrait_craft.core.security import PathGuard, PathSecurityError

AssetKind = Literal["local_path", "nas_path", "object_key"]
AssetVariant = Literal["proxy_2k", "original"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MOUNT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_SAFE_EXT_RE = re.compile(r"^\.[a-z0-9]{1,8}$")

MAX_ASSET_UPLOAD_BYTES = 256 * 1024 * 1024  # 256 MiB per RAW/TIFF original
DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024
MIN_CHUNK_BYTES = 64 * 1024
MAX_CHUNK_BYTES = 16 * 1024 * 1024
UPLOAD_SESSION_TTL_SECONDS = 3600


class AssetGatewayError(ValueError):
    """Raised when an asset upload, mount lookup, or reference validation fails."""


class AssetNotFoundError(FileNotFoundError):
    """Raised when an uploaded asset or upload session does not exist."""


class AssetRef(BaseModel):
    """Transport-agnostic image reference accepted across local, LAN 5090, and cloud servers."""

    model_config = ConfigDict(extra="forbid")

    kind: AssetKind
    path: str | None = Field(default=None, max_length=4096)
    nas_mount: str | None = Field(default=None, max_length=64)
    rel_path: str | None = Field(default=None, max_length=2048)
    asset_id: str | None = Field(default=None, max_length=64)
    variant: AssetVariant = "original"

    @model_validator(mode="after")
    def _validate_by_kind(self) -> AssetRef:
        if self.kind == "local_path":
            if not (self.path and self.path.strip()):
                raise ValueError("local_path AssetRef requires non-empty `path`.")
        elif self.kind == "nas_path":
            if not (self.nas_mount and _MOUNT_NAME_RE.fullmatch(self.nas_mount.strip())):
                raise ValueError("nas_path AssetRef requires a valid `nas_mount` identifier.")
            if not (self.rel_path and self.rel_path.strip()):
                raise ValueError("nas_path AssetRef requires a non-empty relative `rel_path`.")
        elif self.kind == "object_key":
            cleaned = (self.asset_id or "").strip().lower()
            if cleaned.startswith("sha256:"):
                cleaned = cleaned[len("sha256:") :]
            if not _SHA256_RE.fullmatch(cleaned):
                raise ValueError("object_key AssetRef requires a 64-char hex SHA-256 `asset_id`.")
            self.asset_id = cleaned
        return self


class AssetRecord(BaseModel):
    """Metadata persisted for a content-addressed uploaded asset."""

    model_config = ConfigDict(extra="forbid")

    asset_id: str
    variant: AssetVariant
    filename: str
    extension: str
    size_bytes: int
    storage_key: str
    created_at: float


class AssetUploadInitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255)
    total_bytes: int = Field(ge=1, le=MAX_ASSET_UPLOAD_BYTES)
    variant: AssetVariant = "proxy_2k"
    sha256: str | None = Field(default=None, max_length=71)
    chunk_size: int = Field(default=DEFAULT_CHUNK_BYTES, ge=MIN_CHUNK_BYTES, le=MAX_CHUNK_BYTES)


class AssetUploadInitResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    already_exists: bool
    upload_id: str | None = None
    chunk_size: int = DEFAULT_CHUNK_BYTES
    total_chunks: int = 0
    asset: AssetRef | None = None
    record: AssetRecord | None = None


class AssetUploadCompleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_sha256: str | None = Field(default=None, max_length=71)


class AssetUploadCompleteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset: AssetRef
    record: AssetRecord


def parse_nas_mounts_env(raw: str | None = None) -> dict[str, Path]:
    """Parse `PORTRAIT_CRAFT_NAS_MOUNTS` (`mount_a=/mnt/a;mount_b=/mnt/b`) into resolved roots."""
    text = raw if raw is not None else os.getenv("PORTRAIT_CRAFT_NAS_MOUNTS", "")
    mounts: dict[str, Path] = {}
    for entry in re.split(r"[;,]", text):
        item = entry.strip()
        if not item or "=" not in item:
            continue
        name, raw_root = item.split("=", 1)
        clean_name = name.strip()
        clean_root = raw_root.strip()
        if not clean_name or not clean_root or not _MOUNT_NAME_RE.fullmatch(clean_name):
            continue
        mounts[clean_name] = Path(clean_root).expanduser().resolve(strict=False)
    return mounts


def _normalize_sha256(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if cleaned.startswith("sha256:"):
        cleaned = cleaned[len("sha256:") :]
    if not cleaned:
        return None
    if not _SHA256_RE.fullmatch(cleaned):
        raise AssetGatewayError("Invalid SHA-256 hex digest.")
    return cleaned


def _safe_extension(filename: str) -> str:
    ext = Path(filename.strip()).suffix.lower()
    if not ext or not _SAFE_EXT_RE.fullmatch(ext):
        raise AssetGatewayError(f"Unsupported or unsafe filename extension: {filename!r}")
    return ext


def _safe_rel_posix_path(rel_path: str) -> PurePosixPath:
    normalized = rel_path.replace("\\", "/").strip()
    if not normalized or normalized.startswith("/") or "\x00" in normalized:
        raise PathSecurityError(f"NAS relative path must not be absolute: {rel_path!r}")
    parts = normalized.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise PathSecurityError(f"NAS relative path escapes mount root: {rel_path!r}")
    return PurePosixPath(*parts)


class AssetGateway:
    """Content-addressed asset storage, chunked upload receiver, and NAS mount resolver."""

    def __init__(
        self,
        root_dir: Path,
        *,
        path_guard: PathGuard,
        storage: OriginalStorage | None = None,
        nas_mounts: dict[str, Path] | None = None,
        allow_local_paths: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir).expanduser().resolve(strict=False)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._staging_dir = self.root_dir / "staging"
        self._cache_dir = self.root_dir / "cache"
        self._index_dir = self.root_dir / "index"
        for sub in (self._staging_dir, self._cache_dir, self._index_dir):
            sub.mkdir(parents=True, exist_ok=True)

        self.path_guard = path_guard
        self.storage: OriginalStorage = storage or LocalOriginalStore(self.root_dir / "objects")
        self.allow_local_paths = allow_local_paths
        self._nas_mounts: dict[str, Path] = (
            {k: Path(v).expanduser().resolve(strict=False) for k, v in nas_mounts.items()}
            if nas_mounts is not None
            else parse_nas_mounts_env()
        )
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def list_nas_mounts(self) -> list[dict[str, Any]]:
        """Expose configured NAS mount aliases (without leaking host absolute paths)."""
        return [
            {"name": name, "available": root.is_dir(), "read_only": True}
            for name, root in sorted(self._nas_mounts.items())
        ]

    def _index_path(self, variant: AssetVariant, asset_id: str) -> Path:
        return self._index_dir / f"{variant}_{asset_id}.json"

    def _storage_key(self, variant: AssetVariant, asset_id: str, ext: str) -> str:
        return f"assets/{variant}/{asset_id[:2]}/{asset_id}{ext}"

    def _cache_path(self, variant: AssetVariant, asset_id: str, ext: str) -> Path:
        return self._cache_dir / f"{variant}_{asset_id}{ext}"

    def get_record(self, asset_id: str, variant: AssetVariant = "original") -> AssetRecord | None:
        clean_id = _normalize_sha256(asset_id)
        if not clean_id:
            return None
        idx = self._index_path(variant, clean_id)
        if not idx.is_file():
            return None
        try:
            return AssetRecord.model_validate_json(idx.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _save_record(self, record: AssetRecord) -> None:
        idx = self._index_path(record.variant, record.asset_id)
        tmp = idx.with_suffix(".tmp")
        tmp.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, idx)

    def _purge_expired_sessions(self) -> None:
        now = time.monotonic()
        expired = [
            uid
            for uid, meta in self._sessions.items()
            if (now - float(meta["updated_at"])) > UPLOAD_SESSION_TTL_SECONDS
        ]
        for uid in expired:
            meta = self._sessions.pop(uid, None)
            if meta:
                shutil.rmtree(Path(meta["dir"]), ignore_errors=True)

    def init_upload(self, req: AssetUploadInitRequest) -> AssetUploadInitResponse:
        ext = _safe_extension(req.filename)
        digest = _normalize_sha256(req.sha256)
        if digest:
            existing = self.get_record(digest, req.variant)
            if existing is not None:
                return AssetUploadInitResponse(
                    already_exists=True,
                    upload_id=None,
                    chunk_size=req.chunk_size,
                    total_chunks=0,
                    asset=AssetRef(kind="object_key", asset_id=digest, variant=req.variant),
                    record=existing,
                )

        total_chunks = max(1, (req.total_bytes + req.chunk_size - 1) // req.chunk_size)
        upload_id = secrets.token_urlsafe(18)
        session_dir = self._staging_dir / upload_id
        session_dir.mkdir(parents=True, exist_ok=True)
        now = time.monotonic()
        with self._lock:
            self._purge_expired_sessions()
            self._sessions[upload_id] = {
                "filename": Path(req.filename).name,
                "extension": ext,
                "total_bytes": req.total_bytes,
                "chunk_size": req.chunk_size,
                "total_chunks": total_chunks,
                "variant": req.variant,
                "expected_sha256": digest,
                "received_chunks": set(),
                "dir": str(session_dir),
                "updated_at": now,
            }
        return AssetUploadInitResponse(
            already_exists=False,
            upload_id=upload_id,
            chunk_size=req.chunk_size,
            total_chunks=total_chunks,
        )

    def write_chunk(self, upload_id: str, chunk_index: int, payload: bytes) -> dict[str, Any]:
        if not _UPLOAD_ID_RE.fullmatch(upload_id):
            raise AssetGatewayError("Invalid upload_id.")
        with self._lock:
            meta = self._sessions.get(upload_id)
            if meta is None:
                raise AssetNotFoundError(f"Upload session '{upload_id}' not found or expired.")
            total_chunks = int(meta["total_chunks"])
            chunk_size = int(meta["chunk_size"])
            session_dir = Path(meta["dir"])
        if chunk_index < 0 or chunk_index >= total_chunks:
            raise AssetGatewayError(f"Chunk index {chunk_index} out of range [0, {total_chunks}).")
        if not payload or len(payload) > chunk_size:
            raise AssetGatewayError(f"Chunk payload size {len(payload)} exceeds chunk_size {chunk_size}.")
        chunk_file = session_dir / f"chunk_{chunk_index:06d}.part"
        chunk_file.write_bytes(payload)
        with self._lock:
            if upload_id in self._sessions:
                self._sessions[upload_id]["received_chunks"].add(chunk_index)
                self._sessions[upload_id]["updated_at"] = time.monotonic()
                received_count = len(self._sessions[upload_id]["received_chunks"])
            else:
                raise AssetNotFoundError(f"Upload session '{upload_id}' was closed concurrently.")
        return {
            "upload_id": upload_id,
            "chunk_index": chunk_index,
            "bytes_written": len(payload),
            "received_chunks": received_count,
            "total_chunks": total_chunks,
        }

    def complete_upload(
        self,
        upload_id: str,
        req: AssetUploadCompleteRequest | None = None,
    ) -> AssetUploadCompleteResponse:
        if not _UPLOAD_ID_RE.fullmatch(upload_id):
            raise AssetGatewayError("Invalid upload_id.")
        with self._lock:
            meta = self._sessions.get(upload_id)
            if meta is None:
                raise AssetNotFoundError(f"Upload session '{upload_id}' not found or expired.")
            total_chunks = int(meta["total_chunks"])
            received = set(meta["received_chunks"])
            if len(received) != total_chunks:
                missing = sorted(set(range(total_chunks)) - received)[:8]
                raise AssetGatewayError(f"Missing chunks before completion: {missing}")
            # Pop session so double-complete cannot race
            meta = self._sessions.pop(upload_id)

        session_dir = Path(meta["dir"])
        assembled = session_dir / "assembled.bin"
        expected = _normalize_sha256(req.expected_sha256 if req else None) or meta["expected_sha256"]
        digest = hashlib.sha256()
        total_written = 0
        try:
            with assembled.open("wb") as out:
                for idx in range(total_chunks):
                    part = session_dir / f"chunk_{idx:06d}.part"
                    data = part.read_bytes()
                    total_written += len(data)
                    if total_written > MAX_ASSET_UPLOAD_BYTES:
                        raise AssetGatewayError("Assembled asset exceeds maximum upload limit.")
                    digest.update(data)
                    out.write(data)

            if total_written != int(meta["total_bytes"]):
                raise AssetGatewayError(
                    f"Assembled byte count {total_written} does not match declared {meta['total_bytes']}."
                )
            actual_sha = digest.hexdigest()
            if expected and actual_sha != expected:
                raise AssetGatewayError(
                    f"SHA-256 mismatch on upload completion: expected {expected}, got {actual_sha}."
                )

            variant: AssetVariant = meta["variant"]
            ext = str(meta["extension"])
            storage_key = self._storage_key(variant, actual_sha, ext)
            with assembled.open("rb") as src_stream:
                self.storage.put(storage_key, src_stream, max_bytes=MAX_ASSET_UPLOAD_BYTES)

            # Warm local read cache directly so immediate preview/export avoids a storage round-trip
            cache_dest = self._cache_path(variant, actual_sha, ext)
            if not cache_dest.is_file():
                tmp_cache = cache_dest.with_suffix(".tmp")
                shutil.copy2(assembled, tmp_cache)
                os.replace(tmp_cache, cache_dest)

            record = AssetRecord(
                asset_id=actual_sha,
                variant=variant,
                filename=str(meta["filename"]),
                extension=ext,
                size_bytes=total_written,
                storage_key=storage_key,
                created_at=time.time(),
            )
            self._save_record(record)
            return AssetUploadCompleteResponse(
                asset=AssetRef(kind="object_key", asset_id=actual_sha, variant=variant),
                record=record,
            )
        finally:
            shutil.rmtree(session_dir, ignore_errors=True)

    def resolve_to_local_path(self, ref: AssetRef | str) -> Path:
        """Resolve any AssetRef (or legacy string path) to a verified readable local Path."""
        if isinstance(ref, str):
            ref = AssetRef(kind="local_path", path=ref)

        if ref.kind == "local_path":
            if not self.allow_local_paths:
                raise PathSecurityError(
                    "Direct local_path access is disabled in remote server mode; use nas_path or object_key."
                )
            assert ref.path is not None
            return self.path_guard.validate_readable_path(ref.path, must_exist=True, expect_dir=False)

        if ref.kind == "nas_path":
            assert ref.nas_mount is not None and ref.rel_path is not None
            mount_root = self._nas_mounts.get(ref.nas_mount)
            if mount_root is None:
                raise PathSecurityError(f"NAS mount '{ref.nas_mount}' is not registered on this server.")
            rel = _safe_rel_posix_path(ref.rel_path)
            resolved_root = mount_root.resolve(strict=False)
            candidate = (resolved_root / Path(*rel.parts)).resolve(strict=False)
            if not candidate.is_relative_to(resolved_root):
                raise PathSecurityError(f"Resolved NAS path escapes mount '{ref.nas_mount}'.")
            if not candidate.is_file():
                raise AssetNotFoundError(f"NAS asset not found: {ref.nas_mount}:{ref.rel_path}")
            return candidate

        # kind == "object_key"
        assert ref.asset_id is not None
        record = self.get_record(ref.asset_id, ref.variant)
        if record is None:
            raise AssetNotFoundError(
                f"Uploaded asset '{ref.asset_id}' (variant={ref.variant}) is not registered."
            )
        cache_path = self._cache_path(record.variant, record.asset_id, record.extension)
        if cache_path.is_file():
            return cache_path
        tmp = cache_path.with_suffix(f".{secrets.token_hex(4)}.tmp")
        try:
            with self.storage.get(record.storage_key) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            os.replace(tmp, cache_path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return cache_path
