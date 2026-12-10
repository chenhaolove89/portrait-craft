"""Filesystem guardrails and network-administration security boundaries."""

from __future__ import annotations

import ipaddress
import ntpath
import os
import re
from collections.abc import Iterable
from pathlib import Path

_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]{1,}:")


def is_network_or_device_path(raw_path: str | Path) -> bool:
    """Detect UNC shares, Windows device namespaces, and network URI schemes before OS resolution."""
    text = str(raw_path).strip()
    if not text:
        return False
    if _URL_SCHEME_RE.match(text):
        return True
    normalized = text.replace("/", "\\")
    if normalized.startswith("\\\\") or normalized.startswith("\\??\\"):
        return True
    drive, _ = ntpath.splitdrive(normalized)
    return drive.startswith("\\\\")


def is_loopback_host(host: str) -> bool:
    """Recognize direct loopback names without trusting proxy-supplied forwarding headers."""
    candidate = host.strip()
    if candidate.lower() == "localhost":
        return True
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return False


def resolve_admin_token_requirement(required: bool | None, token: str | None) -> bool:
    """Resolve the protected-admin mode and reject missing or short secrets."""
    if required is None:
        configured = os.getenv("PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN", "").strip().lower()
        if configured in {"1", "true", "yes", "on"}:
            required = True
        elif configured in {"", "0", "false", "no", "off"}:
            required = False
        else:
            raise ValueError(
                "PORTRAIT_CRAFT_REQUIRE_ADMIN_TOKEN must be true/false, 1/0, yes/no, or on/off.",
            )
    if required and (token is None or len(token) < 32):
        raise ValueError(
            "Protected administration requires PORTRAIT_CRAFT_REVIEW_ADMIN_TOKEN "
            "with at least 32 characters.",
        )
    return required


class PathSecurityError(PermissionError):
    """Raised when a path violates root allowlists or non-destructive output rules."""


def _normalize_roots(roots: Iterable[str | Path] | None) -> list[Path]:
    if not roots:
        return []
    return [Path(root).expanduser().resolve(strict=False) for root in roots]


def _is_within_any(candidate: Path, roots: list[Path]) -> bool:
    return any(candidate == root or candidate.is_relative_to(root) for root in roots)


class PathGuard:
    """Enforces read/write root allowlists, symlink checks, and non-destructive output rules."""

    def __init__(
        self,
        read_roots: Iterable[str | Path] | None = None,
        write_roots: Iterable[str | Path] | None = None,
    ) -> None:
        self.read_roots: list[Path] = _normalize_roots(read_roots)
        self.write_roots: list[Path] = _normalize_roots(write_roots)

    def resolve_safe(self, raw_path: str | Path) -> Path:
        """Expand and resolve a path including symlinks and relative segments."""
        if not str(raw_path).strip():
            raise PathSecurityError("Path must not be empty.")
        if is_network_or_device_path(raw_path):
            raise PathSecurityError(
                "Network, UNC, and device paths are not permitted. Select a local file."
            )
        resolved = Path(raw_path).expanduser().resolve(strict=False)
        if is_network_or_device_path(resolved):
            raise PathSecurityError(
                "Resolved target points to a network, UNC, or device path, which is not permitted."
            )
        return resolved

    def validate_read_path(
        self,
        raw_path: str | Path,
        *,
        must_exist: bool = False,
        expect_dir: bool | None = None,
        include_write_roots: bool = False,
    ) -> Path:
        """Validate a read path against read_roots and optional existence checks."""
        resolved = self.resolve_safe(raw_path)
        allowed_roots = [
            *self.read_roots,
            *(self.write_roots if include_write_roots else []),
        ]
        if allowed_roots and not _is_within_any(resolved, allowed_roots):
            raise PathSecurityError(
                f"Read path '{resolved}' is outside allowed read_roots: {self.read_roots}"
            )
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"Input path does not exist: {resolved}")
        if expect_dir is True and resolved.exists() and not resolved.is_dir():
            raise NotADirectoryError(f"Expected directory but got file: {resolved}")
        if expect_dir is False and resolved.exists() and not resolved.is_file():
            raise IsADirectoryError(f"Expected file but got directory: {resolved}")
        return resolved

    def validate_readable_path(
        self,
        raw_path: str | Path,
        *,
        must_exist: bool = False,
        expect_dir: bool | None = None,
    ) -> Path:
        """Read camera originals or explicitly managed output/capture files, never other paths."""
        return self.validate_read_path(
            raw_path,
            must_exist=must_exist,
            expect_dir=expect_dir,
            include_write_roots=True,
        )

    def validate_write_path(self, raw_path: str | Path) -> Path:
        """Validate a write path against configured write_roots."""
        resolved = self.resolve_safe(raw_path)
        if self.write_roots and not _is_within_any(resolved, self.write_roots):
            raise PathSecurityError(
                f"Write path '{resolved}' is outside allowed write_roots: {self.write_roots}"
            )
        return resolved

    def ensure_non_destructive_batch(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
    ) -> tuple[Path, Path]:
        """Validate batch input/output directories and refuse in-place overwrites."""
        src = self.validate_readable_path(input_dir, must_exist=True, expect_dir=True)
        dst = self.validate_write_path(output_dir)

        if dst == src or dst.is_relative_to(src):
            raise PathSecurityError(
                f"Refusing in-place overwrite: output_dir '{dst}' cannot equal or reside inside "
                f"input_dir '{src}'."
            )
        return src, dst

    def ensure_non_destructive_file(
        self,
        input_file: str | Path,
        output_dir: str | Path,
    ) -> tuple[Path, Path]:
        """Validate single-image input file and output directory without in-place writes."""
        src = self.validate_readable_path(input_file, must_exist=True, expect_dir=False)
        dst = self.validate_write_path(output_dir)

        if dst == src.parent or dst.is_relative_to(src.parent):
            raise PathSecurityError(
                f"Refusing in-place overwrite: output_dir '{dst}' cannot equal or reside inside "
                f"source directory '{src.parent}'."
            )
        return src, dst

    def resolve_source_keys(self, source_paths: Iterable[str | Path]) -> frozenset[str]:
        """Resolve and case-fold a batch of source paths once for O(1) collision checks."""
        return frozenset(str(self.resolve_safe(src)).casefold() for src in source_paths)

    def assert_target_not_source(
        self,
        target_path: str | Path,
        source_paths: Iterable[str | Path],
        *,
        resolved_source_keys: frozenset[str] | None = None,
    ) -> Path:
        """Ensure an exact target file never overwrites any known source original."""
        target = self.validate_write_path(target_path)
        target_key = str(target).casefold()
        source_keys = (
            resolved_source_keys
            if resolved_source_keys is not None
            else self.resolve_source_keys(source_paths)
        )
        if target_key in source_keys:
            raise PathSecurityError(
                f"Refusing to overwrite original source image: '{target}'"
            )
        return target
