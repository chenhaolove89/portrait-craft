"""Tests for PathGuard allowlists, traversal rejection, and non-destructive output rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from portrait_craft.core.security import PathGuard, PathSecurityError


def test_path_guard_enforces_read_and_write_roots(tmp_path: Path) -> None:
    read_root = tmp_path / "photos"
    write_root = tmp_path / "exports"
    outside = tmp_path / "secrets"
    read_root.mkdir()
    write_root.mkdir()
    outside.mkdir()
    (outside / "secret.jpg").write_bytes(b"secret")

    guard = PathGuard(read_roots=[read_root], write_roots=[write_root])

    valid_src = read_root / "shoot1"
    valid_src.mkdir()
    src, dst = guard.ensure_non_destructive_batch(valid_src, write_root / "shoot1_out")
    assert src == valid_src.resolve()
    assert dst == (write_root / "shoot1_out").resolve()

    # Traversal out of read_root must fail
    with pytest.raises(PathSecurityError):
        guard.validate_read_path(read_root / ".." / "secrets" / "secret.jpg")

    # Write outside write_root must fail
    with pytest.raises(PathSecurityError):
        guard.validate_write_path(write_root / ".." / "photos" / "bad.jpg")


def test_path_guard_refuses_inplace_batch_and_single_overwrites(tmp_path: Path) -> None:
    src_dir = tmp_path / "shoot"
    src_dir.mkdir()
    photo = src_dir / "IMG_0001.jpg"
    photo.write_bytes(b"original-bytes")

    guard = PathGuard()

    with pytest.raises(PathSecurityError, match="Refusing in-place overwrite"):
        guard.ensure_non_destructive_batch(src_dir, src_dir)

    with pytest.raises(PathSecurityError, match="Refusing in-place overwrite"):
        guard.ensure_non_destructive_batch(src_dir, src_dir / "nested_out")

    with pytest.raises(PathSecurityError, match="Refusing in-place overwrite"):
        guard.ensure_non_destructive_file(photo, src_dir)

    with pytest.raises(PathSecurityError, match="Refusing to overwrite original"):
        guard.assert_target_not_source(photo, [photo])


def test_path_guard_blocks_symlink_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_root = tmp_path / "allowed"
    outside = tmp_path / "outside"
    read_root.mkdir()
    outside.mkdir()
    target = outside / "private.jpg"
    target.write_bytes(b"private")

    guard = PathGuard(read_roots=[read_root])
    link = read_root / "escape.jpg"

    # Always test resolved-target symlink escape handling regardless of OS symlink privilege
    original_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == link:
            return target
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(PathSecurityError):
        guard.validate_read_path(link)

    # Also test real OS symlink if permitted in current environment
    monkeypatch.undo()
    try:
        link.symlink_to(target)
    except OSError:
        return

    with pytest.raises(PathSecurityError):
        guard.validate_read_path(link)
