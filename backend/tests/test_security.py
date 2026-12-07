"""Tests for PathGuard allowlists, traversal rejection, and non-destructive output rules."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from portrait_craft.api.app import create_app
from portrait_craft.core.security import (
    PathGuard,
    PathSecurityError,
    is_network_or_device_path,
)
from portrait_craft.runtime import create_container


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
        pass
    else:
        with pytest.raises(PathSecurityError):
            guard.validate_read_path(link)


def test_path_guard_blocks_network_unc_and_device_paths_before_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbid_os_touch(self: Path, *args: object, **kwargs: object) -> object:
        pytest.fail(f"OS filesystem touch attempted on unsafe path: {self}")

    monkeypatch.setattr(Path, "resolve", forbid_os_touch)
    monkeypatch.setattr(Path, "exists", forbid_os_touch)

    guard = PathGuard()  # Default Tauri mode with no read_roots configured
    unsafe_paths = [
        r"\\attacker\share\ref.jpg",
        "//attacker/share/ref.jpg",
        r"\\?\UNC\attacker\share\ref.jpg",
        r"\\.\PhysicalDrive0",
        r"\??\UNC\attacker\share\ref.jpg",
        "smb://attacker/share/ref.jpg",
        "file://attacker/share/ref.jpg",
    ]
    for raw in unsafe_paths:
        assert is_network_or_device_path(raw) is True
        with pytest.raises(PathSecurityError):
            guard.validate_readable_path(raw, must_exist=True, expect_dir=False)


def test_api_rejects_network_color_match_paths_and_clears_nonportable_files(tmp_path: Path) -> None:
    from PIL import Image

    photo = tmp_path / "portrait.jpg"
    ref_local = tmp_path / "local_ref.jpg"
    Image.new("RGB", (64, 64), (180, 140, 120)).save(photo)
    Image.new("RGB", (64, 64), (160, 130, 110)).save(ref_local)

    container = create_container(
        asset_dir=tmp_path / "assets",
        review_dir=tmp_path / "reviews",
    )
    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        for bad_ref in [r"\\attacker\share\ref.jpg", "//attacker/share/ref.jpg", "smb://attacker/share/ref.jpg"]:
            recipe_resp = client.post(
                "/edit/recipe",
                json={
                    "preset": "studio_portrait",
                    "color_match": {"reference_path": bad_ref, "strength": 0.0, "method": "reinhard"},
                },
            )
            assert recipe_resp.status_code == 403
            assert "Network, UNC" in recipe_resp.json()["detail"]

            preview_resp = client.post(
                "/edit/preview",
                json={
                    "input_path": str(photo),
                    "preset": "studio_portrait",
                    "color_match": {"reference_path": bad_ref, "strength": 0.8, "method": "reinhard"},
                },
            )
            assert preview_resp.status_code == 403
            assert "Network, UNC" in preview_resp.json()["detail"]

        missing_local = str(tmp_path / "from_other_machine.jpg")
        sanitized = client.post(
            "/edit/recipe",
            json={
                "preset": "studio_portrait",
                "color_match": {"reference_path": missing_local, "strength": 0.8, "method": "reinhard"},
            },
        )
        assert sanitized.status_code == 200
        assert sanitized.json()["color_match"] is None

        kept = client.post(
            "/edit/recipe",
            json={
                "preset": "studio_portrait",
                "color_match": {"reference_path": str(ref_local), "strength": 0.8, "method": "reinhard"},
            },
        )
        assert kept.status_code == 200
        assert kept.json()["color_match"]["reference_path"] == str(ref_local)
