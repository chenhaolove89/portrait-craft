"""Check arm64 deployment metadata without requiring a macOS toolchain."""

import struct
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import audit_mac_bundle

    return audit_mac_bundle


def _thin(command: bytes, cpu: int = 0x0100000C) -> bytes:
    return struct.pack("<8I", 0xFEEDFACF, cpu, 0, 6, 1, len(command), 0, 0) + command


def test_linked_target_can_be_higher_than_wheel_platform(audit):
    target = _thin(struct.pack("<6I", 0x32, 24, 1, 0x0E0500, 0x0F0000, 0))
    assert audit.minimum_macos(target) == (14, 5, 0)
    assert audit.minimum_macos(_thin(struct.pack("<4I", 0x24, 16, 0x0B0102, 0))) == (11, 1, 2)
    # The x86_64 and arm64 deployment targets need not match in a universal wheel.
    fat = struct.pack(">II", 0xCAFEBABE, 2)
    fat += struct.pack(">5I", 0x01000007, 0, 48, 16, 0) + struct.pack(">5I", audit.ARM64, 0, 64, len(target), 0)
    assert audit.minimum_macos(fat + bytes(16) + target) == (14, 5, 0)


@pytest.mark.parametrize("image", [
    b"not a binary", _thin(bytes(16), cpu=0x01000007), _thin(bytes(8)),
    _thin(struct.pack("<6I", 0x32, 24, 2, 0x0E0000, 0, 0)),
    _thin(struct.pack("<2I", 0x32, 24)), _thin(struct.pack("<2I", 1, 8)),
])
def test_missing_or_incompatible_mach_headers_fail(audit, image):
    with pytest.raises(ValueError):
        audit.minimum_macos(image)


@pytest.mark.parametrize(("os_version", "arch", "gb", "choice", "expected"), [
    ("13.6.1", "arm64", 32, "auto", None),
    ("14.0", "arm64", 16, "auto", None),
    ("14.4.1", "arm64", 32, "auto", None),
    ("14.5", "arm64", 16, "auto", "pro"),
    ("14.5.1", "arm64", 24, "auto", "pro_max"),
    ("14.7.2", "arm64", 32, "auto", "ultra"),
    ("15.0", "x86_64", 32, "auto", None),
    ("15.0", "arm64", 8, "auto", None),
    ("15.1", "arm64", 12, "pro", None),
    ("15.8.3", "arm64", 16, "pro", "pro"),
    ("15.8.3", "arm64", 23, "pro_max", None),
    ("15.8.3", "arm64", 24, "pro_max", "pro_max"),
    ("15.8.3", "arm64", 31, "ultra", None),
    ("26.1", "arm64", 32, "ultra", "ultra"),
    ("26.1", "arm64", 64, "pro", "pro"),
    ("26.7.3", "arm64", 64, "bad", None),
])
def test_launcher_checks_system_and_unified_memory(tmp_path, os_version, arch, gb, choice, expected):
    import os
    import shutil
    import subprocess

    if os.name == "nt":
        bash = Path(os.getenv("PROGRAMFILES", "C:/Program Files")) / "Git/bin/bash.exe"
        if not bash.is_file():
            pytest.skip("Run the Finder script with Git Bash on Windows")
    else:
        bash = shutil.which("bash")
        if not bash:
            pytest.skip("bash is unavailable")
    command = tmp_path / "Check AI Models.command"
    source = Path(__file__).resolve().parents[2] / "scripts/check_mac_models.command"
    command.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))
    (tmp_path / "Desktop").mkdir()
    binary = tmp_path / "已安装 应用.app/Contents/MacOS/portrait-craft-backend"
    binary.parent.mkdir(parents=True)
    binary.write_text(
        '#!/bin/bash\necho "$@" >> "$HOME/calls"\necho "{}" > "${!#}"\ntouch "$(dirname "${!#}")/private.png"\n',
        encoding="utf-8", newline="\n",
    )
    binary.chmod(0o755)
    wrapper = """
export HOME="$PWD" PC_TEST_APP="$PWD/已安装 应用.app"
uname() { if [ "$1" = "-s" ]; then echo Darwin; else echo "$HOST_ARCH"; fi; }
sw_vers() { echo "$OS_VERSION"; }
sysctl() { echo "$((MEM_GB * 1073741824))"; }
open() { test -d "$1"; }
if ! command -v zip >/dev/null; then
  zip() {
    test "$1 $2 $4 $5" = "-q -X builtin.json models.json" && test "$#" = 5 && touch "$3"
  }
fi
source "./Check AI Models.command" "$ARG"
"""
    run = subprocess.run(
        [str(bash), "-c", wrapper], cwd=tmp_path, timeout=15, capture_output=True,
        env={**os.environ, "HOST_ARCH": arch, "OS_VERSION": os_version, "MEM_GB": str(gb), "ARG": choice},
    )
    capture = tmp_path / "calls"
    if expected is None:
        assert run.returncode == 2 and not capture.exists(), (run.stdout, run.stderr)
    else:
        assert run.returncode == 0, (run.stdout, run.stderr)
        benchmark, check = capture.read_text(encoding="utf-8").splitlines()
        archive, = (tmp_path / "Desktop").rglob(f"Portrait-Craft-{expected}.zip")
        if os.name != "nt" and shutil.which("zip"):
            import zipfile

            with zipfile.ZipFile(archive) as result:
                assert sorted(result.namelist()) == ["builtin.json", "models.json"]
        assert benchmark.startswith("--apple-benchmark --mlx --fixed-crops")
        assert check.startswith(f"--apple-model-check --tier {expected} --cycles 2 --device-check --save-samples")
