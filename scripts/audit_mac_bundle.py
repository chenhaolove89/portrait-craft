"""Validate the arm64 deployment targets inside a signed PyInstaller one-file bundle."""

from __future__ import annotations

import argparse
import plistlib
import struct
from pathlib import Path

ARM64 = 0x0100000C
LC_BUILD_VERSION = 0x32
LC_VERSION_MIN_MACOSX = 0x24


def minimum_macos(image: bytes) -> tuple[int, int, int]:
    """Read only Mach-O headers. A wheel's platform tag can understate the linked system version."""
    if image[:4] in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        fmt = struct.Struct(">IIQQII" if image[3] == 0xBF else ">IIIII")
        for i in range(struct.unpack_from(">I", image, 4)[0]):
            cpu, _, offset, size, *_ = fmt.unpack_from(image, 8 + i * fmt.size)
            if cpu == ARM64:
                image = image[offset:offset + size]
                break
    if image[:4] != b"\xcf\xfa\xed\xfe" or struct.unpack_from("<I", image, 4)[0] != ARM64:
        raise ValueError("Missing arm64 Mach-O slice")
    count, length = struct.unpack_from("<II", image, 16)
    pos = 32
    for _ in range(count):
        cmd, size = struct.unpack_from("<II", image, pos)
        if size < 8 or pos + size > min(32 + length, len(image)):
            raise ValueError("Invalid Mach-O load command")
        if cmd == LC_BUILD_VERSION and size >= 24:
            platform, version = struct.unpack_from("<II", image, pos + 8)
            if platform != 1:
                raise ValueError("Expected a macOS binary")
        elif cmd == LC_VERSION_MIN_MACOSX and size >= 16:
            version = struct.unpack_from("<I", image, pos + 8)[0]
        else:
            pos += size
            continue
        return version >> 16, (version >> 8) & 255, version & 255
    raise ValueError("Missing macOS deployment target")


def inspect_app(app: Path) -> dict[str, tuple[int, int, int]]:
    from PyInstaller.archive.readers import CArchiveReader

    contents = app / "Contents"
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    target = tuple(map(int, info["LSMinimumSystemVersion"].split(".")))
    if len(target) not in (2, 3):
        raise ValueError("Invalid LSMinimumSystemVersion")
    target += (0,) * (3 - len(target))
    binaries = contents / "MacOS"
    engine = binaries / "portrait-craft-backend"
    checked = {}

    def check(name: str, data: bytes) -> None:
        try:
            checked[name] = minimum_macos(data)
        except (ValueError, struct.error) as exc:
            raise ValueError(f"{name}: {exc}") from exc

    for name in (info["CFBundleExecutable"], engine.name, "portrait-craft-tsnet"):
        with (binaries / name).open("rb") as stream:
            check(name, stream.read(1024 * 1024))
    archive = CArchiveReader(str(engine))
    for key, entry in archive.toc.items():
        if entry[-1] == "b" or key.endswith((".so", ".dylib")):
            check(key, archive.extract(key))
    if not any(name.endswith("libonnxruntime_mlx_ep.dylib") for name in checked):
        raise ValueError("Missing MLX runtime in signed backend")
    incompatible = {key: v for key, v in checked.items() if v > target}
    if incompatible:
        raise ValueError(f"Native components newer than LSMinimumSystemVersion {target}: {incompatible}")
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    versions = inspect_app(parser.parse_args().app)
    print(f"Verified {len(versions)} arm64 components. Highest minimum macOS: {max(versions.values())}")
