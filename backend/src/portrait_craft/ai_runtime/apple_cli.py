"""Native Apple Silicon command-line runtime discovery without launching user executables."""

from __future__ import annotations

import os
import platform
import struct
from pathlib import Path
from typing import BinaryIO

APPLE_RUNTIME_DIRS = (Path("runtime/metal"), Path("."), Path("bin"))
_ARM64 = 0x0100000C


def _compatible_slice(file: BinaryIO, offset: int, host: int) -> bool:
    file.seek(offset)
    magic, cpu, _, kind, commands, size, _, _ = struct.unpack("<8I", file.read(32))
    if magic != 0xFEEDFACF or cpu != _ARM64 or kind != 2 or size > (1 << 20):
        return False
    end = file.tell() + size
    for _ in range(commands):
        start = file.tell()
        command, length = struct.unpack("<2I", file.read(8))
        if length < 8 or start + length > end:
            return False
        if command == 0x32 and length >= 24:  # LC_BUILD_VERSION
            target, minimum = struct.unpack("<2I", file.read(8))
            return target == 1 and minimum <= host
        if command == 0x24 and length >= 16:  # LC_VERSION_MIN_MACOSX
            return struct.unpack("<I", file.read(4))[0] <= host
        file.seek(start + length)
    return False


def compatible_apple_cli(path: Path) -> bool:
    """Accept an executable arm64 macOS slice that supports this OS, including universal apps."""
    if not path.is_file() or not os.access(path, os.X_OK):
        return False
    try:
        version = [int(part) for part in platform.mac_ver()[0].split(".")]
        major, minor, patch = (version + [0, 0])[:3]
        host = (major << 16) | (minor << 8) | patch
        with path.open("rb") as file:
            magic, slices = struct.unpack(">2I", file.read(8))
            if magic not in (0xCAFEBABE, 0xCAFEBABF):
                return _compatible_slice(file, 0, host)
            if not 1 <= slices <= 64:
                return False
            layout = struct.Struct(">IIQQII" if magic == 0xCAFEBABF else ">5I")
            for _ in range(slices):
                cpu, _, offset, *_ = layout.unpack(file.read(layout.size))
                if cpu == _ARM64:
                    return _compatible_slice(file, offset, host)
    except (OSError, ValueError, OverflowError, struct.error):
        return False
    return False
