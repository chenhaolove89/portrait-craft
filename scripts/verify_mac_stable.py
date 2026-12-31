"""Exercise the app copied from the read-only disk image on an isolated CI host."""

from __future__ import annotations

import json
import platform
import plistlib
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

from verify_mac_preview import exercise_desktop, exercise_engine, launched, run, verify_engine


def verify(path, work):
    mount = work / "mounted"
    app = work / "Portrait Craft Personal.app"
    run("hdiutil", "attach", path, "-readonly", "-nobrowse", "-mountpoint", mount)
    try:
        run("ditto", mount / app.name, app)
    finally:
        run("hdiutil", "detach", mount)
    plist = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    assert plist["LSMinimumSystemVersion"].startswith("14.")
    assert plist["CFBundleIdentifier"] == "dev.portraitcraft.studio"
    version = plist["CFBundleShortVersionString"]
    assert path.name == f"Portrait-Craft-Personal-{version}-arm64.dmg"
    binaries = app / "Contents/MacOS"
    engine = binaries / "portrait-craft-backend"
    bridge = binaries / "portrait-craft-tsnet"
    desktop = binaries / plist["CFBundleExecutable"]
    run("codesign", "--verify", "--deep", "--strict", "--verbose=2", app)
    for binary in (desktop, engine, bridge):
        run("lipo", binary, "-verify_arch", "arm64")
        run("codesign", "--verify", "--strict", binary)
    info = verify_engine(engine, work)
    assert info["version"] == version
    benchmark = work / "benchmark.json"
    run(engine, "--apple-benchmark", "--cpu-only", "--edge", "128", "--runs", "1", "--output", benchmark)
    reference = json.loads(benchmark.read_text())
    assert len(reference["models"]) >= 13 and not reference["issues"] and reference["lut"]["cpu"]
    print("Bundled diagnostics passed on all model references and LUT")
    bridge_info = json.loads(subprocess.check_output([bridge, "--self-test"], timeout=30))
    assert bridge_info["ok"] and bridge_info["version"] == version, bridge_info
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with launched([engine, "--port", str(port), "--data-dir", work / "engine"], port, work / "engine.log"):
        exercise_engine(port, work)
    exercise_desktop(desktop, work, version)


if __name__ == "__main__":
    if sys.platform != "darwin" or platform.machine() != "arm64" or not __debug__:
        raise SystemExit("Run with regular arm64 Python on a clean macOS test host")
    with tempfile.TemporaryDirectory(prefix="pc-dmg-") as tmp:
        verify(Path(sys.argv[1]).resolve(strict=True), Path(tmp))
