"""Select the verified Apple Silicon DMG for this checkout and workflow attempt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path

PINNED = {"codex/mac-mlx-rc", "codex/mac-mlx-zoom", "codex/mac-mlx-interactive"}
PRODUCT = (
    "backend/src", "backend/pyproject.toml", "backend/uv.lock", "native", "apps/desktop",
    "apps/mobile/public/assets/sample-portrait.jpg", "scripts/build_offline_installer_macos.sh",
    "scripts/package_mac_preview.sh", "scripts/check_mac_models.command", "docs/mac-preview-test.txt",
)


def output(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def candidate(ref: str, *, allow_source: bool) -> tuple[str, int, int] | None:
    # Verification-only commits exercise the unchanged interactive DMG.
    if ref == "codex/mac-mlx-verify":
        ref = "codex/mac-mlx-interactive"
    pinned = ref in PINNED
    optional = allow_source and not pinned
    branch = ref if pinned else "main"
    if pinned:
        rev = Path(".github/mac-preview-revision").read_text().strip()
    elif ref == "main":
        # A new push while a test is queued must not change the build under test.
        rev = output("git", "rev-parse", "--verify", "HEAD")
        require(rev == os.environ["GITHUB_SHA"], "Checkout does not match the workflow revision")
    else:
        rev = output("git", "for-each-ref", "--format=%(objectname)", f"refs/remotes/origin/{branch}")
        if not rev and optional:
            return None
    require(re.fullmatch("[0-9a-f]{40}", rev), "Missing or invalid package revision")
    if pinned:
        subprocess.run(["git", "merge-base", "--is-ancestor", rev, "HEAD"], check=True)
    diff = subprocess.run(["git", "diff", "--quiet", rev, "HEAD", "--", *PRODUCT], check=False)
    if optional and diff.returncode == 1:
        return None
    diff.check_returncode()
    runs = json.loads(output(
        "gh", "run", "list", "--workflow", "mac-preview.yml", "--branch", branch,
        "--commit", rev, "--status", "success",
        "--json", "databaseId,attempt,name,headSha,headBranch,event",
    ))
    verified = next((r for r in runs if r["name"] == "Apple Silicon Preview" and r["headSha"] == rev
                     and r["headBranch"] == branch and r["event"] in ("push", "workflow_dispatch")), None)
    if verified is None and optional:
        return None
    require(verified, f"No verified package for {branch} at {rev}")
    run_id, attempt = int(verified["databaseId"]), int(verified["attempt"])
    artifacts = json.loads(output("gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}/artifacts"))
    names = {a["name"] for a in artifacts["artifacts"] if not a["expired"]}
    if optional and "portrait-craft-mac-preview" not in names:
        return None
    require({"portrait-craft-mac-preview", f"apple-packaged-models-{attempt}"} <= names,
            "The package or its model reports are missing or expired")
    return rev, run_id, attempt


def verify_image(root: Path, rev: str) -> tuple[Path, str]:
    package = root / "package"
    image, = package.glob("*.dmg")
    require(image.name.endswith(f"-metal-{rev[:8]}-arm64.dmg"), "Unexpected DMG name")
    checksum, filename = (package / "SHA256SUMS.txt").read_text().split()
    require(filename == image.name and digest(image) == checksum, "Incorrect disk image digest")
    build = json.loads((root / "reference/packaged-builtin.json").read_text())["build"]
    require(build["revision"] == rev and re.fullmatch("[0-9a-f]{64}", build["engine_sha256"]),
            "Reference is for a different build")
    # Keep the independent checksums when replaying the original interactive beta.
    if rev == "b7b9d2e4545e5bce961288fd231db7db1618cc2e":
        require(checksum == "7b0d13618a34d35455e13a62fe145a98a59ac6404367478d4ed8fe5c99ce2316",
                "Unexpected interactive beta disk image")
        require(build["engine_sha256"] == "c1ea70b49e5fe3edc52ad3906cf932a019a66781b7e388c2b68280bb5e628561",
                "Unexpected interactive beta engine")
    return image, build["engine_sha256"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-source", action="store_true")
    args = parser.parse_args()
    require((platform.system(), platform.machine()) == ("Darwin", "arm64"), "Native Apple Silicon required")
    selection = candidate(os.environ["GITHUB_REF_NAME"], allow_source=args.allow_source)
    if selection is None:
        print("No matching package. Measuring source only.")
        return
    rev, run_id, attempt = selection
    print(f"Checking DMG from build {run_id} attempt {attempt} at {rev}", flush=True)
    root = Path(os.environ["RUNNER_TEMP"])
    for name, dest in (("portrait-craft-mac-preview", "package"), (f"apple-packaged-models-{attempt}", "reference")):
        subprocess.run(["gh", "run", "download", str(run_id), "-n", name, "-D", str(root / dest)], check=True)
    image, engine = verify_image(root, rev)
    mount, app = root / "mounted", root / "preview.app"
    subprocess.run(["hdiutil", "attach", str(image), "-readonly", "-nobrowse", "-mountpoint", str(mount)], check=True)
    try:
        subprocess.run(["ditto", str(mount / "Portrait Craft Preview.app"), str(app)], check=True)
    finally:
        subprocess.run(["hdiutil", "detach", str(mount)], check=True)
    subprocess.run(["codesign", "--verify", "--strict", "--deep", str(app)], check=True)
    binary = app / "Contents/MacOS/portrait-craft-backend"
    require((app / "Contents/Resources/portrait-craft-revision.txt").read_text().strip() == rev,
            "Installed application revision differs from the package")
    require(digest(binary) == engine, "Installed engine does not match the tested engine")
    with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf8") as env:
        env.write(f"PREVIEW_REV={rev}\nENGINE_SHA={engine}\nPREVIEW_ENGINE={binary}\n")


if __name__ == "__main__":
    main()
