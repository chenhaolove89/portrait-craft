"""Synchronize Portrait Craft workspace versions across desktop, mobile, backend, tsnet, and website.

Usage:
  uv run --project backend python scripts/bump_version.py 0.5.0-beta.1
  uv run --project backend python scripts/bump_version.py 0.5.0
  uv run --project backend python scripts/bump_version.py 0.5.0-beta.1 --dry-run

Behavior:
  - Uses SemVer (`0.5.0-beta.1` / `0.5.0`) for JS/TS, Rust/Cargo, Tauri, Kotlin, and Go.
  - Automatically converts prereleases to PEP 440 (`0.5.0b1` / `0.5.0rc1` / `0.5.0a1`)
    for Python (`backend/pyproject.toml`, `backend/src/portrait_craft/__init__.py`, `backend/uv.lock`).
  - Updates website stable fallback URLs in `website/src/hooks/useGitHubSync.ts` ONLY for stable
    releases (never points the public website fallback to a beta/rc prerelease).
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_TARGET_RE = re.compile(
    r"^[vV]?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)"
    r"(?:-(?P<stage>alpha|beta|rc)\.(?P<num>[1-9]\d*))?$"
)
_PEP_PREFIX = {"alpha": "a", "beta": "b", "rc": "rc"}


@dataclass(frozen=True, slots=True)
class VersionSpec:
    major: int
    minor: int
    patch: int
    stage: str | None
    pre_num: int | None

    @property
    def is_prerelease(self) -> bool:
        return self.stage is not None

    @property
    def semver(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.stage is None or self.pre_num is None:
            return base
        return f"{base}-{self.stage}.{self.pre_num}"

    @property
    def pep440(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.stage is None or self.pre_num is None:
            return base
        return f"{base}{_PEP_PREFIX[self.stage]}{self.pre_num}"

    @property
    def tag(self) -> str:
        return f"v{self.semver}"

    @property
    def android_version_code(self) -> int:
        if self.stage is None:
            offset = 99
        elif self.stage == "alpha":
            offset = min(20, max(1, self.pre_num or 1))
        elif self.stage == "beta":
            offset = 20 + min(50, max(1, self.pre_num or 1))
        else:  # rc
            offset = 70 + min(28, max(1, self.pre_num or 1))
        return self.major * 1_000_000 + self.minor * 10_000 + self.patch * 100 + offset


def parse_target_version(raw: str) -> VersionSpec:
    match = _TARGET_RE.match(raw.strip())
    if not match:
        raise ValueError(
            f"版本号格式无效：{raw!r}。请使用 X.Y.Z（正式版）或 X.Y.Z-alpha.N / X.Y.Z-beta.N / X.Y.Z-rc.N（测试版）。"
        )
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch"))
    stage = match.group("stage")
    pre_num = int(match.group("num")) if match.group("num") else None
    if stage == "alpha" and pre_num is not None and pre_num > 20:
        raise ValueError("alpha 序号不能超过 20（受 Android versionCode 槽位约束）。")
    if stage == "beta" and pre_num is not None and pre_num > 50:
        raise ValueError("beta 序号不能超过 50（受 Android versionCode 槽位约束）。")
    if stage == "rc" and pre_num is not None and pre_num > 28:
        raise ValueError("rc 序号不能超过 28（受 Android versionCode 槽位约束）。")
    return VersionSpec(major=major, minor=minor, patch=patch, stage=stage, pre_num=pre_num)


def _replace_exact(
    text: str,
    pattern: str,
    replacement: str,
    *,
    expected_count: int,
    label: str,
    flags: int = 0,
) -> str:
    updated, count = re.subn(pattern, replacement, text, flags=flags)
    if count != expected_count:
        raise RuntimeError(
            f"{label}: 期望替换 {expected_count} 处，实际匹配 {count} 处（pattern={pattern!r}）。"
        )
    return updated


def _replace_package_lock_versions(text: str, version: str, label: str) -> str:
    # Replace only the top-level `"version"` and root `packages[""]` `"version"` entries.
    updated = _replace_exact(
        text,
        r'(\A\{\r?\n\s*"name":\s*"[^"]+",\r?\n\s*"version":\s*")([^"]+)(")',
        rf"\g<1>{version}\g<3>",
        expected_count=1,
        label=f"{label} (top-level)",
    )
    updated = _replace_exact(
        updated,
        r'("packages":\s*\{\r?\n\s*"":\s*\{\r?\n\s*"name":\s*"[^"]+",\r?\n\s*"version":\s*")([^"]+)(")',
        rf"\g<1>{version}\g<3>",
        expected_count=1,
        label=f"{label} (root package)",
    )
    return updated


def bump_workspace(repo_root: Path, spec: VersionSpec, *, dry_run: bool = False) -> list[str]:
    sv = spec.semver
    pyv = spec.pep440
    changed_files: list[str] = []

    def apply(rel_path: str, transform) -> None:
        path = repo_root / rel_path
        if not path.is_file():
            raise FileNotFoundError(f"未找到版本目标文件：{path}")
        original = path.read_text(encoding="utf-8")
        updated = transform(original)
        if updated != original:
            changed_files.append(rel_path)
            if not dry_run:
                with path.open("w", encoding="utf-8", newline="") as fh:
                    fh.write(updated)

    # 1. JS / TS package manifests & lockfiles
    for rel in ("apps/desktop/package.json", "apps/mobile/package.json", "website/package.json"):
        apply(
            rel,
            lambda s, lbl=rel: _replace_exact(
                s,
                r'(\A\{\r?\n\s*"name":\s*"[^"]+",\r?\n(?:\s*"private":\s*(?:true|false),\r?\n)?\s*"version":\s*")([^"]+)(")',
                rf"\g<1>{sv}\g<3>",
                expected_count=1,
                label=lbl,
            ),
        )
    for rel in (
        "apps/desktop/package-lock.json",
        "apps/mobile/package-lock.json",
        "website/package-lock.json",
    ):
        apply(rel, lambda s, lbl=rel: _replace_package_lock_versions(s, sv, lbl))

    # 2. Tauri & Rust Cargo manifests / lockfiles
    for rel in ("apps/desktop/src-tauri/tauri.conf.json", "apps/mobile/src-tauri/tauri.conf.json"):
        apply(
            rel,
            lambda s, lbl=rel: _replace_exact(
                s,
                r'("productName":\s*"[^"]+",\r?\n\s*"version":\s*")([^"]+)(")',
                rf"\g<1>{sv}\g<3>",
                expected_count=1,
                label=lbl,
            ),
        )
    for rel, pkg_name in (
        ("apps/desktop/src-tauri/Cargo.toml", "portrait-craft-desktop"),
        ("apps/mobile/src-tauri/Cargo.toml", "portrait-craft-mobile"),
    ):
        apply(
            rel,
            lambda s, lbl=rel, pkg=pkg_name: _replace_exact(
                s,
                rf'(\[package\]\r?\nname = "{re.escape(pkg)}"\r?\nversion = ")([^"]+)(")',
                rf"\g<1>{sv}\g<3>",
                expected_count=1,
                label=lbl,
            ),
        )
    for rel, pkg_name in (
        ("apps/desktop/src-tauri/Cargo.lock", "portrait-craft-desktop"),
        ("apps/mobile/src-tauri/Cargo.lock", "portrait-craft-mobile"),
    ):
        apply(
            rel,
            lambda s, lbl=rel, pkg=pkg_name: _replace_exact(
                s,
                rf'(\[\[package\]\]\r?\nname = "{re.escape(pkg)}"\r?\nversion = ")([^"]+)(")',
                rf"\g<1>{sv}\g<3>",
                expected_count=1,
                label=lbl,
            ),
        )

    # 3. Mobile updater & Android native bridge fallback
    apply(
        "apps/mobile/src/services/mobileUpdater.ts",
        lambda s: _replace_exact(
            s,
            r'(export const MOBILE_APP_VERSION = ")([^"]+)(";)',
            rf"\g<1>{sv}\g<3>",
            expected_count=1,
            label="apps/mobile/src/services/mobileUpdater.ts",
        ),
    )
    apply(
        "apps/mobile/android-bridge/PortraitCraftAndroidBridge.kt",
        lambda s: _replace_exact(
            s,
            r'(private fun getAppVersionName\(\): String \{\r?\n\s*return try \{\r?\n\s*activity\.packageManager\.getPackageInfo\(activity\.packageName, 0\)\.versionName \?: ")([^"]+)("\r?\n\s*\} catch \(_: Exception\) \{\r?\n\s*")([^"]+)(")',
            rf"\g<1>{sv}\g<3>{sv}\g<5>",
            expected_count=1,
            label="apps/mobile/android-bridge/PortraitCraftAndroidBridge.kt",
        ),
    )

    # 4. Python backend (PEP 440)
    apply(
        "backend/pyproject.toml",
        lambda s: _replace_exact(
            s,
            r'(\[project\]\r?\nname = "portrait-craft"\r?\nversion = ")([^"]+)(")',
            rf"\g<1>{pyv}\g<3>",
            expected_count=1,
            label="backend/pyproject.toml",
        ),
    )
    apply(
        "backend/src/portrait_craft/__init__.py",
        lambda s: _replace_exact(
            s,
            r'(__version__ = ")([^"]+)(")',
            rf"\g<1>{pyv}\g<3>",
            expected_count=1,
            label="backend/src/portrait_craft/__init__.py",
        ),
    )
    apply(
        "backend/uv.lock",
        lambda s: _replace_exact(
            s,
            r'(\[\[package\]\]\r?\nname = "portrait-craft"\r?\nversion = ")([^"]+)(")',
            rf"\g<1>{pyv}\g<3>",
            expected_count=1,
            label="backend/uv.lock",
        ),
    )

    # 5. Embedded Go Tailscale bridge
    apply(
        "native/tsnet-bridge/android/bridge.go",
        lambda s: _replace_exact(
            s,
            r'(const bridgeVersion = ")([^"]+)(")',
            rf"\g<1>{sv}\g<3>",
            expected_count=1,
            label="native/tsnet-bridge/android/bridge.go",
        ),
    )
    apply(
        "native/tsnet-bridge/cmd/portrait-craft-tsnet/main.go",
        lambda s: _replace_exact(
            s,
            r'(const sidecarVersion = ")([^"]+)(")',
            rf"\g<1>{sv}\g<3>",
            expected_count=1,
            label="native/tsnet-bridge/cmd/portrait-craft-tsnet/main.go",
        ),
    )

    # 6. Website stable fallback URLs (ONLY for stable releases, never beta/rc!)
    if not spec.is_prerelease:
        def _update_website_sync(s: str) -> str:
            s = _replace_exact(
                s,
                r'(export const LATEST_MSI_FALLBACK_URL = `\$\{RELEASES_URL\}/download/v)([^/]+)(/Portrait\.Craft_)([^_]+)(_x64_en-US\.msi`;)',
                rf"\g<1>{sv}\g<3>{sv}\g<5>",
                expected_count=1,
                label="website/src/hooks/useGitHubSync.ts (MSI fallback)",
            )
            s = _replace_exact(
                s,
                r'(export const LATEST_EXE_FALLBACK_URL = `\$\{RELEASES_URL\}/download/v)([^/]+)(/Portrait\.Craft_)([^_]+)(_x64-setup\.exe`;)',
                rf"\g<1>{sv}\g<3>{sv}\g<5>",
                expected_count=1,
                label="website/src/hooks/useGitHubSync.ts (EXE fallback)",
            )
            s = _replace_exact(
                s,
                r'(latestTag: "v)([^"]+)(")',
                rf"\g<1>{sv}\g<3>",
                expected_count=1,
                label="website/src/hooks/useGitHubSync.ts (latestTag)",
            )
            s = _replace_exact(
                s,
                r'(apkTag: "v)([^"]+)(")',
                rf"\g<1>{sv}\g<3>",
                expected_count=1,
                label="website/src/hooks/useGitHubSync.ts (apkTag)",
            )
            s = _replace_exact(
                s,
                r'(const tag = latest\.tag_name \|\| "v)([^"]+)(")',
                rf"\g<1>{sv}\g<3>",
                expected_count=1,
                label="website/src/hooks/useGitHubSync.ts (default tag)",
            )
            return s

        apply("website/src/hooks/useGitHubSync.ts", _update_website_sync)

    return changed_files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="一键同步 Portrait Craft 全仓版本号（支持正式版 X.Y.Z 与测试版 X.Y.Z-beta.N / rc.N）",
    )
    parser.add_argument("version", help="目标版本号，例如 0.5.0-beta.1 或 0.5.0")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅检查匹配并打印待更新文件，不写入磁盘",
    )
    args = parser.parse_args(argv)

    try:
        spec = parse_target_version(args.version)
    except ValueError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    changed = bump_workspace(REPO_ROOT, spec, dry_run=args.dry_run)
    channel = "测试版 (Pre-release)" if spec.is_prerelease else "正式版 (Stable)"
    mode = "预览 (--dry-run)" if args.dry_run else "已写入"
    print(f"[{mode}] 目标通道: {channel}")
    print(f"  SemVer (JS/Rust/Tauri/Go/Tag): {spec.semver}  (tag: {spec.tag})")
    print(f"  PEP 440 (Python):              {spec.pep440}")
    print(f"  Android versionCode:           {spec.android_version_code}")
    print(f"  受影响文件数:                  {len(changed)}")
    for item in changed:
        print(f"    - {item}")

    if spec.is_prerelease:
        print("\n[提示] 测试版不会修改官网稳定版下载兜底链接 (website/src/hooks/useGitHubSync.ts)。")
        print(f"[下一步] 提交后执行：git tag -a {spec.tag} -m \"Release {spec.tag}\" && git push origin beta {spec.tag}")
    else:
        print("\n[提示] 正式版已同步官网兜底链接；发版前请记得在 website/src/data/showcase.ts 补充更新日志。")
        print(f"[下一步] 合并 PR beta -> main 后在 main 上打标签：git tag -a {spec.tag} -m \"Release {spec.tag}\" && git push origin {spec.tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
