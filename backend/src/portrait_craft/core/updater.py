"""GitHub Releases update checker with SemVer comparison, TTL caching, and offline resilience."""

from __future__ import annotations

import os
import re
import sys
import time
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from portrait_craft import __version__

DEFAULT_GITHUB_REPO = "chenhaolove89/portrait-craft"
_SEMVER_RE = re.compile(
    r"^[vV]?(?P<major>\d+)(?:\.(?P<minor>\d+))?(?:\.(?P<patch>\d+))?"
    r"(?:-(?P<pre>[0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$"
)


class UpdateCheckResult(BaseModel):
    """Structured update check result safe for both online and offline desktop sessions."""

    model_config = ConfigDict(extra="forbid")

    current_version: str
    latest_version: str | None = None
    update_available: bool = False
    checked: bool = False
    release_name: str | None = None
    release_url: str
    published_at: str | None = None
    release_notes: str = ""
    recommended_asset_name: str | None = None
    recommended_asset_url: str | None = None
    recommended_asset_size_bytes: int | None = None
    checked_at: str
    error: str | None = None


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def normalize_version_tag(tag: str) -> str:
    cleaned = tag.strip()
    if cleaned.startswith(("v", "V")):
        cleaned = cleaned[1:]
    return cleaned


def parse_semver(tag: str) -> tuple[int, int, int, int, str] | None:
    """Parse a SemVer tag into (major, minor, patch, release_stage, pre_label).

    Stable releases get stage=1 while prereleases get stage=0 so 0.2.0 > 0.2.0-rc.1.
    """
    match = _SEMVER_RE.match(tag.strip())
    if not match:
        return None
    major = int(match.group("major"))
    minor = int(match.group("minor") or 0)
    patch = int(match.group("patch") or 0)
    pre = match.group("pre") or ""
    stage = 0 if pre else 1
    return (major, minor, patch, stage, pre)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if `latest` is strictly newer than `current` under SemVer rules."""
    parsed_latest = parse_semver(latest)
    parsed_current = parse_semver(current)
    if parsed_latest is None or parsed_current is None:
        return False
    return parsed_latest > parsed_current


def _select_recommended_asset(
    assets: list[dict[str, Any]],
    platform_sys: str | None = None,
) -> tuple[str | None, str | None, int | None]:
    plat = (platform_sys or sys.platform).lower()
    scored: list[tuple[int, str, str, int | None]] = []

    for item in assets:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        url = str(item.get("browser_download_url") or "").strip()
        if not name or not url.startswith("https://"):
            continue
        lower = name.lower()
        size_raw = item.get("size")
        size_bytes = int(size_raw) if isinstance(size_raw, int) and size_raw >= 0 else None

        score = 0
        if plat.startswith("win"):
            if lower.endswith("-setup.exe") or (lower.endswith(".exe") and "setup" in lower):
                score = 100
            elif lower.endswith(".msi"):
                score = 90
            elif lower.endswith(".exe"):
                score = 80
            elif lower.endswith(".zip") and "win" in lower:
                score = 40
        elif plat == "darwin":
            if lower.endswith(".dmg"):
                score = 100
            elif lower.endswith(".app.tar.gz"):
                score = 80
        else:
            if lower.endswith(".appimage"):
                score = 100
            elif lower.endswith(".deb"):
                score = 90
            elif lower.endswith(".rpm"):
                score = 70

        if score > 0:
            scored.append((score, name, url, size_bytes))

    if not scored:
        return None, None, None
    scored.sort(key=lambda entry: entry[0], reverse=True)
    _, best_name, best_url, best_size = scored[0]
    return best_name, best_url, best_size


def _summarize_release_notes(body: str, max_chars: int = 800) -> str:
    text = body.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


class UpdateChecker:
    """Checks GitHub Releases for newer Portrait Craft versions with in-memory TTL caching."""

    def __init__(
        self,
        current_version: str = __version__,
        *,
        repo: str | None = None,
        api_url: str | None = None,
        ttl_seconds: float = 900.0,
        timeout_seconds: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        resolved_repo = (
            repo or os.getenv("PORTRAIT_CRAFT_GITHUB_REPO") or DEFAULT_GITHUB_REPO
        ).strip().strip("/")
        self.repo = resolved_repo or DEFAULT_GITHUB_REPO
        self.current_version = normalize_version_tag(current_version)
        self.releases_page_url = f"https://github.com/{self.repo}/releases"
        self.api_url = (
            api_url
            or os.getenv("PORTRAIT_CRAFT_UPDATE_API_URL")
            or f"https://api.github.com/repos/{self.repo}/releases/latest"
        ).strip()
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._transport = transport
        self._cached_result: UpdateCheckResult | None = None
        self._cached_monotonic: float = 0.0

    async def check(
        self,
        *,
        force: bool = False,
        include_prerelease: bool = False,
        platform_sys: str | None = None,
    ) -> UpdateCheckResult:
        now_mono = time.monotonic()
        if (
            not force
            and self._cached_result is not None
            and (now_mono - self._cached_monotonic) < self.ttl_seconds
        ):
            return self._cached_result.model_copy()

        checked_at = _utc_now_iso()
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": f"PortraitCraft/{self.current_version}",
        }
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                follow_redirects=True,
                transport=self._transport,
                headers=headers,
            ) as client:
                response = await client.get(self.api_url)
        except httpx.HTTPError:
            return UpdateCheckResult(
                current_version=self.current_version,
                latest_version=None,
                update_available=False,
                checked=False,
                release_url=self.releases_page_url,
                checked_at=checked_at,
                error="无法连接更新服务器（当前处于离线或网络受限环境）",
            )

        if response.status_code == 404:
            result = UpdateCheckResult(
                current_version=self.current_version,
                latest_version=self.current_version,
                update_available=False,
                checked=True,
                release_url=self.releases_page_url,
                checked_at=checked_at,
                error=None,
            )
            self._cached_result = result
            self._cached_monotonic = now_mono
            return result.model_copy()

        if response.status_code >= 400:
            error_msg = (
                "更新检查触发接口频控，请稍后再试"
                if response.status_code in {403, 429}
                else f"更新服务器返回状态码 HTTP {response.status_code}"
            )
            return UpdateCheckResult(
                current_version=self.current_version,
                latest_version=None,
                update_available=False,
                checked=False,
                release_url=self.releases_page_url,
                checked_at=checked_at,
                error=error_msg,
            )

        try:
            payload = response.json()
        except ValueError:
            return UpdateCheckResult(
                current_version=self.current_version,
                latest_version=None,
                update_available=False,
                checked=False,
                release_url=self.releases_page_url,
                checked_at=checked_at,
                error="更新服务响应格式异常",
            )

        if not isinstance(payload, dict):
            return UpdateCheckResult(
                current_version=self.current_version,
                latest_version=None,
                update_available=False,
                checked=False,
                release_url=self.releases_page_url,
                checked_at=checked_at,
                error="更新服务响应结构无效",
            )

        raw_tag = str(payload.get("tag_name") or "").strip()
        latest_version = normalize_version_tag(raw_tag) if raw_tag else None
        is_prerelease = bool(payload.get("prerelease", False))
        html_url = str(payload.get("html_url") or "").strip()
        release_url = html_url if html_url.startswith("https://") else self.releases_page_url

        update_available = bool(
            latest_version
            and (include_prerelease or not is_prerelease)
            and is_newer_version(latest_version, self.current_version)
        )
        assets = payload.get("assets") if isinstance(payload.get("assets"), list) else []
        asset_name, asset_url, asset_size = _select_recommended_asset(assets, platform_sys=platform_sys)

        result = UpdateCheckResult(
            current_version=self.current_version,
            latest_version=latest_version,
            update_available=update_available,
            checked=True,
            release_name=str(payload.get("name") or raw_tag or "").strip() or None,
            release_url=release_url,
            published_at=str(payload.get("published_at") or "").strip() or None,
            release_notes=_summarize_release_notes(str(payload.get("body") or "")),
            recommended_asset_name=asset_name,
            recommended_asset_url=asset_url,
            recommended_asset_size_bytes=asset_size,
            checked_at=checked_at,
            error=None,
        )
        self._cached_result = result
        self._cached_monotonic = now_mono
        return result.model_copy()
