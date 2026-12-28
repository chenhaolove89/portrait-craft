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
    r"(?:-(?P<pre>[0-9A-Za-z.-]+)|\.?(?P<pep_kind>dev|alpha|beta|rc|a|b)(?P<pep_num>\d+))?"
    r"(?:\+[0-9A-Za-z.-]+)?$"
)
_PEP440_STAGE_MAP = {
    "dev": "dev",
    "a": "alpha",
    "alpha": "alpha",
    "b": "beta",
    "beta": "beta",
    "rc": "rc",
}
_PRE_TOKEN_RANK = {
    "dev": -4,
    "a": -3,
    "alpha": -3,
    "b": -2,
    "beta": -2,
    "rc": -1,
}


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
    """Parse a SemVer or PEP 440 tag into (major, minor, patch, release_stage, pre_label).

    Stable releases get stage=1 while prereleases get stage=0 so 0.2.0 > 0.2.0-rc.1.
    PEP 440 prereleases (e.g. ``0.5.0b1`` / ``0.5.0rc1``) normalize to SemVer labels
    (``beta.1`` / ``rc.1``) so Python package versions align with GitHub tags.
    """
    match = _SEMVER_RE.match(tag.strip())
    if not match:
        return None
    major = int(match.group("major"))
    minor = int(match.group("minor") or 0)
    patch = int(match.group("patch") or 0)
    pre = match.group("pre") or ""
    if not pre and match.group("pep_kind"):
        kind = _PEP440_STAGE_MAP[match.group("pep_kind").lower()]
        pre = f"{kind}.{int(match.group('pep_num'))}"
    stage = 0 if pre else 1
    return (major, minor, patch, stage, pre)


def is_prerelease_version(tag: str) -> bool:
    """Return True when ``tag`` is a valid prerelease version (beta/rc/alpha/dev)."""
    parsed = parse_semver(tag)
    return bool(parsed is not None and parsed[3] == 0)


def _prerelease_sort_key(pre: str) -> tuple[tuple[int, int, str], ...]:
    if not pre:
        return ()
    tokens: list[tuple[int, int, str]] = []
    for raw in re.split(r"[.-]+", pre):
        if not raw:
            continue
        if raw.isdigit():
            tokens.append((0, int(raw), ""))
        else:
            lower = raw.lower()
            if lower in _PRE_TOKEN_RANK:
                tokens.append((1, _PRE_TOKEN_RANK[lower], ""))
            else:
                tokens.append((2, 0, lower))
    return tuple(tokens)


def _version_sort_key(
    tag: str,
) -> tuple[int, int, int, int, tuple[tuple[int, int, str], ...]] | None:
    parsed = parse_semver(tag)
    if parsed is None:
        return None
    major, minor, patch, stage, pre = parsed
    return (major, minor, patch, stage, _prerelease_sort_key(pre))


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if `latest` is strictly newer than `current` under SemVer rules."""
    parsed_latest = _version_sort_key(latest)
    parsed_current = _version_sort_key(current)
    if parsed_latest is None or parsed_current is None:
        return False
    return parsed_latest > parsed_current


def _select_recommended_asset(
    assets: list[dict[str, Any]],
    platform_sys: str | None = None,
    edition: str | None = None,
) -> tuple[str | None, str | None, int | None]:
    plat = (platform_sys or sys.platform).lower()
    target_edition = (edition or "").strip().lower()
    scored: list[tuple[int, str, str, int | None]] = []

    for item in assets:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        url = str(item.get("browser_download_url") or "").strip()
        if not name or not url.startswith("https://"):
            continue
        lower = name.lower()
        is_commercial_asset = "commercial" in lower
        is_personal_asset = "personal" in lower
        if target_edition == "commercial" and is_personal_asset and not is_commercial_asset:
            continue
        if target_edition == "personal" and is_commercial_asset and not is_personal_asset:
            continue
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
            if (target_edition == "commercial" and is_commercial_asset) or (
                target_edition == "personal" and is_personal_asset
            ):
                score += 50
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
        edition: str | None = None,
    ) -> None:
        from portrait_craft.core.edition import resolve_edition

        resolved_repo = (
            repo or os.getenv("PORTRAIT_CRAFT_GITHUB_REPO") or DEFAULT_GITHUB_REPO
        ).strip().strip("/")
        self.repo = resolved_repo or DEFAULT_GITHUB_REPO
        self.current_version = normalize_version_tag(current_version)
        self.edition = edition.strip().lower() if edition else resolve_edition()[0]
        self.releases_page_url = f"https://github.com/{self.repo}/releases"
        explicit_url = (api_url or os.getenv("PORTRAIT_CRAFT_UPDATE_API_URL") or "").strip()
        self._explicit_api_url = bool(explicit_url)
        self.api_url = (
            explicit_url or f"https://api.github.com/repos/{self.repo}/releases/latest"
        )
        self.releases_api_url = f"https://api.github.com/repos/{self.repo}/releases?per_page=15"
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._transport = transport
        self._cached_results: dict[tuple[bool, str], tuple[UpdateCheckResult, float]] = {}

    def _select_release_payload(
        self,
        raw_payload: Any,
        *,
        allow_prerelease: bool,
        platform_sys: str = "",
    ) -> dict[str, Any] | None:
        if isinstance(raw_payload, dict):
            if platform_sys != "darwin":
                return raw_payload
            raw_payload = [raw_payload]
        if not isinstance(raw_payload, list):
            return None
        best_key: tuple[int, int, int, int, tuple[tuple[int, int, str], ...]] | None = None
        best_item: dict[str, Any] | None = None
        for item in raw_payload:
            if not isinstance(item, dict) or bool(item.get("draft", False)):
                continue
            raw_tag = str(item.get("tag_name") or "").strip()
            if platform_sys == "darwin":
                assets = item.get("assets")
                if not isinstance(assets, list) or not _select_recommended_asset(
                    assets, platform_sys=platform_sys, edition=self.edition,
                )[1]:
                    continue
                if raw_tag.startswith("mac-preview-"):
                    raw_tag = raw_tag.removeprefix("mac-preview-")
                    item = {**item, "tag_name": raw_tag, "prerelease": True}
            key = _version_sort_key(raw_tag)
            if key is None:
                continue
            item_is_pre = bool(item.get("prerelease", False)) or is_prerelease_version(raw_tag)
            if not allow_prerelease and item_is_pre:
                continue
            if best_key is None or key > best_key:
                best_key = key
                best_item = item
        return best_item

    async def check(
        self,
        *,
        force: bool = False,
        include_prerelease: bool | None = None,
        platform_sys: str | None = None,
    ) -> UpdateCheckResult:
        allow_prerelease = (
            is_prerelease_version(self.current_version)
            if include_prerelease is None
            else bool(include_prerelease)
        )
        now_mono = time.monotonic()
        platform_sys = (platform_sys or sys.platform).lower()
        cache_key = (allow_prerelease, platform_sys)
        cached_entry = self._cached_results.get(cache_key)
        if (
            not force
            and cached_entry is not None
            and (now_mono - cached_entry[1]) < self.ttl_seconds
        ):
            return cached_entry[0].model_copy()

        checked_at = _utc_now_iso()
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": f"PortraitCraft/{self.current_version}",
        }
        request_url = (
            self.api_url
            if (self._explicit_api_url or (not allow_prerelease and platform_sys != "darwin"))
            else self.releases_api_url
        )
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout_seconds,
                follow_redirects=True,
                transport=self._transport,
                headers=headers,
            ) as client:
                response = await client.get(request_url)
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
            self._cached_results[cache_key] = (result, now_mono)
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
            raw_payload = response.json()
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

        if not isinstance(raw_payload, (dict, list)):
            return UpdateCheckResult(
                current_version=self.current_version,
                latest_version=None,
                update_available=False,
                checked=False,
                release_url=self.releases_page_url,
                checked_at=checked_at,
                error="更新服务响应结构无效",
            )

        payload = self._select_release_payload(
            raw_payload, allow_prerelease=allow_prerelease, platform_sys=platform_sys,
        )
        if payload is None:
            result = UpdateCheckResult(
                current_version=self.current_version,
                latest_version=self.current_version,
                update_available=False,
                checked=True,
                release_url=self.releases_page_url,
                checked_at=checked_at,
                error=None,
            )
            self._cached_results[cache_key] = (result, now_mono)
            return result.model_copy()

        raw_tag = str(payload.get("tag_name") or "").strip()
        latest_version = normalize_version_tag(raw_tag) if raw_tag else None
        is_prerelease = bool(payload.get("prerelease", False)) or (
            bool(latest_version) and is_prerelease_version(latest_version)
        )
        html_url = str(payload.get("html_url") or "").strip()
        release_url = html_url if html_url.startswith("https://") else self.releases_page_url

        update_available = bool(
            latest_version
            and (allow_prerelease or not is_prerelease)
            and is_newer_version(latest_version, self.current_version)
        )
        assets = payload.get("assets") if isinstance(payload.get("assets"), list) else []
        asset_name, asset_url, asset_size = _select_recommended_asset(
            assets,
            platform_sys=platform_sys,
            edition=self.edition,
        )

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
        self._cached_results[cache_key] = (result, now_mono)
        return result.model_copy()
