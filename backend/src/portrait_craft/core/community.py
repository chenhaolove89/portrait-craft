"""Open Community Preset Ecosystem: PC2- share codec, deep-link validation, and Open Feeds."""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import re
import socket
import threading
import uuid
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, quote, urlencode, urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from portrait_craft.core.builtin_presets_v2 import BUILTIN_PRESETS_V2_BY_ID
from portrait_craft.core.preset_library import MAX_PRESET_FILE_BYTES, PresetV2Library
from portrait_craft.core.preset_v2 import (
    NON_PORTABLE_ADJUSTMENT_KEYS,
    PORTRAIT_SCOPES,
    SCENE_SCOPES,
    ComboRefs,
    PresetAuthor,
    PresetKind,
    PresetLutBundle,
    PresetOrigin,
    PresetPayload,
    PresetScope,
    PresetV2,
    PresetV2CreateRequest,
    RoleProfileConfig,
    detect_non_neutral_scopes,
    filter_payload_by_scopes,
)

PC2_PREFIX = "PC2-"
PC1_PREFIX = "PC1-"
DEEP_LINK_SCHEME = "portraitcraft"
GITHUB_REPO = "chenhaolove89/portrait-craft"
OFFICIAL_GITHUB_ISSUES_API = (
    f"https://api.github.com/repos/{GITHUB_REPO}/issues?labels=preset-share&state=open&per_page=30"
)
OFFICIAL_ISSUE_NEW_BASE = f"https://github.com/{GITHUB_REPO}/issues/new"

MAX_SHARE_CODE_LEN = 65_536
MAX_DECOMPRESSED_BYTES = 262_144
MAX_FEED_BYTES = 2_000_000
MAX_FEED_ENTRIES = 200
MAX_SUBSCRIBED_FEEDS = 32
HTTP_TIMEOUT_SECONDS = 5.0
MAX_HTTP_REDIRECTS = 3

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FEED_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,63}$")
_DRIVE_OR_UNC_RE = re.compile(r"(?:^[A-Za-z]:[\\/]|^\\\\|^file://)", re.IGNORECASE)


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _strip_local_paths_from_obj(value: Any) -> Any:
    """Recursively strip any accidental local filesystem paths from community payloads."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if k in NON_PORTABLE_ADJUSTMENT_KEYS:
                continue
            if k in {"reference_path", "source_path", "local_path", "embedded_cube_relpath"}:
                continue
            cleaned[k] = _strip_local_paths_from_obj(v)
        return cleaned
    if isinstance(value, list):
        return [_strip_local_paths_from_obj(item) for item in value]
    if isinstance(value, str) and _DRIVE_OR_UNC_RE.search(value.strip()):
        return ""
    return value


def validate_remote_https_url(
    url: str,
    *,
    allow_private_for_tests: bool = False,
) -> str:
    """Validate an external community HTTPS URL and block SSRF to loopback/private networks."""
    cleaned = url.strip()
    if not cleaned or len(cleaned) > 1024:
        raise ValueError("远程链接为空或超出长度限制。")
    if any(ch in cleaned for ch in ("\r", "\n", "\x00", " ")):
        raise ValueError("远程链接包含非法控制字符或空格。")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError("出于安全防护，社区预设与第三方订阅源仅支持 HTTPS 链接。")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("远程链接缺少有效域名。")
    if not allow_private_for_tests:
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".local") or host.endswith(".internal"):
            raise ValueError("出于安全防护，禁止访问本机或内网域名。")
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                raise ValueError("出于安全防护，禁止访问内网或回环 IP 地址。")
        except ValueError as ip_err:
            # Either invalid IP (meaning it's a DNS hostname) OR our explicit SSRF rejection
            if "出于安全防护" in str(ip_err):
                raise
            try:
                infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
                for info in infos:
                    resolved = ipaddress.ip_address(info[4][0])
                    if (
                        resolved.is_private
                        or resolved.is_loopback
                        or resolved.is_link_local
                        or resolved.is_reserved
                        or resolved.is_multicast
                    ):
                        raise ValueError("出于安全防护，目标域名解析到了内网或回环地址，已拦截。")
            except socket.gaierror:
                # Let httpx handle unreachable DNS cleanly (offline graceful degradation)
                pass
    return cleaned


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(token: str) -> bytes:
    cleaned = token.strip()
    pad = "=" * (-len(cleaned) % 4)
    return base64.urlsafe_b64decode(cleaned + pad)


def _zlib_decompress_bounded(data: bytes, max_bytes: int = MAX_DECOMPRESSED_BYTES) -> bytes:
    """Safely decompress RFC 1950 zlib stream with hard output cap against decompression bombs."""
    decomp = zlib.decompressobj()
    out = decomp.decompress(data, max_bytes)
    if decomp.unconsumed_tail:
        raise ValueError("分享码解压体积超出 256 KB 安全上限，已拦截。")
    tail = decomp.flush(max_bytes - len(out) + 1)
    if len(out) + len(tail) > max_bytes:
        raise ValueError("分享码解压体积超出 256 KB 安全上限，已拦截。")
    return out + tail


# ---------------------------------------------------------------------------
# 1. PC2- Share Code Codec (RFC 1950 zlib + base64url, backward compatible PC1-)
# ---------------------------------------------------------------------------


def encode_pc2_share_code(preset: PresetV2 | PresetV2CreateRequest) -> str:
    """Encode a PresetV2 into a compact, privacy-scrubbed `PC2-...` compressed share code."""
    clean_payload = filter_payload_by_scopes(preset.payload, preset.scopes)
    clean_adjustments = _strip_local_paths_from_obj(clean_payload.adjustments)

    compact: dict[str, Any] = {
        "v": 2,
        "k": preset.kind,
        "n": preset.name.strip()[:60],
        "c": (preset.category.strip() or "社区分享")[:40],
        "sc": list(preset.scopes),
    }
    if preset.description.strip():
        compact["d"] = preset.description.strip()[:240]
    if preset.tags:
        compact["t"] = [str(tag).strip()[:24] for tag in preset.tags[:12] if str(tag).strip()]
    if preset.author:
        author_dict: dict[str, str] = {"name": preset.author.name.strip()[:60]}
        if preset.author.url and preset.author.url.startswith("https://"):
            author_dict["url"] = preset.author.url[:300]
        if preset.author.license:
            author_dict["license"] = preset.author.license[:60]
        compact["a"] = author_dict
    if abs(preset.default_strength - 1.0) > 1e-4:
        compact["ds"] = round(float(preset.default_strength), 3)
    if preset.child_safe:
        compact["cs"] = True
    if preset.role_profiles is not None:
        compact["rp"] = preset.role_profiles.model_dump(mode="json")
    if preset.combo_refs is not None:
        compact["cr"] = preset.combo_refs.model_dump(mode="json", exclude_none=True)
    if clean_payload.strengths:
        compact["ps"] = clean_payload.strengths
    if clean_adjustments:
        compact["pa"] = clean_adjustments
    if clean_payload.lut_bundle is not None:
        compact["lb"] = {
            "asset_id": clean_payload.lut_bundle.asset_id,
            "name": clean_payload.lut_bundle.name,
            "strength": clean_payload.lut_bundle.strength,
        }

    raw_json = json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(raw_json, level=9)
    return f"{PC2_PREFIX}{_b64url_encode(compressed)}"


class CommunityInstallPreview(BaseModel):
    """Safety preview returned before committing a community/deep-link preset to disk."""

    model_config = ConfigDict(extra="forbid")

    source_type: Literal["pc2", "pc1", "remote_url", "feed_entry"]
    source_label: str
    source_url: str | None = None
    has_external_lut: bool = False
    warnings: list[str] = Field(default_factory=list)
    preset: PresetV2CreateRequest
    share_code: str | None = None


def _extract_share_token(raw_input: str) -> tuple[Literal["pc2", "pc1"] | None, str | None]:
    text = raw_input.strip()
    if not text:
        return None, None

    # 1) Check query params inside https:// or portraitcraft:// URLs
    if re.match(r"^(?:https?|portraitcraft)://", text, re.IGNORECASE):
        try:
            parsed = urlparse(text)
            qs = parse_qs(parsed.query)
            for key in ("code", "preset"):
                vals = qs.get(key)
                if vals and vals[0].strip():
                    candidate = vals[0].strip()
                    if candidate.startswith(PC2_PREFIX):
                        return "pc2", candidate
                    if candidate.startswith(PC1_PREFIX):
                        return "pc1", candidate
        except Exception:
            pass

    # 2) Direct token extraction (prefer PC2- over PC1-)
    m2 = re.search(r"PC2-[A-Za-z0-9_-]{12,}", text)
    if m2:
        return "pc2", m2.group(0)
    m1 = re.search(r"PC1-[A-Za-z0-9_-]{12,}", text)
    if m1:
        return "pc1", m1.group(0)
    return None, None


def _validate_request_via_preset_v2(req: PresetV2CreateRequest) -> PresetV2CreateRequest:
    """Enforce identical Pydantic v2, scope, non-portable, and child-safe invariants as local saves."""
    filtered_payload = filter_payload_by_scopes(req.payload, req.scopes)
    # Build a full PresetV2 instance to trigger child-safe & combo_refs model validators
    PresetV2(
        id=f"community:{req.kind}:preview",
        kind=req.kind,
        name=req.name,
        category=req.category,
        tags=req.tags,
        description=req.description,
        builtin=False,
        favorite=False,
        author=req.author,
        origin=req.origin,
        scopes=req.scopes,
        default_strength=req.default_strength,
        child_safe=req.child_safe,
        look=req.look,
        role_profiles=req.role_profiles,
        payload=filtered_payload,
        combo_refs=req.combo_refs,
    )
    return req.model_copy(update={"payload": filtered_payload})


def decode_share_code(
    raw_input: str,
    *,
    source_label: str = "社区分享码",
) -> CommunityInstallPreview:
    """Decode `PC2-` or legacy `PC1-` share code / URL into a validated install preview."""
    text = str(raw_input or "").strip()
    if not text:
        raise ValueError("请输入有效的 PC2- / PC1- 分享码或分享链接。")
    if len(text) > MAX_SHARE_CODE_LEN:
        raise ValueError("分享码内容过长，超出安全长度限制。")

    version_tag, token = _extract_share_token(text)
    if not version_tag or not token:
        raise ValueError("未识别到有效的 PC2- 或 PC1- 分享码。")

    warnings: list[str] = []

    if version_tag == "pc2":
        try:
            compressed = _b64url_decode(token[len(PC2_PREFIX) :])
            decompressed = _zlib_decompress_bounded(compressed)
            data = json.loads(decompressed.decode("utf-8"))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"PC2 分享码已损坏或无法解压：{exc}") from exc

        if not isinstance(data, dict) or data.get("v") != 2:
            raise ValueError("PC2 分享码版本号无效。")

        kind_raw = str(data.get("k") or "scene")
        if kind_raw not in {"portrait", "scene", "combo", "modifier"}:
            raise ValueError(f"不支持的预设类型：{kind_raw}")
        kind: PresetKind = kind_raw  # type: ignore[assignment]

        raw_scopes = data.get("sc")
        if not isinstance(raw_scopes, list) or not raw_scopes:
            raise ValueError("PC2 分享码缺少有效的参数板块声明 (scopes)。")
        scopes: list[PresetScope] = [str(s) for s in raw_scopes]  # type: ignore[misc]

        raw_strengths = data.get("ps") if isinstance(data.get("ps"), dict) else {}
        raw_adjustments = _strip_local_paths_from_obj(
            data.get("pa") if isinstance(data.get("pa"), dict) else {}
        )
        raw_lut_bundle = data.get("lb") if isinstance(data.get("lb"), dict) else None
        lut_bundle = PresetLutBundle.model_validate(raw_lut_bundle) if raw_lut_bundle else None
        has_external_lut = bool(lut_bundle is not None or raw_adjustments.get("lut"))
        if has_external_lut:
            warnings.append("该预设引用了外部 3D LUT 资产；若本机尚未安装对应 LUT，需通过 .pcpack.zip 导入伴生 LUT。")

        raw_author = data.get("a") if isinstance(data.get("a"), dict) else {}
        author_url = raw_author.get("url")
        if isinstance(author_url, str) and not author_url.startswith("https://"):
            author_url = None
        author = PresetAuthor(
            name=str(raw_author.get("name") or "Community Creator").strip()[:60] or "Community Creator",
            url=author_url,
            license=str(raw_author.get("license") or "CC0-1.0")[:60],
        )

        role_profiles = (
            RoleProfileConfig.model_validate(data["rp"])
            if isinstance(data.get("rp"), dict)
            else None
        )
        combo_refs = (
            ComboRefs.model_validate(data["cr"])
            if isinstance(data.get("cr"), dict)
            else None
        )

        req = PresetV2CreateRequest(
            kind=kind,
            name=str(data.get("n") or "社区分享预设").strip()[:60] or "社区分享预设",
            category=str(data.get("c") or "社区分享").strip()[:40] or "社区分享",
            tags=[str(t).strip()[:24] for t in (data.get("t") or []) if str(t).strip()][:16] or ["社区分享"],
            description=str(data.get("d") or "").strip()[:240],
            author=author,
            origin=PresetOrigin(
                source="community",
                imported_at=_utc_now_iso(),
                fidelity_note="通过开放 PC2 分享协议校验导入（已剥离单图路径）",
            ),
            scopes=scopes,
            default_strength=float(data.get("ds", 1.0)),
            child_safe=bool(data.get("cs", False)),
            role_profiles=role_profiles,
            payload=PresetPayload(
                strengths=raw_strengths,
                adjustments=raw_adjustments,
                lut_bundle=lut_bundle,
            ),
            combo_refs=combo_refs,
        )
        validated = _validate_request_via_preset_v2(req)
        return CommunityInstallPreview(
            source_type="pc2",
            source_label=source_label,
            has_external_lut=has_external_lut,
            warnings=warnings,
            preset=validated,
            share_code=token,
        )

    # Legacy PC1- backward compatibility
    try:
        decoded_bytes = _b64url_decode(token[len(PC1_PREFIX) :])
        if len(decoded_bytes) > MAX_DECOMPRESSED_BYTES:
            raise ValueError("PC1 分享码体积超出限制。")
        data = json.loads(decoded_bytes.decode("utf-8"))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"PC1 分享码无法解码：{exc}") from exc

    if not isinstance(data, dict) or data.get("v") != 1 or not isinstance(data.get("p"), str):
        raise ValueError("PC1 分享码版本无效或缺少基准预设信息。")

    raw_strengths = data.get("s") if isinstance(data.get("s"), dict) else {}
    raw_adjustments = _strip_local_paths_from_obj(
        data.get("a") if isinstance(data.get("a"), dict) else {}
    )
    scopes = detect_non_neutral_scopes(raw_strengths, raw_adjustments)
    has_p = any(s in PORTRAIT_SCOPES for s in scopes)
    has_s = any(s in SCENE_SCOPES for s in scopes)
    if has_p and has_s:
        inferred_kind: PresetKind = "combo"
    elif has_s:
        inferred_kind = "scene"
    else:
        inferred_kind = "portrait"

    has_external_lut = bool(raw_adjustments.get("lut"))
    if has_external_lut:
        warnings.append("该旧版分享码包含 LUT 引用，若本机缺失该 LUT 将仅保留其余白盒滑块。")

    req = PresetV2CreateRequest(
        kind=inferred_kind,
        name=str(data.get("n") or "分享预设").strip()[:60] or "分享预设",
        category=str(data.get("c") or "社区分享").strip()[:40] or "社区分享",
        tags=["社区分享", "PC1 兼容"],
        description=str(data.get("d") or "由旧版 PC1 分享码自动升级转换。").strip()[:240],
        author=PresetAuthor(name="Community Creator"),
        origin=PresetOrigin(
            source="community",
            imported_at=_utc_now_iso(),
            fidelity_note="由 PC1 分享码向下兼容转换并剥离单图路径",
        ),
        scopes=scopes,
        child_safe=str(data.get("p", "")).strip() == "child_safe",
        payload=PresetPayload(strengths=raw_strengths, adjustments=raw_adjustments),
    )
    validated = _validate_request_via_preset_v2(req)
    return CommunityInstallPreview(
        source_type="pc1",
        source_label=f"{source_label} (PC1 兼容)",
        has_external_lut=has_external_lut,
        warnings=warnings,
        preset=validated,
        share_code=token,
    )


def build_deep_link_url(share_code: str) -> str:
    """Build a `portraitcraft://preset/install?code=...` one-click deep link."""
    return f"{DEEP_LINK_SCHEME}://preset/install?code={quote(share_code, safe='')}"


def parse_deep_link_url(raw_url: str) -> dict[str, str | None]:
    """Strictly parse a `portraitcraft://preset/install?...` deep link."""
    cleaned = str(raw_url or "").strip()
    if not cleaned or len(cleaned) > MAX_SHARE_CODE_LEN:
        raise ValueError("深度链接为空或超出安全长度限制。")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != DEEP_LINK_SCHEME:
        raise ValueError(f"不受支持的深度链接协议：{parsed.scheme}://")
    route = f"{parsed.netloc}{parsed.path}".strip("/").lower()
    if route != "preset/install":
        raise ValueError(f"不受支持的深度链接操作：{route}")

    qs = parse_qs(parsed.query)
    code = (qs.get("code") or qs.get("preset") or [None])[0]
    url = (qs.get("url") or [None])[0]
    sha256 = (qs.get("sha256") or [None])[0]

    if code:
        code = code.strip()
    if url:
        url = url.strip()
    if sha256:
        sha256 = sha256.strip().lower()
        if not _SHA256_RE.fullmatch(sha256):
            raise ValueError("深度链接中的 sha256 校验和格式无效。")

    if not code and not url:
        raise ValueError("深度链接缺少 code 或 url 安装参数。")
    return {"code": code, "url": url, "sha256": sha256}


def build_community_publish_bundle(preset: PresetV2) -> dict[str, Any]:
    """Generate a sanitized PC2 share code, deep link, and prefilled GitHub submission URL."""
    code = encode_pc2_share_code(preset)
    deep_link = build_deep_link_url(code)
    kind_label = {
        "portrait": "人物预设",
        "scene": "场景色彩",
        "combo": "组合预设",
        "modifier": "专项微调",
    }[preset.kind]
    params = urlencode(
        {
            "template": "preset-share.yml",
            "labels": "preset-share",
            "title": f"[{kind_label}] {preset.name}",
            "preset_name": preset.name,
            "category": preset.category,
            "payload": code,
        }
    )
    return {
        "preset_id": preset.id,
        "preset_name": preset.name,
        "kind": preset.kind,
        "scopes": list(preset.scopes),
        "share_code": code,
        "code_length": len(code),
        "deep_link": deep_link,
        "github_submit_url": f"{OFFICIAL_ISSUE_NEW_BASE}?{params}",
        "sanitized": True,
    }


# ---------------------------------------------------------------------------
# 2. Open Preset Feed (`feed.json`) Schema & Offline-Resilient Subscription Service
# ---------------------------------------------------------------------------


class FeedPresetEntry(BaseModel):
    """Single discoverable preset card inside an Open Feed (`feed.json`)."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=96)
    name: str = Field(min_length=1, max_length=60)
    kind: PresetKind = "scene"
    category: str = Field(default="社区精选", min_length=1, max_length=40)
    tags: list[str] = Field(default_factory=list, max_length=16)
    description: str = Field(default="", max_length=240)
    author: PresetAuthor = Field(default_factory=lambda: PresetAuthor(name="Community"))
    scopes: list[PresetScope] = Field(default_factory=lambda: ["scene.tone_color"])
    child_safe: bool = False
    preview_image: str | None = Field(default=None, max_length=500)
    swatch: str | None = Field(default=None, max_length=64)
    share_code: str | None = Field(default=None, max_length=MAX_SHARE_CODE_LEN)
    preset_url: str | None = Field(default=None, max_length=1024)
    sha256: str | None = Field(default=None, max_length=64)
    has_external_lut: bool = False
    feed_id: str | None = None
    feed_name: str | None = None
    # Embedded validated PresetV2-like payload for instant zero-network live trial in desktop UI
    preview_preset: dict[str, Any] | None = None

    @field_validator("preview_image")
    @classmethod
    def _safe_preview_img(cls, value: str | None) -> str | None:
        if not value:
            return None
        v = value.strip()
        return v if v.startswith("https://") else None

    @field_validator("sha256")
    @classmethod
    def _valid_sha256(cls, value: str | None) -> str | None:
        if not value:
            return None
        v = value.strip().lower()
        if not _SHA256_RE.fullmatch(v):
            raise ValueError("Feed 条目 sha256 必须是 64 位小写十六进制。")
        return v


class OpenPresetFeed(BaseModel):
    """Open decentralized `feed.json` specification (`portrait-craft.preset-feed` v1)."""

    model_config = ConfigDict(extra="ignore")

    schema_name: Literal["portrait-craft.preset-feed"] = Field(
        default="portrait-craft.preset-feed", alias="schema"
    )
    version: Literal[1] = 1
    id: str | None = Field(default=None, max_length=64)
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=300)
    homepage: str | None = Field(default=None, max_length=300)
    updated_at: str | None = Field(default=None, max_length=40)
    entries: list[FeedPresetEntry] = Field(default_factory=list, max_length=MAX_FEED_ENTRIES)


class FeedSubscription(BaseModel):
    """Locally persisted third-party `feed.json` subscription."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=1, max_length=80)
    url: str = Field(min_length=8, max_length=1024)
    description: str = Field(default="", max_length=300)
    official: bool = False
    added_at: str
    last_synced_at: str | None = None


def _build_official_seed_entries() -> list[FeedPresetEntry]:
    """Curated official community picks available offline even on first launch."""
    seeds: list[tuple[str, str, str, str]] = [
        (
            "builtin:portrait:bridal_radiance",
            "社区精选 · 晨袍新娘通透肌",
            "Portrait Craft 摄影师共创",
            "柔和全身肤色统一 + 礼服祛褶 + 轻水光高光，保留 93% 真实毛孔。",
        ),
        (
            "builtin:portrait:male_sculpt",
            "社区精选 · 男士商拍骨相",
            "Portrait Craft 摄影师共创",
            "保留胡茬与原生肌理，只做控油与立体光影，绝不娘化磨皮。",
        ),
        (
            "builtin:portrait:child_safe",
            "社区精选 · 亲子幼童柔护",
            "Portrait Craft 摄影师共创",
            "强制护童锁，禁用液化与瘦脸，仅柔化泛红与碎发。",
        ),
        (
            "builtin:scene:fuji_classic_chrome",
            "社区精选 · 富士青绿街拍",
            "Portrait Craft 调色组",
            "经典低饱和胶片绿调 + 硬朗暗部层次，套用后右侧滑块全可手调。",
        ),
        (
            "builtin:scene:forest_wedding",
            "社区精选 · 森系婚礼白纱",
            "Portrait Craft 调色组",
            "干净白纱高光 + 温柔青绿草木 HSL，叠加任意人物预设不串味。",
        ),
        (
            "builtin:combo:sunset_backlit_editorial",
            "社区精选 · 落日逆光人像套装",
            "Portrait Craft 摄影师共创",
            "一键同步装配人物 + 暖阳逆光场景两槽位，双滑块独立控强度。",
        ),
    ]
    out: list[FeedPresetEntry] = []
    for builtin_id, title, author_name, desc in seeds:
        base = BUILTIN_PRESETS_V2_BY_ID.get(builtin_id)
        if base is None:
            continue
        cloned = base.model_copy(
            update={
                "id": f"official-plaza:{base.id.split(':')[-1]}",
                "name": title,
                "description": desc,
                "builtin": False,
                "author": PresetAuthor(name=author_name, url=f"https://github.com/{GITHUB_REPO}"),
                "origin": PresetOrigin(source="community", fidelity_note="官方社区开放精选，100% 白盒可调"),
            }
        )
        code = encode_pc2_share_code(cloned)
        out.append(
            FeedPresetEntry(
                id=cloned.id,
                name=cloned.name,
                kind=cloned.kind,
                category=cloned.category,
                tags=list(cloned.tags) + ["官方精选"],
                description=cloned.description,
                author=cloned.author,
                scopes=list(cloned.scopes),
                child_safe=cloned.child_safe,
                swatch=cloned.swatch,
                share_code=code,
                has_external_lut=False,
                feed_id="official-curated",
                feed_name="官方开放广场",
                preview_preset=cloned.dump_public(),
            )
        )
    return out


class CommunityPresetService:
    """Manages Open Feeds, offline disk caching, GitHub plaza sync, and verified installs."""

    def __init__(
        self,
        root: Path,
        preset_library: PresetV2Library,
        *,
        http_transport: httpx.AsyncBaseTransport | None = None,
        allow_private_urls_for_tests: bool = False,
    ) -> None:
        self.root = Path(root)
        self.preset_library = preset_library
        self._http_transport = http_transport
        self._allow_private_urls_for_tests = allow_private_urls_for_tests
        self._lock = threading.RLock()

    @property
    def _feeds_file(self) -> Path:
        return self.root / "feeds.json"

    @property
    def _cache_dir(self) -> Path:
        return self.root / "cache"

    def _ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _write_atomic(self, target: Path, content: bytes) -> None:
        self._ensure_dirs()
        tmp = target.parent / f".{uuid.uuid4().hex}.tmp"
        try:
            with tmp.open("xb") as f:
                f.write(content)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)

    def _cache_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self._cache_dir / f"{digest}.json"

    def _read_cache(self, key: str) -> dict[str, Any] | None:
        path = self._cache_path(key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def _write_cache(self, key: str, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        if len(raw) <= MAX_FEED_BYTES * 2:
            self._write_atomic(self._cache_path(key), raw)

    def list_feeds(self) -> list[FeedSubscription]:
        with self._lock:
            if not self._feeds_file.is_file():
                return []
            try:
                raw = json.loads(self._feeds_file.read_text(encoding="utf-8"))
                if not isinstance(raw, list):
                    return []
                return [FeedSubscription.model_validate(item) for item in raw]
            except (OSError, ValueError):
                return []

    def _save_feeds(self, feeds: list[FeedSubscription]) -> None:
        payload = json.dumps([f.model_dump(mode="json") for f in feeds], ensure_ascii=False, indent=2).encode("utf-8")
        self._write_atomic(self._feeds_file, payload)

    async def _http_get_bounded(self, url: str, *, max_bytes: int, headers: dict[str, str] | None = None) -> bytes:
        timeout = httpx.Timeout(HTTP_TIMEOUT_SECONDS)
        async with httpx.AsyncClient(timeout=timeout, transport=self._http_transport) as client:
            request = client.build_request("GET", url, headers=headers)
            redirects = 0
            while True:
                validate_remote_https_url(
                    str(request.url), allow_private_for_tests=self._allow_private_urls_for_tests,
                )
                response = await client.send(request, follow_redirects=False, stream=True)
                try:
                    if response.next_request is not None:
                        if redirects == MAX_HTTP_REDIRECTS:
                            raise ValueError("远端重定向次数超过上限。")
                        request = response.next_request
                        redirects += 1
                        continue
                    if response.status_code >= 400:
                        raise ValueError(f"远端返回 HTTP {response.status_code}")
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes(chunk_size=32_768):
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f"远端资源超过 {max_bytes // 1024} KB 安全大小上限。")
                        chunks.append(chunk)
                    return b"".join(chunks)
                finally:
                    await response.aclose()

    def _parse_and_hydrate_feed(
        self,
        raw_bytes: bytes,
        *,
        feed_id: str,
        fallback_name: str,
    ) -> tuple[OpenPresetFeed, list[FeedPresetEntry]]:
        try:
            data = json.loads(raw_bytes.decode("utf-8-sig"))
        except Exception as exc:
            raise ValueError(f"feed.json 语法无效：{exc}") from exc
        if not isinstance(data, dict) or data.get("schema") != "portrait-craft.preset-feed":
            raise ValueError("不是有效的 Portrait Craft Open Feed (schema 须为 portrait-craft.preset-feed)。")
        feed = OpenPresetFeed.model_validate(data)
        valid_entries: list[FeedPresetEntry] = []
        for entry in feed.entries:
            hydrated_preview: dict[str, Any] | None = None
            has_lut = entry.has_external_lut
            if entry.share_code:
                try:
                    decoded = decode_share_code(entry.share_code, source_label=feed.name)
                    has_lut = has_lut or decoded.has_external_lut
                    hydrated_preview = PresetV2(
                        id=f"feed:{feed_id}:{entry.id}"[:96],
                        kind=decoded.preset.kind,
                        name=entry.name or decoded.preset.name,
                        category=entry.category or decoded.preset.category,
                        tags=entry.tags or decoded.preset.tags,
                        description=entry.description or decoded.preset.description,
                        builtin=False,
                        author=entry.author,
                        origin=PresetOrigin(source="community", fidelity_note=f"来自订阅源：{feed.name}"),
                        scopes=decoded.preset.scopes,
                        default_strength=decoded.preset.default_strength,
                        child_safe=decoded.preset.child_safe,
                        role_profiles=decoded.preset.role_profiles,
                        payload=decoded.preset.payload,
                        combo_refs=decoded.preset.combo_refs,
                    ).dump_public()
                except ValueError:
                    # Skip malformed or child-safe violating entries inside third-party feed!
                    continue
            elif entry.preset_url:
                try:
                    validate_remote_https_url(
                        entry.preset_url,
                        allow_private_for_tests=self._allow_private_urls_for_tests,
                    )
                except ValueError:
                    continue
            else:
                continue

            valid_entries.append(
                entry.model_copy(
                    update={
                        "feed_id": feed_id,
                        "feed_name": feed.name or fallback_name,
                        "has_external_lut": has_lut,
                        "preview_preset": hydrated_preview,
                    }
                )
            )
        return feed, valid_entries

    async def add_feed(self, url: str, name: str | None = None) -> dict[str, Any]:
        clean_url = validate_remote_https_url(
            url, allow_private_for_tests=self._allow_private_urls_for_tests
        )
        existing = self.list_feeds()
        if any(f.url == clean_url for f in existing):
            raise ValueError("已订阅过该预设源 URL。")
        if len(existing) >= MAX_SUBSCRIBED_FEEDS:
            raise ValueError(f"最多同时订阅 {MAX_SUBSCRIBED_FEEDS} 个第三方预设源。")

        raw_bytes = await self._http_get_bounded(clean_url, max_bytes=MAX_FEED_BYTES)
        feed_id = f"feed-{hashlib.sha256(clean_url.encode('utf-8')).hexdigest()[:10]}"
        feed, entries = self._parse_and_hydrate_feed(
            raw_bytes,
            feed_id=feed_id,
            fallback_name=name or urlparse(clean_url).hostname or "第三方预设源",
        )
        now = _utc_now_iso()
        sub = FeedSubscription(
            id=feed_id,
            name=(name or "").strip()[:80] or feed.name,
            url=clean_url,
            description=feed.description,
            official=False,
            added_at=now,
            last_synced_at=now,
        )
        with self._lock:
            feeds = self.list_feeds()
            feeds.append(sub)
            self._save_feeds(feeds)
            self._write_cache(
                clean_url,
                {
                    "synced_at": now,
                    "feed_name": sub.name,
                    "entries": [e.model_dump(mode="json") for e in entries],
                },
            )
        return {
            "feed": sub.model_dump(mode="json"),
            "entries_count": len(entries),
        }

    def remove_feed(self, feed_id: str) -> bool:
        if not _FEED_ID_RE.fullmatch(feed_id):
            raise ValueError("无效的订阅源 ID。")
        with self._lock:
            feeds = self.list_feeds()
            kept = [f for f in feeds if f.id != feed_id]
            if len(kept) == len(feeds):
                return False
            self._save_feeds(kept)
            return True

    async def _fetch_github_community_entries(self, *, refresh: bool) -> tuple[list[FeedPresetEntry], str]:
        cache_key = "github_official_issues_v1"
        cached = self._read_cache(cache_key)
        if cached and not refresh:
            try:
                return [FeedPresetEntry.model_validate(e) for e in cached.get("entries", [])], "cached"
            except ValueError:
                pass
        try:
            raw = await self._http_get_bounded(
                OFFICIAL_GITHUB_ISSUES_API,
                max_bytes=MAX_FEED_BYTES,
                headers={"Accept": "application/vnd.github+json", "User-Agent": "PortraitCraft-Desktop"},
            )
            issues = json.loads(raw.decode("utf-8"))
            if not isinstance(issues, list):
                raise ValueError("GitHub 返回格式异常")
            entries: list[FeedPresetEntry] = []
            for issue in issues:
                if not isinstance(issue, dict) or issue.get("pull_request"):
                    continue
                body = str(issue.get("body") or "")
                num = issue.get("number")
                author_login = str((issue.get("user") or {}).get("login") or "community")
                try:
                    decoded = decode_share_code(body, source_label=f"GitHub 社区 #{num}")
                except ValueError:
                    continue
                preview_obj = PresetV2(
                    id=f"gh-issue-{num}",
                    kind=decoded.preset.kind,
                    name=decoded.preset.name,
                    category=decoded.preset.category,
                    tags=list(decoded.preset.tags),
                    description=decoded.preset.description,
                    builtin=False,
                    author=PresetAuthor(name=author_login, url=f"https://github.com/{author_login}"),
                    origin=decoded.preset.origin,
                    scopes=decoded.preset.scopes,
                    default_strength=decoded.preset.default_strength,
                    child_safe=decoded.preset.child_safe,
                    role_profiles=decoded.preset.role_profiles,
                    payload=decoded.preset.payload,
                    combo_refs=decoded.preset.combo_refs,
                ).dump_public()
                entries.append(
                    FeedPresetEntry(
                        id=f"gh-issue-{num}",
                        name=decoded.preset.name,
                        kind=decoded.preset.kind,
                        category=decoded.preset.category,
                        tags=list(decoded.preset.tags),
                        description=decoded.preset.description or f"社区投稿 #{num}",
                        author=PresetAuthor(name=f"@{author_login}", url=f"https://github.com/{author_login}"),
                        scopes=list(decoded.preset.scopes),
                        child_safe=decoded.preset.child_safe,
                        share_code=decoded.share_code,
                        has_external_lut=decoded.has_external_lut,
                        feed_id="official-github",
                        feed_name="官方 GitHub 广场",
                        preview_preset=preview_obj,
                    )
                )
            self._write_cache(
                cache_key,
                {"synced_at": _utc_now_iso(), "entries": [e.model_dump(mode="json") for e in entries]},
            )
            return entries, "live"
        except Exception:
            if cached:
                try:
                    return [FeedPresetEntry.model_validate(e) for e in cached.get("entries", [])], "cached"
                except ValueError:
                    pass
            return [], "offline_fallback"

    async def get_catalog(self, *, refresh: bool = False) -> dict[str, Any]:
        """Aggregate official curated picks, GitHub community issues, and custom `feed.json` feeds."""
        entries: list[FeedPresetEntry] = []
        source_statuses: list[dict[str, Any]] = []
        offline_degraded = False

        # 1) Custom subscribed third-party feeds
        feeds = self.list_feeds()
        for sub in feeds:
            cached = self._read_cache(sub.url)
            loaded_entries: list[FeedPresetEntry] = []
            status = "live"
            if cached and not refresh:
                try:
                    loaded_entries = [FeedPresetEntry.model_validate(e) for e in cached.get("entries", [])]
                    status = "cached"
                except ValueError:
                    loaded_entries = []
            if not loaded_entries or refresh:
                try:
                    raw = await self._http_get_bounded(sub.url, max_bytes=MAX_FEED_BYTES)
                    _, loaded_entries = self._parse_and_hydrate_feed(
                        raw, feed_id=sub.id, fallback_name=sub.name
                    )
                    self._write_cache(
                        sub.url,
                        {
                            "synced_at": _utc_now_iso(),
                            "feed_name": sub.name,
                            "entries": [e.model_dump(mode="json") for e in loaded_entries],
                        },
                    )
                    status = "live"
                except Exception:
                    offline_degraded = True
                    if cached:
                        try:
                            loaded_entries = [
                                FeedPresetEntry.model_validate(e) for e in cached.get("entries", [])
                            ]
                            status = "cached"
                        except ValueError:
                            status = "offline"
                    else:
                        status = "offline"
            entries.extend(loaded_entries)
            source_statuses.append(
                {
                    "id": sub.id,
                    "name": sub.name,
                    "url": sub.url,
                    "official": False,
                    "status": status,
                    "count": len(loaded_entries),
                }
            )

        # 2) Official GitHub Issues plaza
        gh_entries, gh_status = await self._fetch_github_community_entries(refresh=refresh)
        if gh_status == "offline_fallback":
            offline_degraded = True
        entries.extend(gh_entries)
        source_statuses.append(
            {
                "id": "official-github",
                "name": "官方 GitHub 广场",
                "url": OFFICIAL_GITHUB_ISSUES_API,
                "official": True,
                "status": gh_status,
                "count": len(gh_entries),
            }
        )

        # 3) Always include official offline-resilient curated picks
        seed_entries = _build_official_seed_entries()
        entries.extend(seed_entries)

        return {
            "count": len(entries),
            "offline_degraded": offline_degraded,
            "sources": source_statuses,
            "feeds": [f.model_dump(mode="json") for f in feeds],
            "entries": [e.model_dump(mode="json") for e in entries],
        }

    async def preview_install(
        self,
        *,
        code: str | None = None,
        url: str | None = None,
        deep_link: str | None = None,
        expected_sha256: str | None = None,
    ) -> CommunityInstallPreview:
        """Resolve & validate a share code, deep link, or remote `.pcpreset` URL without saving yet."""
        if deep_link:
            parsed_dl = parse_deep_link_url(deep_link)
            code = parsed_dl["code"]
            url = parsed_dl["url"]
            expected_sha256 = parsed_dl["sha256"] or expected_sha256

        if code:
            return decode_share_code(code, source_label="社区一键安装" if deep_link else "分享码")

        if not url:
            raise ValueError("请提供分享码、深度链接或远程 .pcpreset 链接。")

        clean_url = validate_remote_https_url(
            url, allow_private_for_tests=self._allow_private_urls_for_tests
        )
        raw = await self._http_get_bounded(clean_url, max_bytes=MAX_PRESET_FILE_BYTES)
        if expected_sha256:
            expected = expected_sha256.strip().lower()
            if not _SHA256_RE.fullmatch(expected):
                raise ValueError("期望的 SHA-256 校验和格式无效。")
            actual = hashlib.sha256(raw).hexdigest()
            if actual != expected:
                raise ValueError("远程预设文件 SHA-256 校验和不匹配，文件可能被篡改，已拦截安装。")

        try:
            parsed_json = json.loads(raw.decode("utf-8-sig"))
        except Exception as exc:
            raise ValueError(f"远程 .pcpreset JSON 语法无效：{exc}") from exc
        if not isinstance(parsed_json, dict) or parsed_json.get("schema") != "portrait-craft.preset":
            raise ValueError("远程文件不是有效的 Portrait Craft Preset v2 (.pcpreset)。")

        scrubbed = _strip_local_paths_from_obj(parsed_json)
        validated_v2 = PresetV2.model_validate(scrubbed)
        has_lut = bool(validated_v2.payload.lut_bundle or validated_v2.payload.adjustments.get("lut"))
        warnings: list[str] = []
        if has_lut:
            warnings.append("该远程预设包含外部 3D LUT 引用，请确保已安装对应 LUT 或下载完整 .pcpack.zip。")

        req = PresetV2CreateRequest(
            kind=validated_v2.kind,
            name=validated_v2.name,
            category=validated_v2.category,
            tags=validated_v2.tags or ["社区预设"],
            description=validated_v2.description,
            author=validated_v2.author,
            origin=PresetOrigin(
                source="community",
                imported_at=_utc_now_iso(),
                fidelity_note=f"来自远程开放源 {urlparse(clean_url).hostname}（已校验 Schema 与护童锁）",
            ),
            scopes=validated_v2.scopes,
            default_strength=validated_v2.default_strength,
            child_safe=validated_v2.child_safe,
            role_profiles=validated_v2.role_profiles,
            payload=validated_v2.payload,
            combo_refs=validated_v2.combo_refs,
            thumbnail=validated_v2.thumbnail,
        )
        validated_req = _validate_request_via_preset_v2(req)
        return CommunityInstallPreview(
            source_type="remote_url",
            source_label=urlparse(clean_url).hostname or "远程开放源",
            source_url=clean_url,
            has_external_lut=has_lut,
            warnings=warnings,
            preset=validated_req,
            share_code=encode_pc2_share_code(validated_req),
        )

    async def confirm_install(
        self,
        *,
        code: str | None = None,
        url: str | None = None,
        deep_link: str | None = None,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Validate and persist a community preset into the local open directory library."""
        preview = await self.preview_install(
            code=code,
            url=url,
            deep_link=deep_link,
            expected_sha256=expected_sha256,
        )
        created = self.preset_library.create(preview.preset)
        return {
            "installed": True,
            "preset": created.dump_public(),
            "warnings": preview.warnings,
            "has_external_lut": preview.has_external_lut,
        }
