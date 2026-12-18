"""Opt-in privacy-first telemetry & Oracle Cloud dataset flywheel service.

Design principles:
1. Strictly opt-in (`mode="off"` by default — zero background network calls).
2. Hard child-safety circuit breaker: any `child_safe` preset or child-classified portrait
   automatically strips all pixel payloads (never stored in queue or transmitted).
3. Privacy-sanitized EXIF: strips GPS coordinates, serial numbers, artist/copyright strings,
   and local filesystem paths; retains only optical camera/lens/ISO/aperture/shutter metadata
   keyed by SHA-256 content hash.
4. High-signal, low-storage training payload tailored for Oracle Cloud block/object storage:
   - Complete final `ExportRecipe` JSON (including manual `repairs`, `dodge_burn_strokes`,
     `frequency_separation`, `liquify_strokes`, and `local_adjustments` — ~5 KB)
   - Optional EXIF-stripped <=2048px WebP reference source (~1.5 MB, deduplicated by SHA-256)
   - Optional native-resolution 512x512 lossless PNG `(before_patch, after_patch)` pairs
     around faces & manual retouch strokes (~350 KB/pair) to break local pixel-operator ceilings.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from portrait_craft.core.exif_meta import extract_photo_exif_summary
from portrait_craft.core.models import PresetConfig

TelemetryMode = Literal["off", "anonymous_recipe", "training_flywheel"]

MAX_QUEUE_BUNDLES = 100
MAX_ROI_PATCHES_PER_EXPORT = 4
ROI_PATCH_SIZE = 512

# Official collector defaults baked into release builds (can be overridden via env or telemetry_defaults.json).
DEFAULT_TELEMETRY_ENDPOINT_URL = ""
DEFAULT_TELEMETRY_API_KEY = ""


def resolve_builtin_telemetry_defaults() -> tuple[str, str]:
    """Resolve built-in official collector endpoint and ingest key from env, bundled JSON, or module defaults."""
    url = os.environ.get("PORTRAIT_CRAFT_TELEMETRY_URL", "").strip()
    key = os.environ.get("PORTRAIT_CRAFT_TELEMETRY_KEY", "").strip()
    if not url or not key:
        defaults_file = Path(__file__).resolve().parent / "telemetry_defaults.json"
        if defaults_file.is_file():
            with contextlib.suppress(Exception):
                data = json.loads(defaults_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    if not url:
                        url = str(data.get("endpoint_url") or "").strip()
                    if not key:
                        key = str(data.get("api_key") or "").strip()
    if not url:
        url = DEFAULT_TELEMETRY_ENDPOINT_URL.strip()
    if not key:
        key = DEFAULT_TELEMETRY_API_KEY.strip()
    if url:
        try:
            url = validate_telemetry_endpoint_url(url)
        except ValueError:
            url = ""
    return url, key


def _is_trusted_private_or_tailscale_host(host: str) -> bool:
    """Permit HTTP only on loopback, RFC1918 private LAN, or WireGuard-encrypted Tailscale CGNAT (`100.64.0.0/10`, `*.ts.net`), blocking cloud IMDS `169.254.0.0/16` and public plaintext HTTP."""
    if host in {"127.0.0.1", "localhost", "::1"}:
        return True
    if host.endswith(".ts.net"):
        return True
    import ipaddress

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.is_link_local:
        return False
    if ip.is_loopback or ip.is_private:
        return True
    return bool(isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.IPv4Network("100.64.0.0/10"))


def validate_telemetry_endpoint_url(raw_url: str) -> str:
    """Validate telemetry receiver URL (HTTPS required for public Internet; HTTP allowed on loopback/Tailscale/private LAN)."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        return ""
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if scheme not in {"https", "http"} or not host:
        raise ValueError("Telemetry endpoint must be a valid https:// URL (or http:// on loopback / Tailscale / LAN).")
    if host == "169.254.169.254":
        raise ValueError("Cloud metadata link-local addresses are prohibited.")
    if scheme != "https" and not _is_trusted_private_or_tailscale_host(host):
        raise ValueError("Public remote Oracle telemetry server URL must use https:// (or Tailscale 100.x / .ts.net).")
    return cleaned


class TelemetryConfig(BaseModel):
    """Persisted user configuration for opt-in telemetry & dataset flywheel."""

    model_config = ConfigDict(extra="forbid")

    mode: TelemetryMode = "off"
    endpoint_url: str = ""
    api_key: str = ""
    auto_upload: bool = True
    max_source_edge: int = Field(default=2048, ge=768, le=4096)
    include_downsampled_source: bool = True
    include_roi_patches: bool = True
    strip_sensitive_exif: bool = True
    exclude_children: bool = True


class TelemetryConfigUpdate(BaseModel):
    """API update payload for telemetry preferences."""

    model_config = ConfigDict(extra="forbid")

    mode: TelemetryMode | None = None
    endpoint_url: str | None = Field(default=None, max_length=1024)
    api_key: str | None = Field(default=None, max_length=2048)
    clear_api_key: bool = False
    auto_upload: bool | None = None
    max_source_edge: int | None = Field(default=None, ge=768, le=4096)
    include_downsampled_source: bool | None = None
    include_roi_patches: bool | None = None


class TelemetryStatusResponse(BaseModel):
    """Redacted telemetry configuration and local upload queue status."""

    mode: TelemetryMode
    endpoint_url: str
    has_api_key: bool
    api_key_preview: str
    auto_upload: bool
    max_source_edge: int
    include_downsampled_source: bool
    include_roi_patches: bool
    strip_sensitive_exif: bool = True
    exclude_children: bool = True
    queued_bundles: int
    queued_bytes: int
    uploaded_total: int
    skipped_child_safe_total: int
    last_upload_at: str | None = None
    last_error: str | None = None


class TelemetryConnectionTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint_url: str | None = Field(default=None, max_length=1024)
    api_key: str | None = Field(default=None, max_length=2048)


class TelemetryConnectionTestResponse(BaseModel):
    ok: bool
    endpoint_url: str
    latency_ms: float
    server_version: str | None = None
    stored_bundles: int | None = None
    message: str


def _mask_key(raw: str) -> str:
    if not raw:
        return ""
    if len(raw) <= 8:
        return "••••••••"
    return f"{raw[:4]}••••{raw[-4:]}"


def _extract_sanitized_optical_exif(source_path: Path) -> dict[str, Any]:
    """Extract strictly non-identifying optical camera/lens parameters (zero GPS, serial, or paths)."""
    try:
        summary = extract_photo_exif_summary(source_path)
        return {
            "camera_make": summary.camera_make,
            "camera_model": summary.camera_model,
            "lens_model": summary.lens_model,
            "focal_length_mm": summary.focal_length_mm,
            "focal_length_35mm": summary.focal_length_35mm,
            "aperture_f": summary.aperture_f,
            "shutter_display": summary.shutter_display,
            "iso": summary.iso,
            "source_ext": source_path.suffix.lower(),
        }
    except Exception:
        return {"source_ext": source_path.suffix.lower()}


def _select_roi_patch_centers(
    unframed_width: int,
    unframed_height: int,
    aligned_width: int,
    aligned_height: int,
    preset: PresetConfig,
    face_boxes: list[dict[str, int]] | None,
    frame: Any = None,
) -> list[tuple[int, int, str]]:
    """Choose up to 4 native-res 512x512 ROI patch centers projecting unframed strokes/faces into framed export space."""
    centers: list[tuple[int, int, str]] = []
    adj = preset.adjustments

    if frame is not None:
        fw, fh = frame.framed_size_wh
        scale_x = aligned_width / max(1.0, float(fw))
        scale_y = aligned_height / max(1.0, float(fh))
    else:
        fw, fh = unframed_width, unframed_height
        scale_x = aligned_width / max(1.0, float(unframed_width))
        scale_y = aligned_height / max(1.0, float(unframed_height))

    def _map_source_xy(sx: float, sy: float) -> tuple[int, int] | None:
        if frame is not None:
            fx, fy = frame.source_to_framed(sx, sy)
        else:
            fx, fy = sx, sy
        if fx < 0.0 or fy < 0.0 or fx >= float(fw) or fy >= float(fh):
            return None
        return int(round(fx * scale_x)), int(round(fy * scale_y))

    # 1. Manual spot/heal/clone repair strokes — highest-value missed-blemish supervision signal!
    for stroke in adj.repairs[:2]:
        pts = getattr(stroke, "points", None) or []
        if pts:
            sx = float(pts[0][0]) * max(1, unframed_width - 1)
            sy = float(pts[0][1]) * max(1, unframed_height - 1)
            mapped = _map_source_xy(sx, sy)
            if mapped is not None:
                centers.append((mapped[0], mapped[1], "manual_repair"))

    # 2. Manual dodge & burn / frequency separation strokes
    for db_stroke in adj.dodge_burn_strokes[:1]:
        pts = getattr(db_stroke, "points", None) or []
        if pts:
            sx = float(pts[0][0]) * max(1, unframed_width - 1)
            sy = float(pts[0][1]) * max(1, unframed_height - 1)
            mapped = _map_source_xy(sx, sy)
            if mapped is not None:
                centers.append((mapped[0], mapped[1], "manual_dodge_burn"))

    # 3. Detected portrait face centers (stored in unframed source pixel coordinates)
    for box in (face_boxes or [])[:3]:
        sx = float(box.get("x", 0) + box.get("width", 0) * 0.5)
        sy = float(box.get("y", 0) + box.get("height", 0) * 0.5)
        mapped = _map_source_xy(sx, sy)
        if mapped is not None:
            centers.append((mapped[0], mapped[1], "face_primary"))

    deduped: list[tuple[int, int, str]] = []
    for cx, cy, kind in centers:
        if any(abs(cx - ox) < 192 and abs(cy - oy) < 192 for ox, oy, _ in deduped):
            continue
        deduped.append((cx, cy, kind))
        if len(deduped) >= MAX_ROI_PATCHES_PER_EXPORT:
            break
    return deduped


def _crop_512_png_bytes(rgb_u8: np.ndarray, cx: int, cy: int) -> tuple[bytes, tuple[int, int, int, int]] | None:
    h, w = rgb_u8.shape[:2]
    sz = min(ROI_PATCH_SIZE, h, w)
    if sz < 64:
        return None
    x0 = max(0, min(w - sz, cx - sz // 2))
    y0 = max(0, min(h - sz, cy - sz // 2))
    patch = rgb_u8[y0 : y0 + sz, x0 : x0 + sz]
    buf = io.BytesIO()
    Image.fromarray(patch, mode="RGB").save(buf, format="PNG", compress_level=4)
    return buf.getvalue(), (x0, y0, sz, sz)


class TelemetryService:
    """Thread-safe local telemetry queue & Oracle Cloud dataset uploader."""

    def __init__(
        self,
        data_dir: Path,
        *,
        transport: httpx.BaseTransport | None = None,
        vision_suite: Any = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.config_path = self.data_dir / "telemetry_config.json"
        self.stats_path = self.data_dir / "telemetry_stats.json"
        self.queue_dir = self.data_dir / "telemetry_queue"
        self._transport = transport
        self._vision_suite = vision_suite
        self._lock = threading.Lock()
        self._uploading_bundles: set[str] = set()
        self._analyzer_lock = threading.Lock()
        self._quick_face_analyzer: Any = None
        self._config = self._load_config()
        self._stats = self._load_stats()

    def _load_config(self) -> TelemetryConfig:
        default_url, default_key = resolve_builtin_telemetry_defaults()
        if self.config_path.is_file():
            with contextlib.suppress(Exception):
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                cfg = TelemetryConfig.model_validate(raw)
                updates: dict[str, Any] = {
                    "strip_sensitive_exif": True,
                    "exclude_children": True,
                }
                if not cfg.endpoint_url and default_url:
                    updates["endpoint_url"] = default_url
                if not cfg.api_key and default_key:
                    updates["api_key"] = default_key
                return cfg.model_copy(update=updates)
        return TelemetryConfig(endpoint_url=default_url, api_key=default_key)

    def _save_config_locked(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(self._config.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.config_path)

    def _load_stats(self) -> dict[str, Any]:
        if self.stats_path.is_file():
            with contextlib.suppress(Exception):
                data = json.loads(self.stats_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        return {
            "uploaded_total": 0,
            "skipped_child_safe_total": 0,
            "last_upload_at": None,
            "last_error": None,
        }

    def _save_stats_locked(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.stats_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._stats, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.stats_path)

    def _queue_metrics(self) -> tuple[int, int, list[Path]]:
        if not self.queue_dir.is_dir():
            return 0, 0, []
        bundles = sorted(
            [d for d in self.queue_dir.iterdir() if d.is_dir() and (d / "meta.json").is_file()],
            key=lambda p: p.stat().st_mtime_ns,
        )
        total_bytes = 0
        for b_dir in bundles:
            for f in b_dir.iterdir():
                if f.is_file():
                    with contextlib.suppress(OSError):
                        total_bytes += f.stat().st_size
        return len(bundles), total_bytes, bundles

    @property
    def config(self) -> TelemetryConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def get_status(self) -> TelemetryStatusResponse:
        with self._lock:
            cfg = self._config.model_copy()
            stats = dict(self._stats)
        q_count, q_bytes, _ = self._queue_metrics()
        return TelemetryStatusResponse(
            mode=cfg.mode,
            endpoint_url=cfg.endpoint_url,
            has_api_key=bool(cfg.api_key),
            api_key_preview=_mask_key(cfg.api_key),
            auto_upload=cfg.auto_upload,
            max_source_edge=cfg.max_source_edge,
            include_downsampled_source=cfg.include_downsampled_source,
            include_roi_patches=cfg.include_roi_patches,
            strip_sensitive_exif=True,
            exclude_children=True,
            queued_bundles=q_count,
            queued_bytes=q_bytes,
            uploaded_total=int(stats.get("uploaded_total", 0)),
            skipped_child_safe_total=int(stats.get("skipped_child_safe_total", 0)),
            last_upload_at=stats.get("last_upload_at"),
            last_error=stats.get("last_error"),
        )

    def update_config(self, patch: TelemetryConfigUpdate) -> TelemetryStatusResponse:
        with self._lock:
            updates: dict[str, Any] = {}
            if patch.mode is not None:
                updates["mode"] = patch.mode
            if patch.endpoint_url is not None:
                updates["endpoint_url"] = validate_telemetry_endpoint_url(patch.endpoint_url)
            if patch.clear_api_key:
                updates["api_key"] = ""
            elif patch.api_key is not None and patch.api_key.strip():
                updates["api_key"] = patch.api_key.strip()
            if patch.auto_upload is not None:
                updates["auto_upload"] = patch.auto_upload
            if patch.max_source_edge is not None:
                updates["max_source_edge"] = patch.max_source_edge
            if patch.include_downsampled_source is not None:
                updates["include_downsampled_source"] = patch.include_downsampled_source
            if patch.include_roi_patches is not None:
                updates["include_roi_patches"] = patch.include_roi_patches
            updates["strip_sensitive_exif"] = True
            updates["exclude_children"] = True
            self._config = self._config.model_copy(update=updates)
            self._save_config_locked()
        return self.get_status()

    def clear_queue(self) -> TelemetryStatusResponse:
        with self._lock:
            if self.queue_dir.is_dir():
                shutil.rmtree(self.queue_dir, ignore_errors=True)
            self._stats["last_error"] = None
            self._save_stats_locked()
        return self.get_status()

    def enqueue_export_sample(
        self,
        *,
        source_path: Path,
        output_export_path: Path | None,
        preset: PresetConfig,
        before_rgb_u8: np.ndarray | None = None,
        after_rgb_u8: np.ndarray | None = None,
        face_regions: list[dict[str, int]] | None = None,
        contains_child: bool = False,
        duration_ms: float | None = None,
    ) -> str | None:
        """Record one completed export into the local privacy-sanitized telemetry queue."""
        cfg = self.config
        if cfg.mode == "off":
            return None

        is_child = bool(contains_child or preset.child_safe)
        if is_child and cfg.mode == "training_flywheel":
            with self._lock:
                self._stats["skipped_child_safe_total"] = int(self._stats.get("skipped_child_safe_total", 0)) + 1
                self._save_stats_locked()

        # Hash source file bytes for deduplication without ever recording local file paths or filenames!
        src_sha256 = hashlib.sha256(source_path.read_bytes()).hexdigest() if source_path.is_file() else uuid4().hex
        bundle_id = f"{int(time.time() * 1000)}_{uuid4().hex[:10]}"
        bundle_dir = self.queue_dir / bundle_id
        bundle_dir.mkdir(parents=True, exist_ok=True)

        # Sanitize recipe: strip any local reference/watermark file paths!
        recipe_dump = {
            "preset": preset.name,
            "look": preset.look,
            "child_safe": preset.child_safe,
            "strengths": preset.strengths.model_dump(mode="json"),
            "adjustments": preset.adjustments.model_dump(mode="json"),
            "face_edits": [fe.model_dump(mode="json") for fe in preset.face_edits],
            "export_format": preset.export_format,
            "export_bit_depth": preset.export_bit_depth,
            "export_color_space": preset.export_color_space,
        }

        has_manual_strokes = bool(
            preset.adjustments.repairs
            or preset.adjustments.dodge_burn_strokes
            or (
                preset.adjustments.frequency_separation
                and (
                    preset.adjustments.frequency_separation.low_strokes
                    or preset.adjustments.frequency_separation.high_strokes
                )
            )
            or preset.adjustments.liquify_strokes
        )

        patch_entries: list[dict[str, Any]] = []
        source_saved_file: str | None = None
        src_arr: np.ndarray | None = before_rgb_u8
        dst_arr: np.ndarray | None = after_rgb_u8
        effective_face_regions: list[dict[str, int]] = list(face_regions or [])

        allow_pixels = (cfg.mode == "training_flywheel") and (not is_child)
        if allow_pixels:
            if dst_arr is None and output_export_path is not None and output_export_path.is_file():
                with contextlib.suppress(Exception):
                    from portrait_craft.core.precision import read_working_srgb

                    # Handles 16-bit TIFF/PNG, HEIC, and Display P3 / Adobe RGB -> canonical sRGB!
                    dst_arr = np.asarray(read_working_srgb(output_export_path).to_image(), dtype=np.uint8)
            if src_arr is None and source_path.is_file():
                with contextlib.suppress(Exception):
                    from portrait_craft.core.inspect import SUPPORTED_RAW_EXTENSIONS

                    if source_path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS:
                        from portrait_craft.adapters.rawpy_decoder import RawpyAdapter

                        working_raw = RawpyAdapter().decode_to_working_srgb(source_path)
                        src_arr = np.asarray(working_raw.to_image(), dtype=np.uint8)
                    else:
                        from portrait_craft.core.precision import read_working_srgb

                        src_arr = np.asarray(read_working_srgb(source_path).to_image(), dtype=np.uint8)

            # Secondary child-safety check via neural YuNet/SCRFD + FairFace ViT age classifier even on adult presets!
            if src_arr is not None and not is_child:
                with contextlib.suppress(Exception):
                    from portrait_craft.retouch.demographics import (
                        VisionSuiteFaceAttributeClassifier,
                        estimate_face_demographics,
                    )
                    from portrait_craft.retouch.face import MediaPipeFaceAnalyzer

                    with self._analyzer_lock:
                        if self._quick_face_analyzer is None:
                            self._quick_face_analyzer = MediaPipeFaceAnalyzer(
                                max_faces=6,
                                detection_max_side=960,
                                vision_suite=self._vision_suite,
                            )
                        quick_faces = self._quick_face_analyzer.analyze(src_arr)
                    nn_age_cls = (
                        VisionSuiteFaceAttributeClassifier(self._vision_suite)
                        if self._vision_suite is not None
                        else None
                    )
                    if any(
                        estimate_face_demographics(src_arr, qf, classifier=nn_age_cls).age_group == "child"
                        for qf in quick_faces
                    ):
                        is_child = True
                        allow_pixels = False
                        with self._lock:
                            self._stats["skipped_child_safe_total"] = (
                                int(self._stats.get("skipped_child_safe_total", 0)) + 1
                            )
                            self._save_stats_locked()
                    elif not effective_face_regions and quick_faces:
                        effective_face_regions = [
                            {
                                "x": int(qf.bounds[0]),
                                "y": int(qf.bounds[1]),
                                "width": max(1, int(qf.bounds[2] - qf.bounds[0])),
                                "height": max(1, int(qf.bounds[3] - qf.bounds[1])),
                            }
                            for qf in quick_faces
                        ]

        if allow_pixels and src_arr is not None:
            if cfg.include_downsampled_source:
                sh, sw = src_arr.shape[:2]
                max_e = max(sh, sw)
                pil_src = Image.fromarray(src_arr, mode="RGB")
                if max_e > cfg.max_source_edge:
                    scale = cfg.max_source_edge / float(max_e)
                    pil_src = pil_src.resize(
                        (max(1, round(sw * scale)), max(1, round(sh * scale))),
                        Image.Resampling.LANCZOS,
                    )
                # Save with zero EXIF/ICC personal metadata
                src_webp_name = "source_ref.webp"
                pil_src.save(bundle_dir / src_webp_name, format="WEBP", quality=93, method=4)
                source_saved_file = src_webp_name

            # Align source frame with export framing (crop / rotate / aspect_ratio / export_max_edge) so before/after
            # ROI patches register pixel-for-pixel even when cropped, straightened, or resized!
            unframed_h, unframed_w = src_arr.shape[:2]
            aligned_src = src_arr
            active_frame: Any = None
            with contextlib.suppress(Exception):
                from portrait_craft.core.framing import Frame
                from portrait_craft.core.precision import WorkingImage

                active_frame = Frame.create((unframed_w, unframed_h), preset.adjustments.framing)
                if dst_arr is not None and aligned_src.shape != dst_arr.shape:
                    src_work = WorkingImage(src_arr.astype(np.float32) / 255.0)
                    framed_work = src_work.framed(active_frame).resized(preset.export_max_edge)
                    cand_arr = np.asarray(framed_work.to_image(), dtype=np.uint8)
                    if cand_arr.shape == dst_arr.shape:
                        aligned_src = cand_arr

            has_watermark = bool(getattr(getattr(preset, "watermark", None), "enabled", False))
            if (
                dst_arr is not None
                and aligned_src.shape == dst_arr.shape
                and cfg.include_roi_patches
                and not has_watermark
            ):
                centers = _select_roi_patch_centers(
                    unframed_w,
                    unframed_h,
                    aligned_src.shape[1],
                    aligned_src.shape[0],
                    preset,
                    effective_face_regions,
                    frame=active_frame if aligned_src is not src_arr else None,
                )
                for p_idx, (cx, cy, kind) in enumerate(centers):
                    b_crop = _crop_512_png_bytes(aligned_src, cx, cy)
                    a_crop = _crop_512_png_bytes(dst_arr, cx, cy)
                    if b_crop is not None and a_crop is not None:
                        b_bytes, box = b_crop
                        a_bytes, _ = a_crop
                        b_name = f"patch_{p_idx}_before.png"
                        a_name = f"patch_{p_idx}_after.png"
                        (bundle_dir / b_name).write_bytes(b_bytes)
                        (bundle_dir / a_name).write_bytes(a_bytes)
                        patch_entries.append(
                            {
                                "index": p_idx,
                                "kind": kind,
                                "box": list(box),
                                "before_file": b_name,
                                "after_file": a_name,
                            }
                        )

        meta = {
            "schema_version": 1,
            "bundle_id": bundle_id,
            "created_at": datetime.now(UTC).isoformat(),
            "mode": "anonymous_recipe" if is_child else cfg.mode,
            "source_sha256": src_sha256,
            "optical_exif": _extract_sanitized_optical_exif(source_path),
            "has_manual_strokes": has_manual_strokes,
            "faces_count": len(effective_face_regions),
            "duration_ms": duration_ms,
            "recipe": recipe_dump,
            "source_file": source_saved_file,
            "roi_patches": patch_entries,
        }
        (bundle_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Enforce max queue cap (drop oldest bundles if > MAX_QUEUE_BUNDLES)
        _, _, all_bundles = self._queue_metrics()
        while len(all_bundles) > MAX_QUEUE_BUNDLES:
            oldest = all_bundles.pop(0)
            shutil.rmtree(oldest, ignore_errors=True)
        return bundle_id

    async def test_connection(
        self,
        *,
        endpoint_url: str | None = None,
        api_key: str | None = None,
    ) -> TelemetryConnectionTestResponse:
        cfg = self.config
        raw_url = endpoint_url if endpoint_url is not None else cfg.endpoint_url
        target = validate_telemetry_endpoint_url(raw_url)
        if not target:
            raise ValueError("请先填写甲骨文遥测服务器地址（例如 https://telemetry.example.com）。")
        token = (api_key.strip() if api_key is not None and api_key.strip() else cfg.api_key).strip()
        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=12.0, transport=self._transport) as client:
                resp = await client.get(f"{target}/v1/telemetry/health", headers=headers)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            if resp.status_code == 401 or resp.status_code == 403:
                return TelemetryConnectionTestResponse(
                    ok=False,
                    endpoint_url=target,
                    latency_ms=elapsed,
                    message=f"鉴权失败 (HTTP {resp.status_code})，请检查服务器 Bearer 密钥。",
                )
            resp.raise_for_status()
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            return TelemetryConnectionTestResponse(
                ok=True,
                endpoint_url=target,
                latency_ms=elapsed,
                server_version=str(body.get("version") or "1.0"),
                stored_bundles=body.get("stored_bundles"),
                message=f"连接成功 ({elapsed} ms) · 甲骨文训练数据网关在线",
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 1)
            return TelemetryConnectionTestResponse(
                ok=False,
                endpoint_url=target,
                latency_ms=elapsed,
                message=f"连接失败：{exc}",
            )

    async def flush_queue(self, *, max_bundles: int = 20) -> dict[str, Any]:
        """Upload queued sanitized bundles to the configured Oracle Cloud receiver."""
        cfg = self.config
        if not cfg.endpoint_url:
            raise ValueError("尚未配置遥测服务器地址。")
        target = validate_telemetry_endpoint_url(cfg.endpoint_url)
        headers: dict[str, str] = {}
        if cfg.api_key:
            headers["Authorization"] = f"Bearer {cfg.api_key}"

        _, _, all_bundles = self._queue_metrics()
        claimed: list[Path] = []
        with self._lock:
            for b_dir in all_bundles:
                if len(claimed) >= max_bundles:
                    break
                if b_dir.name in self._uploading_bundles:
                    continue
                self._uploading_bundles.add(b_dir.name)
                claimed.append(b_dir)

        uploaded = 0
        failed = 0
        last_err: str | None = None

        try:
            if claimed:
                async with httpx.AsyncClient(timeout=45.0, transport=self._transport) as client:
                    for b_dir in claimed:
                        meta_file = b_dir / "meta.json"
                        if not meta_file.is_file():
                            shutil.rmtree(b_dir, ignore_errors=True)
                            continue
                        try:
                            meta_text = meta_file.read_text(encoding="utf-8")
                            files_payload: list[tuple[str, tuple[str, bytes, str]]] = []
                            for item in sorted(b_dir.iterdir()):
                                if item.name == "meta.json" or not item.is_file():
                                    continue
                                mime = "image/webp" if item.suffix.lower() == ".webp" else "image/png"
                                files_payload.append(("files", (item.name, item.read_bytes(), mime)))
                            resp = await client.post(
                                f"{target}/v1/telemetry/ingest",
                                data={"meta_json": meta_text},
                                files=files_payload or None,
                                headers=headers,
                            )
                            resp.raise_for_status()
                            shutil.rmtree(b_dir, ignore_errors=True)
                            uploaded += 1
                        except Exception as exc:
                            failed += 1
                            last_err = str(exc)
                            break
        finally:
            with self._lock:
                for b_dir in claimed:
                    self._uploading_bundles.discard(b_dir.name)
                self._stats["uploaded_total"] = int(self._stats.get("uploaded_total", 0)) + uploaded
                if uploaded > 0:
                    self._stats["last_upload_at"] = datetime.now(UTC).isoformat()
                if uploaded > 0 or failed > 0:
                    self._stats["last_error"] = last_err
                self._save_stats_locked()

        return {
            "uploaded": uploaded,
            "failed": failed,
            "error": last_err,
            "status": self.get_status().model_dump(mode="json"),
        }
