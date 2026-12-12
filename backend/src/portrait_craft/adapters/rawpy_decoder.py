"""Built-in zero-config 16-bit linear RAW decoder powered by rawpy (LibRaw)."""

from __future__ import annotations

import asyncio
import importlib
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from portrait_craft.adapters.camera_profiles import (
    SENSOR_DCP_CATALOG,
    CameraColorProfile,
    CameraProfileMode,
    SensorDcpEntry,
    apply_camera_color_profile_linear,
    list_camera_color_profiles,
    match_sensor_dcp_entry,
    reconstruct_clipped_highlights_linear,
    resolve_camera_color_profile,
)
from portrait_craft.adapters.photocraft import AdapterExecutionError
from portrait_craft.core.exif_meta import extract_photo_exif_summary
from portrait_craft.core.precision import (
    _PROPHOTO_TO_SRGB_MAT,
    WorkingImage,
    _linear_to_srgb,
    save_working_image,
)

HighlightRecoveryMode = Literal["clip", "unclip", "blend", "reconstruct"]

MAX_RAW_DECODE_BYTES = 256 * 1024 * 1024
HIGHLIGHT_SHOULDER_THRESHOLD = 0.80


def _import_rawpy() -> Any | None:
    try:
        return importlib.import_module("rawpy")
    except Exception:
        return None


def _resolve_highlight_mode(rawpy_mod: Any, mode: HighlightRecoveryMode) -> Any:
    hm = getattr(rawpy_mod, "HighlightMode", None)
    if mode == "clip":
        return getattr(hm, "Clip", 0) if hm is not None else 0
    if mode == "unclip":
        return getattr(hm, "Ignore", 1) if hm is not None else 1
    if mode == "blend":
        return getattr(hm, "Blend", 2) if hm is not None else 2
    # Default: "reconstruct" -> LibRaw HighlightMode.ReconstructDefault (5)
    return getattr(hm, "ReconstructDefault", 5) if hm is not None else 5


def soft_highlight_rolloff(
    linear_rgb: NDArray[np.float32],
    threshold: float = HIGHLIGHT_SHOULDER_THRESHOLD,
) -> NDArray[np.float32]:
    """Apply a C1-continuous shoulder roll-off above `threshold` to prevent hard highlight clipping."""
    clamped = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    t = float(np.clip(threshold, 0.5, 0.98))
    headroom = 1.0 - t
    excess = np.maximum(clamped - t, 0.0)
    shoulder = t + headroom * (excess / (excess + headroom))
    return np.where(clamped > t, shoulder, clamped).astype(np.float32)


def linear_prophoto_to_working_srgb(
    lin_prophoto: NDArray[np.float32],
    *,
    shoulder_threshold: float = HIGHLIGHT_SHOULDER_THRESHOLD,
    camera_profile: CameraColorProfile | None = None,
    sensor_dcp: SensorDcpEntry | None = None,
    wb_tungsten_weight: float = 0.0,
    reconstruct_highlights: bool = True,
) -> WorkingImage:
    """Convert linear ProPhoto RGB float data to display-referred sRGB WorkingImage."""
    work_lin = (
        reconstruct_clipped_highlights_linear(
            lin_prophoto,
            luminance_weights=(0.28804, 0.71188, 0.00008),
        )
        if reconstruct_highlights
        else np.maximum(np.asarray(lin_prophoto, dtype=np.float32), 0.0)
    )
    if camera_profile is not None:
        # Single-pass filmic shoulder inside `apply_camera_color_profile_linear` avoids double-compressing
        # recovered +2 EV highlight contrast while preserving hue & neutral gray invariance.
        linear_srgb = np.tensordot(work_lin, _PROPHOTO_TO_SRGB_MAT.T, axes=1)
        linear_srgb = apply_camera_color_profile_linear(
            linear_srgb,
            camera_profile,
            sensor_dcp=sensor_dcp,
            wb_tungsten_weight=wb_tungsten_weight,
        )
    else:
        rolled = soft_highlight_rolloff(work_lin, threshold=shoulder_threshold)
        linear_srgb = np.tensordot(rolled, _PROPHOTO_TO_SRGB_MAT.T, axes=1)
        linear_srgb = np.clip(linear_srgb, 0.0, 1.0).astype(np.float32)
    srgb = np.clip(_linear_to_srgb(linear_srgb), 0.0, 1.0).astype(np.float32)
    return WorkingImage(np.ascontiguousarray(srgb))


class RawpyAdapter:
    """Zero-config in-process 16-bit linear RAW decoder using LibRaw via rawpy."""

    def is_available(self) -> bool:
        return _import_rawpy() is not None

    async def doctor(self) -> dict[str, Any]:
        rawpy_mod = _import_rawpy()
        if rawpy_mod is None:
            return {
                "tool": "rawpy",
                "available": False,
                "version": None,
                "libraw_version": None,
                "highlight_reconstruction": True,
                "error": "rawpy package is not installed",
            }
        version = getattr(rawpy_mod, "__version__", "unknown")
        libraw_raw = getattr(rawpy_mod, "libraw_version", None)
        libraw_str = (
            ".".join(str(part) for part in libraw_raw)
            if isinstance(libraw_raw, (tuple, list))
            else (str(libraw_raw) if libraw_raw is not None else None)
        )
        return {
            "tool": "rawpy",
            "available": True,
            "version": str(version),
            "libraw_version": libraw_str,
            "highlight_reconstruction": True,
            "camera_profiles": list_camera_color_profiles(),
            "dcp_sensor_count": len(SENSOR_DCP_CATALOG),
            "error": None,
        }

    def decode_to_working_srgb(
        self,
        raw_path: Path,
        *,
        highlight_mode: HighlightRecoveryMode = "reconstruct",
        use_camera_wb: bool = True,
        half_size: bool = False,
        camera_profile: CameraProfileMode = "auto",
    ) -> WorkingImage:
        """Decode a camera RAW file into a 16-bit-derived float32 sRGB WorkingImage."""
        rawpy_mod = _import_rawpy()
        if rawpy_mod is None:
            raise AdapterExecutionError("rawpy is not available for built-in RAW decoding.")

        if not raw_path.is_file():
            raise FileNotFoundError(f"RAW file does not exist: {raw_path}")
        file_size = raw_path.stat().st_size
        if file_size > MAX_RAW_DECODE_BYTES:
            raise ValueError(
                f"RAW file {raw_path.name} ({file_size:,} bytes) exceeds safe decode limit ({MAX_RAW_DECODE_BYTES:,} bytes)."
            )

        color_space = getattr(getattr(rawpy_mod, "ColorSpace", None), "ProPhoto", 4)
        hl_mode = _resolve_highlight_mode(rawpy_mod, highlight_mode)

        wb_tungsten_w = 0.0
        try:
            # Always pass a Python binary file handle so non-ASCII Windows paths work safely.
            with raw_path.open("rb") as fh, rawpy_mod.imread(fh) as raw:
                cam_wb = getattr(raw, "camera_whitebalance", None)
                if cam_wb is not None and len(cam_wb) >= 3 and float(cam_wb[0]) > 1e-3 and float(cam_wb[2]) > 1e-3:
                    # Low R/B multiplier ratio (< 1.15) indicates warm tungsten/indoor illuminant (StdA ~2856K);
                    # high R/B ratio (> 1.85) indicates daylight/shade (D65 ~6500K).
                    rb_ratio = float(cam_wb[0]) / float(cam_wb[2])
                    wb_tungsten_w = float(np.clip((1.75 - rb_ratio) / 0.65, 0.0, 1.0))
                post = raw.postprocess(
                    use_camera_wb=use_camera_wb,
                    use_auto_wb=not use_camera_wb,
                    output_bps=16,
                    no_auto_bright=True,
                    gamma=(1, 1),
                    output_color=color_space,
                    highlight_mode=hl_mode,
                    half_size=half_size,
                )
        except Exception as exc:
            raise AdapterExecutionError(f"rawpy failed to decode RAW file {raw_path.name}: {exc}") from exc

        arr = np.asarray(post)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise AdapterExecutionError(f"rawpy returned unexpected image shape {arr.shape} for {raw_path.name}")
        arr = arr[:, :, :3]
        if arr.dtype == np.uint16:
            lin_prophoto = arr.astype(np.float32) / 65535.0
        elif arr.dtype == np.uint8:
            lin_prophoto = arr.astype(np.float32) / 255.0
        else:
            lin_prophoto = arr.astype(np.float32)

        active_profile: CameraColorProfile | None = None
        matched_dcp: SensorDcpEntry | None = None
        if camera_profile != "linear_neutral":
            exif_make: str | None = None
            exif_model: str | None = None
            try:
                exif = extract_photo_exif_summary(raw_path)
                exif_make = exif.camera_make
                exif_model = exif.camera_model
            except Exception:
                pass
            active_profile = resolve_camera_color_profile(
                camera_profile,
                make=exif_make,
                model=exif_model,
                raw_path=raw_path,
            )
            if camera_profile in ("auto", "dcp_body", "camera_portrait"):
                matched_dcp = match_sensor_dcp_entry(make=exif_make, model=exif_model)

        return linear_prophoto_to_working_srgb(
            lin_prophoto,
            camera_profile=active_profile,
            sensor_dcp=matched_dcp,
            wb_tungsten_weight=wb_tungsten_w,
            reconstruct_highlights=(highlight_mode != "clip"),
        )

    async def develop_to_tiff(
        self,
        raw_path: Path,
        output_tiff_path: Path,
        *,
        highlight_mode: HighlightRecoveryMode = "reconstruct",
        use_camera_wb: bool = True,
        camera_profile: CameraProfileMode = "auto",
    ) -> Path:
        """Decode a RAW file to a 16-bit sRGB deflate TIFF outside the RAW source folder."""
        raw_resolved = raw_path.resolve(strict=False)
        out_resolved = output_tiff_path.resolve(strict=False)
        if out_resolved == raw_resolved or out_resolved.parent == raw_resolved.parent:
            raise ValueError(
                "Refusing to write rawpy intermediate TIFF into the RAW source directory."
            )

        def _write_sync() -> Path:
            working = self.decode_to_working_srgb(
                raw_path,
                highlight_mode=highlight_mode,
                use_camera_wb=use_camera_wb,
                half_size=False,
                camera_profile=camera_profile,
            )
            output_tiff_path.parent.mkdir(parents=True, exist_ok=True)
            staged = output_tiff_path.parent / f".{output_tiff_path.stem}.{uuid.uuid4().hex}.tmp.tif"
            try:
                save_working_image(
                    working,
                    staged,
                    export_format="tiff",
                    bit_depth=16,
                    compression="deflate",
                    export_color_space="srgb",
                )
                staged.replace(output_tiff_path)
            finally:
                staged.unlink(missing_ok=True)
            return output_tiff_path

        return await asyncio.to_thread(_write_sync)
