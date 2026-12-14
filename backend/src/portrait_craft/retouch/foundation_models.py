"""Dynamic resolution and SHA-256 verified installer for Apache-2.0 MediaPipe foundation models."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict

from portrait_craft.ai_runtime.manager import default_models_root

ALLOWED_FOUNDATION_HOSTS: frozenset[str] = frozenset({"storage.googleapis.com"})


class FoundationModelSpec(BaseModel):
    """Metadata for an official upstream Apache-2.0 MediaPipe foundation asset."""

    model_config = ConfigDict(extra="forbid")

    id: str
    filename: str
    name: str
    url: str
    sha256: str
    size_bytes: int
    license: str = "Apache-2.0"
    enables: str


FOUNDATION_MODELS: tuple[FoundationModelSpec, ...] = (
    FoundationModelSpec(
        id="mediapipe-pose-full",
        filename="pose_landmarker_full.task",
        name="MediaPipe Pose Landmarker (全身 33 点姿态)",
        url="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
        sha256="4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad",
        size_bytes=9_398_198,
        license="Apache-2.0",
        enables="全身美体、天鹅颈、斜方肌、副乳消除、高低肩平衡与全身增高",
    ),
    FoundationModelSpec(
        id="mediapipe-selfie-multiclass",
        filename="selfie_multiclass_256x256.tflite",
        name="MediaPipe Selfie Multiclass (衣物与全身皮肤分割)",
        url="https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
        sha256="c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0",
        size_bytes=16_371_837,
        license="Apache-2.0",
        enables="衣物高频去褶、衣物分区 HSL 调色与全身暴露肤色统一",
    ),
    FoundationModelSpec(
        id="mediapipe-face-landmarker",
        filename="face_landmarker.task",
        name="MediaPipe Face Landmarker v2 (478 点 + 52 维神经表情 + 3D 头姿矩阵)",
        url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        sha256="64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        size_bytes=3_758_596,
        license="Apache-2.0",
        enables="52 维神经网络闭眼/微笑/抓拍表情选片、3D 姿态感知瘦脸与商用五官精密拓扑",
    ),
    FoundationModelSpec(
        id="mediapipe-hand-landmarker",
        filename="hand_landmarker.task",
        name="MediaPipe Hand Landmarker (双手 21×2 精细 3D 关节骨骼)",
        url="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
        sha256="fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        size_bytes=7_819_105,
        license="Apache-2.0",
        enables="双手 21 点精细手指美肤、关节纹理保留与婚戒/美甲精准保护",
    ),
    FoundationModelSpec(
        id="mediapipe-hair-segmenter",
        filename="hair_segmenter.tflite",
        name="MediaPipe Hair Segmenter (专用神经发丝分割)",
        url="https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/latest/hair_segmenter.tflite",
        sha256="2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84",
        size_bytes=781_618,
        license="Apache-2.0",
        enables="商用模式下高精发际线、发缝、白发与外轮廓碎发神经语义分割",
    ),
)

_SPEC_BY_FILENAME: dict[str, FoundationModelSpec] = {
    spec.filename: spec for spec in FOUNDATION_MODELS
}


def _repo_models_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "models"


def _candidate_search_dirs(models_dir: Path | None = None) -> list[Path]:
    dirs: list[Path] = []
    if models_dir is not None:
        dirs.append(Path(models_dir).expanduser().resolve(strict=False))
    env_dir = (os.environ.get("PORTRAIT_CRAFT_MODELS_DIR") or "").strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser().resolve(strict=False))
    dirs.append(default_models_root())
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        dirs.append(Path(meipass) / "portrait_craft" / "models")
    dirs.append(_repo_models_dir())

    seen: set[Path] = set()
    unique: list[Path] = []
    for item in dirs:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def resolve_foundation_model_path(
    filename: str,
    explicit_path: Path | None = None,
    *,
    models_dir: Path | None = None,
) -> Path:
    """Resolve a foundation model across explicit override, user data dir, frozen bundle, and repo.

    When `explicit_path` is provided by caller/tests, honor it strictly without silent fallback.
    """
    if explicit_path is not None:
        return Path(explicit_path)

    for directory in _candidate_search_dirs(models_dir=models_dir):
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return default_models_root() / filename


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def get_foundation_models_status(
    *,
    models_dir: Path | None = None,
    specs: tuple[FoundationModelSpec, ...] = FOUNDATION_MODELS,
) -> dict[str, Any]:
    """Return installation status for all Apache-2.0 foundation portrait models."""
    items: list[dict[str, Any]] = []
    all_installed = True
    for spec in specs:
        resolved = resolve_foundation_model_path(spec.filename, models_dir=models_dir)
        installed = resolved.is_file()
        if not installed:
            all_installed = False
        items.append(
            {
                **spec.model_dump(mode="json"),
                "installed": installed,
                "local_path": str(resolved) if installed else None,
            }
        )
    target_dir = Path(models_dir).expanduser().resolve(strict=False) if models_dir else default_models_root()
    return {
        "all_installed": all_installed,
        "target_dir": str(target_dir),
        "total_size_bytes": sum(spec.size_bytes for spec in specs),
        "models": items,
    }


async def install_foundation_models(
    *,
    target_dir: Path | None = None,
    force: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    specs: tuple[FoundationModelSpec, ...] = FOUNDATION_MODELS,
) -> dict[str, Any]:
    """Download and SHA-256 verify Apache-2.0 foundation models into a writable models directory."""
    dest_dir = (
        Path(target_dir).expanduser().resolve(strict=False)
        if target_dir is not None
        else default_models_root()
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    installed_results: list[dict[str, Any]] = []

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0),
        follow_redirects=True,
        transport=transport,
    ) as client:
        for spec in specs:
            parsed = urlparse(spec.url)
            host = (parsed.hostname or "").lower()
            if parsed.scheme != "https" or host not in ALLOWED_FOUNDATION_HOSTS:
                raise ValueError(f"Blocked unapproved foundation model host: {host!r}")

            existing = resolve_foundation_model_path(spec.filename, models_dir=dest_dir)
            if not force and existing.is_file() and _sha256_file(existing) == spec.sha256:
                installed_results.append(
                    {
                        "id": spec.id,
                        "filename": spec.filename,
                        "status": "already_installed",
                        "local_path": str(existing),
                        "sha256": spec.sha256,
                    }
                )
                continue

            final_path = dest_dir / spec.filename
            part_path = dest_dir / f".{spec.filename}.part"
            hasher = hashlib.sha256()
            try:
                async with client.stream("GET", spec.url) as response:
                    response.raise_for_status()
                    with part_path.open("wb") as handle:
                        async for chunk in response.aiter_bytes(chunk_size=262_144):
                            if not chunk:
                                continue
                            handle.write(chunk)
                            hasher.update(chunk)
                digest = hasher.hexdigest()
                if digest != spec.sha256:
                    part_path.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch for {spec.filename}: expected {spec.sha256}, got {digest}"
                    )
                part_path.replace(final_path)
            except Exception:
                part_path.unlink(missing_ok=True)
                raise

            installed_results.append(
                {
                    "id": spec.id,
                    "filename": spec.filename,
                    "status": "downloaded",
                    "local_path": str(final_path),
                    "sha256": digest,
                }
            )

    status = get_foundation_models_status(models_dir=dest_dir, specs=specs)
    status["results"] = installed_results
    return status
