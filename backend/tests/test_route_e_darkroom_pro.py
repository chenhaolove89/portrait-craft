"""Route E tests: 256-bin RGB/skin histogram, EXIF extraction, auto lens calibration & semantic mask pack."""

from __future__ import annotations

from base64 import b64decode
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import ExifTags, Image

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.api.app import create_app
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.exif_meta import (
    PhotoExifSummary,
    compute_rgb_histogram_256,
    extract_photo_exif_summary,
)
from portrait_craft.core.models import PreviewFaceRegion
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.lens_profiles import resolve_auto_lens_profile
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


class _NoFaces(FaceAnalyzer):
    name = "route-e-no-faces"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        return []


def _light_provider() -> LocalComputeProvider:
    return LocalComputeProvider(face_analyzer=_NoFaces(), body_analyzer=StaticBodyAnalyzer())


def _write_jpeg_with_exif(
    path: Path,
    *,
    size: tuple[int, int] = (160, 120),
    make: str = "Sony",
    model: str = "ILCE-7M4",
    lens_model: str = "FE 85mm F1.4 GM",
    focal_mm: float = 85.0,
    aperture: float = 1.4,
    exposure_s: float = 0.002,
    iso: int = 100,
) -> Path:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = (160, 130, 115)
    # Warm skin-colored center box for face sampling
    arr[30:90, 50:110] = (218, 174, 148)
    img = Image.fromarray(arr, mode="RGB")

    exif = Image.Exif()
    exif[271] = make
    exif[272] = model
    exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    exif_ifd[42036] = lens_model
    exif_ifd[37386] = focal_mm
    exif_ifd[33437] = aperture
    exif_ifd[33434] = exposure_s
    exif_ifd[34855] = iso

    img.save(path, format="JPEG", quality=92, exif=exif.tobytes())
    return path


def test_extract_photo_exif_summary_reads_camera_lens_and_exposure(tmp_path: Path) -> None:
    photo = _write_jpeg_with_exif(tmp_path / "sony_85gm.jpg")
    summary = extract_photo_exif_summary(photo)

    assert summary.camera_make == "Sony"
    assert summary.camera_model == "ILCE-7M4"
    assert summary.lens_model == "FE 85mm F1.4 GM"
    assert summary.focal_length_mm == 85.0
    assert summary.aperture_f == 1.4
    assert summary.shutter_display == "1/500s"
    assert summary.iso == 100
    assert summary.display_line == "Sony ILCE-7M4 · FE 85mm F1.4 GM · 85mm · f/1.4 · 1/500s · ISO 100"

    plain = tmp_path / "plain.png"
    Image.new("RGB", (64, 64), (100, 110, 120)).save(plain, format="PNG")
    empty = extract_photo_exif_summary(plain)
    assert empty.display_line == ""
    assert empty.lens_model is None


def test_resolve_auto_lens_profile_exact_aperture_scaling_and_focal_fallback() -> None:
    sony_85_wide = resolve_auto_lens_profile(
        PhotoExifSummary(lens_model="FE 85mm F1.4 GM", focal_length_mm=85.0, aperture_f=1.4)
    )
    sony_85_stopped = resolve_auto_lens_profile(
        PhotoExifSummary(lens_model="FE 85mm F1.4 GM", focal_length_mm=85.0, aperture_f=8.0)
    )
    sony_24_wide = resolve_auto_lens_profile(
        PhotoExifSummary(lens_model="FE 24mm F1.4 GM", focal_length_mm=24.0, aperture_f=1.4)
    )

    assert sony_85_wide.matched is True
    assert sony_85_wide.match_kind == "exact"
    assert sony_85_wide.profile_name == "Sony FE 85mm F1.4 GM"
    # Telephoto pincushion (< 0) vs wide-angle barrel (> 0)
    assert sony_85_wide.lens_distortion < 0
    assert sony_24_wide.lens_distortion > 0
    # Wide-open f/1.4 needs stronger vignette & purple CA correction than stopped-down f/8
    assert sony_85_wide.vignette_amount > sony_85_stopped.vignette_amount
    assert sony_85_wide.purple_defringe > sony_85_stopped.purple_defringe

    # Focal-length heuristic fallback when lens model is unknown
    heuristic = resolve_auto_lens_profile(
        PhotoExifSummary(lens_model="Vintage Manual 35mm", focal_length_mm=35.0, aperture_f=2.0)
    )
    assert heuristic.matched is True
    assert heuristic.match_kind == "focal_heuristic"
    assert heuristic.lens_distortion > 0

    # Empty EXIF yields no match
    none_match = resolve_auto_lens_profile(PhotoExifSummary())
    assert none_match.matched is False
    assert none_match.match_kind == "none"


def test_compute_rgb_histogram_256_bins_clipping_and_skin_anchor() -> None:
    arr = np.full((100, 100, 3), (218, 174, 146), dtype=np.uint8)
    # 10% pure white blown highlight strip + 10% crushed black shadow strip
    arr[0:10, :] = (255, 255, 255)
    arr[90:100, :] = (0, 0, 0)
    img = Image.fromarray(arr, mode="RGB")

    face = PreviewFaceRegion(face_index=0, x=0.25, y=0.25, width=0.5, height=0.5)
    hist = compute_rgb_histogram_256(img, [face])

    assert len(hist["r"]) == 256
    assert len(hist["g"]) == 256
    assert len(hist["b"]) == 256
    assert len(hist["l"]) == 256
    assert sum(hist["r"]) == 10_000
    assert sum(hist["g"]) == 10_000
    assert sum(hist["b"]) == 10_000
    assert sum(hist["l"]) == 10_000
    assert abs(hist["highlight_clip_pct"] - 10.0) < 0.5
    assert abs(hist["shadow_clip_pct"] - 10.0) < 0.5
    assert hist["skin_luma_pct"] is not None
    assert 60.0 <= hist["skin_luma_pct"] <= 80.0
    assert hist["skin_hue_deg"] is not None
    assert 12.0 <= hist["skin_hue_deg"] <= 34.0


def test_edit_preview_and_lens_profile_endpoints_return_route_e_fields(tmp_path: Path) -> None:
    photo = _write_jpeg_with_exif(
        tmp_path / "portrait_exif.jpg",
        size=(240, 180),
        lens_model="RF50mm F1.2 L USM",
        focal_mm=50.0,
        aperture=1.2,
    )
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path / "out"],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing.exe"),
        local_compute=_light_provider(),
    )
    app = create_app(container)

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        # 1) Standalone lens profile API
        lens_res = client.post("/api/edit/lens-profile", json={"input_path": str(photo)})
        assert lens_res.status_code == 200
        lens_data = lens_res.json()
        assert lens_data["exif"]["focal_length_mm"] == 50.0
        assert lens_data["profile"]["matched"] is True
        assert lens_data["profile"]["match_kind"] == "exact"
        assert "50mm" in lens_data["profile"]["profile_name"]

        # 2) Edit preview payload includes 256-bin histogram_rgb, exif, auto_lens_profile & packed semantic_mask
        request = {
            "input_path": str(photo),
            "preset": "natural_portrait",
            "adjustments": {"framing": {"aspect_ratio": "1:1"}},
        }
        deferred = client.post("/edit/preview?include_semantic_mask=false", json=request)
        assert deferred.status_code == 200
        deferred_payload = deferred.json()
        assert deferred_payload["semantic_mask"] is None
        mask_key = deferred_payload["semantic_mask_key"]
        assert isinstance(mask_key, str) and len(mask_key) == 64
        mask_request = {**request, "semantic_mask_key": mask_key}
        mask_result = client.post("/edit/semantic-mask", json=mask_request)
        assert mask_result.status_code == 200
        stale = client.post("/edit/semantic-mask", json={**mask_request, "adjustments": {}})
        assert stale.status_code == 200 and stale.json()["semantic_mask"] is None

        prev_res = client.post("/edit/preview", json=request)
        assert prev_res.status_code == 200
        payload = prev_res.json()
        assert len(payload["histogram"]) == 64
        assert len(payload["histogram_rgb"]["r"]) == 256
        assert payload["exif"]["aperture_f"] == 1.2
        assert payload["auto_lens_profile"]["matched"] is True

        sem_mask_uri = payload["semantic_mask"]
        assert isinstance(sem_mask_uri, str) and sem_mask_uri.startswith("data:image/png;base64,")
        assert mask_result.json()["semantic_mask"] == sem_mask_uri
        assert payload["before"] == deferred_payload["before"]
        assert payload["after"] == deferred_payload["after"]
        mask_bytes = b64decode(sem_mask_uri.split(",", 1)[1])
        with Image.open(BytesIO(mask_bytes)) as mask_im:
            # 1:1 crop must be applied identically to semantic mask
            assert abs(mask_im.width - mask_im.height) <= 2
