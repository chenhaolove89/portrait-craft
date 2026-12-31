"""End-to-end tests for Opt-in Telemetry + Oracle Receiver, Dual-Illuminant DCP + 2EV Highlight Recovery,
Ephemeral Loopback Session Token Handshake, and Group-Photo Open-Eye Best-Face Swap."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.adapters.camera_profiles import (
    SENSOR_DCP_CATALOG,
    apply_camera_color_profile_linear,
    interpolate_dual_illuminant_matrix,
    match_sensor_dcp_entry,
    reconstruct_clipped_highlights_linear,
    resolve_camera_color_profile,
)
from portrait_craft.api.app import create_app
from portrait_craft.core.edit_settings import EditSettings, RepairStroke
from portrait_craft.core.exif_meta import PhotoExifSummary
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.telemetry import (
    TelemetryConfigUpdate,
    TelemetryService,
    validate_telemetry_endpoint_url,
)
from portrait_craft.retouch.face import FACE_OVAL, AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.face_swap import (
    select_best_donor_labels_streaming,
    swap_open_eyes_from_donors,
)
from portrait_craft.retouch.lens_profiles import resolve_auto_lens_profile
from portrait_craft.runtime import create_container


def _load_oracle_receiver_module() -> Any:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "oracle_telemetry_receiver.py"
    spec = importlib.util.spec_from_file_location("oracle_telemetry_receiver", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dual_illuminant_dcp_matrices_2ev_highlight_recovery_and_expanded_lenses() -> None:
    assert len(SENSOR_DCP_CATALOG) >= 16
    ramp = np.linspace(0.0, 1.2, 48, dtype=np.float32)
    gray = np.stack([ramp, ramp, ramp], axis=-1)[None, :, :]

    for entry in SENSOR_DCP_CATALOG:
        for w_tung in (0.0, 0.5, 1.0):
            mat = interpolate_dual_illuminant_matrix(entry, w_tung)
            np.testing.assert_allclose(mat.sum(axis=1), np.ones(3), atol=1e-5)
            prof = resolve_camera_color_profile("auto", make=entry.brand, model=entry.tokens[0])
            out = apply_camera_color_profile_linear(gray, prof, sensor_dcp=entry, wb_tungsten_weight=w_tung)
            np.testing.assert_allclose(out[..., 0], out[..., 1], atol=1e-5)
            np.testing.assert_allclose(out[..., 1], out[..., 2], atol=1e-5)

    assert match_sensor_dcp_entry("SONY", "ILCE-7RM5") is not None
    assert match_sensor_dcp_entry("FUJIFILM", "GFX100 II") is not None
    assert match_sensor_dcp_entry("FUJIFILM", "GFX100S") is not None
    assert match_sensor_dcp_entry("NIKON", "NIKON Z 6III") is not None
    assert match_sensor_dcp_entry("Hasselblad", "X2D 100C") is not None
    # Alphanumeric word-boundary guard: travel zooms & hypothetical suffixes must NOT false-match!
    assert match_sensor_dcp_entry("Panasonic", "DMC-TZ80") is None
    assert match_sensor_dcp_entry("Panasonic", "DC-TZ90") is None
    assert match_sensor_dcp_entry("SONY", "ILCE-10") is None

    # +2 EV partially-clipped warm wedding dress / skin highlight recovery
    overexp = np.full((48, 48, 3), [0.72, 0.56, 0.44], dtype=np.float32)
    # Center hotspot clipped in R channel at 1.0 while G & B still retain gradient structure
    yy, xx = np.mgrid[0:48, 0:48].astype(np.float32)
    bump = np.exp(-((xx - 24.0) ** 2 + (yy - 24.0) ** 2) / (2.0 * 6.0**2))
    overexp[..., 0] = np.minimum(1.0, 0.72 + bump * 0.85)
    overexp[..., 1] = np.minimum(1.0, 0.56 + bump * 0.34)
    overexp[..., 2] = np.minimum(1.0, 0.44 + bump * 0.25)

    recovered = reconstruct_clipped_highlights_linear(overexp)
    assert recovered.shape == overexp.shape
    # Center peak R energy reconstructed above flat 1.0 plateau before filmic shoulder compression
    assert float(recovered[24, 24, 0]) > 1.02
    # Pure neutral gray frame remains bit-exact
    neutral_hi = np.full((16, 16, 3), 0.96, dtype=np.float32)
    np.testing.assert_allclose(reconstruct_clipped_highlights_linear(neutral_hi), neutral_hi, atol=1e-6)

    # Expanded commercial portrait lens database (including non-shadowed GM II & strict f2 vs f2.8 boundary)
    plena = resolve_auto_lens_profile(PhotoExifSummary(lens_model="NIKKOR Z 135mm f/1.8 S Plena", aperture_f=1.8))
    assert plena.matched is True and "Plena" in plena.profile_name
    gf80 = resolve_auto_lens_profile(PhotoExifSummary(lens_model="GF 80mm F1.7 R WR", aperture_f=1.7))
    assert gf80.matched is True and "GF 80mm" in gf80.profile_name
    viltrox = resolve_auto_lens_profile(PhotoExifSummary(lens_model="Viltrox AF 75mm F1.2 Pro", aperture_f=1.2))
    assert viltrox.matched is True
    gm70200_ii = resolve_auto_lens_profile(
        PhotoExifSummary(lens_model="Sony FE 70-200mm F2.8 GM OSS II", aperture_f=2.8)
    )
    assert gm70200_ii.matched is True and "OSS II" in gm70200_ii.profile_name
    rf2870_f28 = resolve_auto_lens_profile(
        PhotoExifSummary(lens_model="Canon RF 28-70mm F2.8 IS STM", focal_length_mm=50.0, aperture_f=2.8)
    )
    assert "F2L" not in rf2870_f28.profile_name


async def test_opt_in_telemetry_privacy_child_breaker_and_oracle_receiver_dedup(
    tmp_path: Path, telemetry_example_dns: None,
) -> None:
    oracle_mod = _load_oracle_receiver_module()
    oracle_storage = tmp_path / "oracle_server_disk"
    secret_token = "oracle-flywheel-secret-token-32chars!!"
    oracle_app = oracle_mod.create_oracle_receiver_app(oracle_storage, expected_token=secret_token)

    transport = httpx.ASGITransport(app=oracle_app)
    tel_dir = tmp_path / "client_telemetry"
    sim_now = [0.0]

    async def _fast_sleep(seconds: float) -> None:
        sim_now[0] += seconds

    service = TelemetryService(tel_dir, transport=transport, clock=lambda: sim_now[0], sleep_fn=_fast_sleep)

    # 1. Strictly OFF by default -> zero capture
    assert service.get_status().mode == "off"
    src_photo = tmp_path / "private_client_folder" / "IMG_8899.png"
    src_photo.parent.mkdir(parents=True)
    src_arr = np.full((640, 640, 3), (188, 152, 134), dtype=np.uint8)
    after_arr = np.clip(src_arr.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    Image.fromarray(src_arr, mode="RGB").save(src_photo)

    adult_preset = resolve_preset(
        "commercial_portrait",
        adjustments=EditSettings(
            repairs=[RepairStroke(kind="heal", size=0.04, points=[(0.45, 0.48)])],
        ),
    )
    assert service.enqueue_export_sample(source_path=src_photo, output_export_path=None, preset=adult_preset) is None

    # 2. Enable training_flywheel & connect to Oracle Server
    service.update_config(
        TelemetryConfigUpdate(
            mode="training_flywheel",
            endpoint_url="https://flywheel.oracle.example.com",
            api_key=secret_token,
            auto_upload=False,
        )
    )
    conn_res = await service.test_connection()
    assert conn_res.ok is True

    # 3. Child-safe circuit breaker: strips all image pixels automatically!
    child_preset = resolve_preset("child_safe")
    child_bid = service.enqueue_export_sample(
        source_path=src_photo,
        output_export_path=None,
        preset=child_preset,
        before_rgb_u8=src_arr,
        after_rgb_u8=after_arr,
    )
    assert child_bid is not None
    child_meta = json.loads((tel_dir / "telemetry_queue" / child_bid / "meta.json").read_text(encoding="utf-8"))
    assert child_meta["source_file"] is None
    assert child_meta["roi_patches"] == []
    assert "private_client_folder" not in json.dumps(child_meta)
    assert service.get_status().skipped_child_safe_total == 1

    # 4. Adult export with manual repair stroke captures WebP source + 512x512 ROI PNG pair
    b1 = service.enqueue_export_sample(
        source_path=src_photo,
        output_export_path=None,
        preset=adult_preset,
        before_rgb_u8=src_arr,
        after_rgb_u8=after_arr,
        face_regions=[{"x": 200, "y": 180, "width": 180, "height": 220}],
    )
    # Second export of same photo with different recipe tests SHA-256 source deduplication on Oracle disk
    b2 = service.enqueue_export_sample(
        source_path=src_photo,
        output_export_path=None,
        preset=adult_preset,
        before_rgb_u8=src_arr,
        after_rgb_u8=after_arr,
    )
    assert b1 is not None and b2 is not None
    assert service.get_status().queued_bundles == 3

    # Test 16-bit Display P3 TIFF export + cropped framing + export_max_edge alignment & concurrent flush_queue!
    import asyncio as _asyncio

    from portrait_craft.core.edit_settings import Framing
    from portrait_craft.core.precision import WorkingImage, save_working_image

    cropped_preset = resolve_preset(
        "commercial_portrait",
        adjustments=EditSettings(
            framing=Framing(crop_box=(0.1, 0.1, 0.9, 0.9)),
            repairs=[RepairStroke(kind="heal", size=0.04, points=[(0.50, 0.50)])],
        ),
        export_format="tiff",
        export_bit_depth=16,
        export_color_space="display_p3",
        export_max_edge=400,
    )
    from portrait_craft.core.framing import Frame

    fr = Frame.create((640, 640), cropped_preset.adjustments.framing)
    tiff_work = WorkingImage(after_arr.astype(np.float32) / 255.0).framed(fr).resized(400)
    out_tiff_16 = tmp_path / "exported_16bit_p3.tif"
    save_working_image(
        tiff_work,
        out_tiff_16,
        export_format="tiff",
        bit_depth=16,
        export_color_space="display_p3",
    )
    b_tiff = service.enqueue_export_sample(
        source_path=src_photo,
        output_export_path=out_tiff_16,
        preset=cropped_preset,
        face_regions=[{"x": 240, "y": 220, "width": 160, "height": 180}],
    )
    assert b_tiff is not None
    tiff_meta = json.loads((tel_dir / "telemetry_queue" / b_tiff / "meta.json").read_text(encoding="utf-8"))
    assert len(tiff_meta["roi_patches"]) >= 1

    # Concurrent flush_queue calls MUST serialize claims so total uploaded across all workers == 4 (zero duplicates!)
    concurrent_results = await _asyncio.gather(
        service.flush_queue(max_bundles=10),
        service.flush_queue(max_bundles=10),
        service.flush_queue(max_bundles=10),
    )
    assert sum(int(r["uploaded"]) for r in concurrent_results) == 4
    assert all(int(r["failed"]) == 0 for r in concurrent_results)
    assert service.get_status().queued_bundles == 0

    # Verify Oracle Server deduplicated the three identical source photos into ONE .webp file!
    saved_sources = list((oracle_storage / "sources").glob("*.webp"))
    assert len(saved_sources) == 1
    manifest_lines = (oracle_storage / "dataset_manifest.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(manifest_lines) == 4

    # 5. Verify closed-loop fine-tuning loader reads Oracle Flywheel pairs into ready-to-train tensors!
    ft_path = Path(__file__).resolve().parents[2] / "scripts" / "finetune_from_oracle_flywheel.py"
    ft_spec = importlib.util.spec_from_file_location("finetune_from_oracle_flywheel", ft_path)
    assert ft_spec is not None and ft_spec.loader is not None
    ft_mod = importlib.util.module_from_spec(ft_spec)
    import sys as _sys

    _sys.modules["finetune_from_oracle_flywheel"] = ft_mod
    ft_spec.loader.exec_module(ft_mod)
    pairs = ft_mod.discover_flywheel_patch_pairs(oracle_storage)
    assert len(pairs) >= 2
    in_4ch, tgt_prob, tgt_res = ft_mod._load_pair_tensors(pairs[0], 256)
    assert in_4ch.shape == (4, 256, 256)
    assert tgt_prob.shape == (1, 256, 256)
    assert tgt_res.shape == (3, 256, 256)
    # Pure global +12/255 exposure offset in `after_arr` must be neutralized to near-zero local residual!
    assert float(np.abs(tgt_res).mean()) < 0.008

    # Verify localized blemish removal IS preserved after low-frequency global grade neutralization
    b_spot = np.full((256, 256, 3), 0.45, dtype=np.float32)
    a_spot = np.full((256, 256, 3), 0.62, dtype=np.float32)  # +0.17 global exposure lift
    b_spot[124:132, 124:132, 0] = 0.68  # red pimple on before
    b_graded = ft_mod._neutralize_global_grade_lowfreq(b_spot, a_spot)
    local_diff = np.abs(a_spot - b_graded)
    assert float(local_diff[30, 30].mean()) < 0.01
    assert float(local_diff[128, 128, 0]) > 0.14

    # Verify URL validator allows public HTTPS while blocking HTTP, loopback, LAN, CGNAT, and cloud IMDS
    assert validate_telemetry_endpoint_url("https://flywheel.oracle.example.com/") == "https://flywheel.oracle.example.com"
    import pytest

    for blocked_url in (
        "http://8.8.8.8:8900",
        "http://127.0.0.1:8900",
        "http://100.88.12.34:8900",
        "http://oracle-node.tail123.ts.net:8900",
        "http://192.168.1.66:8900",
        "https://127.0.0.1:8900",
        "https://192.168.1.66:8900",
        "https://100.88.12.34:8900",
        "http://169.254.169.254/latest/meta-data",
        "https://169.254.169.254/latest/meta-data",
        "https://[fd00:ec2::254]/latest/meta-data",
        "https://[fe80::1]/",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://metadata.goog/computeMetadata/v1/",
    ):
        with pytest.raises(ValueError):
            validate_telemetry_endpoint_url(blocked_url)


def test_ephemeral_loopback_session_token_protects_api_and_permits_img_media(tmp_path: Path) -> None:
    photo = tmp_path / "thumb.jpg"
    Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8)).save(photo)
    token = "ephemeral_desktop_256bit_session_token_0123456789abcdef"
    mobile_pairing_tok = "persisted_mobile_tsnet_pairing_token_48chars_012345"

    data_dir = tmp_path / "pc_data"
    data_dir.mkdir(parents=True)
    (data_dir / "mobile-p2p-host.json").write_text(
        json.dumps({"secretKeyHex": "0" * 64, "accessToken": mobile_pairing_tok, "autoStart": False}),
        encoding="utf-8",
    )

    container = create_container(data_dir=data_dir, read_roots=[tmp_path], write_roots=[tmp_path])
    app = create_app(container, review_admin_token=token, require_admin_token=True)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        # Readiness /health works on loopback for Rust process probe
        assert client.get("/health").status_code == 200
        # Private JSON endpoints reject missing token and query-param token, accept header token
        assert client.get("/presets").status_code == 403
        assert client.get(f"/presets?admin_token={token}").status_code == 403
        assert client.get("/presets", headers={"X-Review-Admin-Token": token}).status_code == 200
        # Read-only <img src> preview & project cover endpoints accept loopback query token
        assert client.get(f"/files/preview?path={photo}").status_code == 403
        assert client.get(f"/files/preview?path={photo}&admin_token={token}").status_code == 200
        assert client.get("/projects/proj_demo_1/cover").status_code == 403
        # Authenticated with query token -> reaches project cover handler (404 for nonexistent project, not 403!)
        assert client.get(f"/projects/proj_demo_1/cover?admin_token={token}").status_code == 404

        # Embedded Tailscale (`portrait-craft-tsnet`) mobile gateway compatibility:
        # Allowed on mobile-scoped routes ONLY when stamped `X-Portrait-Craft-Client: mobile-p2p`
        assert (
            client.get(
                "/api/remote/node-info",
                headers={
                    "X-Review-Admin-Token": mobile_pairing_tok,
                    "X-Portrait-Craft-Client": "mobile-p2p",
                },
            ).status_code
            == 200
        )
        # Missing mobile-p2p scope header -> denied
        assert client.get("/api/remote/node-info", headers={"X-Review-Admin-Token": mobile_pairing_tok}).status_code == 403
        # Desktop admin routes (/projects, /api/settings/telemetry) -> strictly denied even with mobile token!
        assert (
            client.get(
                "/projects",
                headers={
                    "X-Review-Admin-Token": mobile_pairing_tok,
                    "X-Portrait-Craft-Client": "mobile-p2p",
                },
            ).status_code
            == 403
        )
        assert (
            client.get(
                "/api/settings/telemetry",
                headers={
                    "X-Review-Admin-Token": mobile_pairing_tok,
                    "X-Portrait-Craft-Client": "mobile-p2p",
                },
            ).status_code
            == 403
        )


def _build_two_person_group_frame(
    left_open: bool,
    right_open: bool,
    *,
    brightness_offset: int = 0,
) -> tuple[np.ndarray, list[AnalyzedFace]]:
    h, w = 260, 440
    bg = np.clip(210 + brightness_offset, 0, 255)
    canvas = np.full((h, w, 3), (bg, bg - 4, bg - 8), dtype=np.uint8)
    faces: list[AnalyzedFace] = []

    for idx, (cx, skin_rgb, is_open) in enumerate(
        (
            (130.0, (218, 178, 154), left_open),
            (310.0, (196, 154, 128), right_open),
        )
    ):
        cy, rx, ry = 132.0, 52.0, 66.0
        lm = np.tile(np.array([[cx, cy]], dtype=np.float32), (478, 1))
        for k, oid in enumerate(FACE_OVAL):
            ang = -math.pi * 0.5 + 2.0 * math.pi * k / len(FACE_OVAL)
            lm[oid] = [cx + math.cos(ang) * rx, cy + math.sin(ang) * ry]

        eye_half_h = 6.5 if is_open else 0.8
        # Right & left eye rings matching _RIGHT_EYE_6 = (33,133,160,144,158,153) & _LEFT_EYE_6 = (362,263,385,380,387,373)
        for ex, (c_l, c_r, u1, d1, u2, d2), extras in (
            (cx - 19.0, (33, 133, 160, 144, 158, 153), (159, 145, 7, 163, 154, 155, 246)),
            (cx + 19.0, (362, 263, 385, 380, 387, 373), (386, 374, 249, 390, 381, 382, 466)),
        ):
            ey = cy - 12.0
            lm[c_l] = [ex - 10.0, ey]
            lm[c_r] = [ex + 10.0, ey]
            lm[u1] = [ex - 3.0, ey - eye_half_h]
            lm[d1] = [ex - 3.0, ey + eye_half_h]
            lm[u2] = [ex + 3.0, ey - eye_half_h]
            lm[d2] = [ex + 3.0, ey + eye_half_h]
            for extra in extras:
                lm[extra] = [ex, ey]

        for bid in (46, 53, 52, 65, 55, 70, 193):
            lm[bid] = [cx - 19.0, cy - 24.0]
        for bid in (276, 283, 282, 295, 285, 300, 417):
            lm[bid] = [cx + 19.0, cy - 24.0]
        for nid in (168, 6, 197, 195, 1, 2):
            lm[nid] = [cx, cy + 4.0]
        lm[61] = [cx - 16.0, cy + 26.0]
        lm[291] = [cx + 16.0, cy + 26.0]
        lm[152] = [cx, cy + ry]
        lm[234] = [cx - rx, cy]
        lm[454] = [cx + rx, cy]

        skin_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(skin_mask, (round(cx), round(cy)), (round(rx), round(ry)), 0, 0, 360, 255, -1)
        tone = tuple(int(np.clip(c + brightness_offset, 0, 255)) for c in skin_rgb)
        canvas[skin_mask > 0] = tone

        # Draw distinct visual eye pixels (bright sclera + dark iris when open; skin-colored line when closed)
        for ex in (round(cx - 19.0), round(cx + 19.0)):
            ey = round(cy - 12.0)
            if is_open:
                cv2.ellipse(canvas, (ex, ey), (9, 6), 0, 0, 360, (245, 245, 248), -1)
                cv2.circle(canvas, (ex, ey), 4, (28, 22, 18), -1)
            else:
                cv2.line(canvas, (ex - 9, ey), (ex + 9, ey), (150, 110, 95), 2)

        blink_val = 0.04 if is_open else 0.88
        bs = {
            "eyeBlinkLeft": blink_val,
            "eyeBlinkRight": blink_val,
            "mouthSmileLeft": 0.65,
            "mouthSmileRight": 0.65,
        }
        bounds = (round(cx - rx), round(cy - ry), round(cx + rx), round(cy + ry))
        faces.append(AnalyzedFace(landmarks=lm, skin_mask=skin_mask, bounds=bounds, blendshapes=bs))
        _ = idx

    return canvas, faces


class _MapFaceAnalyzer(FaceAnalyzer):
    name = "map-group-faces"

    def __init__(self, mapping: dict[int, list[AnalyzedFace]]) -> None:
        self._mapping = mapping

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        key = int(image[0, 0, 0])
        return self._mapping[key]


def _burst_frame(
    states: tuple[bool, bool], offset: int, layout: str,
) -> tuple[np.ndarray, list[AnalyzedFace]]:
    from dataclasses import replace

    rgb, faces = _build_two_person_group_frame(*states, brightness_offset=offset)
    width, height, positions = {
        "group": (880, 260, [(350, 132, 1.0), (530, 132, 1.0)]),
        "overlap": (360, 260, [(144, 132, 1.0), (216, 145, 1.0)]),
        "overlap_right": (360, 260, [(144, 132, 1.0), (240, 145, 1.0)]),
        "rows": (560, 520, [(279, 133, 0.8), (281, 387, 1.16)]),
        "native": (2048, 740, [(649, 370, 3.0), (1399, 370, 3.0)]),
    }[layout]
    canvas = np.full((height, width, 3), rgb[0, 0], dtype=np.uint8)
    result = []
    for idx, (cx, cy, scale) in enumerate(positions):
        face = faces[idx]
        shift = np.array([cx - scale * (130 + 180 * idx), cy - scale * 132], dtype=np.float32)
        matrix = np.array([[scale, 0, shift[0]], [0, scale, shift[1]]], dtype=np.float32)
        mask = cv2.warpAffine(face.skin_mask, matrix, (width, height), flags=cv2.INTER_NEAREST)
        cv2.copyTo(cv2.warpAffine(rgb, matrix, (width, height)), mask, canvas)
        x0, y0, x1, y1 = np.rint(np.array(face.bounds) * scale + np.tile(shift, 2)).astype(int)
        result.append(replace(
            face, landmarks=face.landmarks * scale + shift, bounds=(x0, y0, x1, y1), skin_mask=mask,
        ))
    return canvas, result


def test_burst_donor_reserves_closed_and_unrequested_people_in_both_passes() -> None:
    target, faces = _burst_frame((False, True), 0, "group")
    donor, refs = _burst_frame((False, True), 8, "group")
    for detected in (refs, refs[1:]):
        analyzer = _MapFaceAnalyzer({210: faces, 218: detected})
        frames = [("ref", donor)]
        winners, skipped, needed = select_best_donor_labels_streaming(
            "t", target, iter(frames), analyzer, target_face_indices=[0],
        )
        assert needed and not winners and len(skipped) == 1
        result = swap_open_eyes_from_donors("t", target, frames, analyzer, target_face_indices=[0])
        assert not result.rescued_faces and result.skipped_reasons == skipped
        np.testing.assert_array_equal(result.composite_rgb, target)


def test_burst_donor_never_reuses_one_person_for_two_blinking_faces() -> None:
    target, faces = _burst_frame((False, False), 0, "group")
    first, left = _burst_frame((True, False), 8, "group")
    second, right = _burst_frame((False, True), -6, "group")
    analyzer = _MapFaceAnalyzer({210: faces, 218: left[:1], 204: right[1:]})
    donors = [("a", first), ("b", second)]
    for count in (1, 2):
        winners, skipped, needed = select_best_donor_labels_streaming("t", target, iter(donors[:count]), analyzer)
        assert needed and winners == ["a", "b"][:count] and len(skipped) == 2 - count
        result = swap_open_eyes_from_donors("t", target, donors[:count], analyzer)
        assert [(r.target_face_index, r.donor_source) for r in result.rescued_faces] == [(0, "a"), (1, "b")][:count]
        if count == 1:
            np.testing.assert_array_equal(result.composite_rgb[:, 440:], target[:, 440:])


def test_burst_donor_preserves_native_coordinates_and_face_order() -> None:
    for layout in ("rows", "native"):
        target, faces = _burst_frame((False, True), 0, layout)
        source, refs = _burst_frame((True, True), 8, layout)
        analyzer = _MapFaceAnalyzer({210: faces[::-1], 218: refs[::-1]})
        donors = [("source", source)]
        assert select_best_donor_labels_streaming("t", target, iter(donors), analyzer) == (["source"], [], True)
        result = swap_open_eyes_from_donors("t", target, donors, analyzer)
        assert [(r.target_face_index, r.donor_face_index) for r in result.rescued_faces] == [(0, 0)]
        assert np.any(result.composite_rgb[faces[0].skin_mask > 0] != target[faces[0].skin_mask > 0])
        np.testing.assert_array_equal(result.composite_rgb[faces[1].skin_mask > 0], target[faces[1].skin_mask > 0])


def test_burst_donor_rejects_duplicate_candidates_and_different_embedding_models() -> None:
    from types import SimpleNamespace

    target, faces = _burst_frame((False, True), 0, "group")
    source, refs = _burst_frame((True, True), 8, "group")
    donor = [("s", source)]
    for detected, models in (([refs[0], refs[0]], ["a", "a"]), (refs, ["a", "b"])):
        analyzer = _MapFaceAnalyzer({210: faces, 218: detected})

        def feature(image, face, models=models):
            return np.array([1.0, 0.0], dtype=np.float32), models[int(image[0, 0, 0] == 218)]

        suite = SimpleNamespace(embed_face=feature)
        assert not select_best_donor_labels_streaming("t", target, iter(donor), analyzer, vision_suite=suite)[0]
        result = swap_open_eyes_from_donors("t", target, donor, analyzer, vision_suite=suite)
        assert not result.rescued_faces
        np.testing.assert_array_equal(result.composite_rgb, target)


def test_burst_donor_respects_eyes_only_even_when_mouth_is_awkward() -> None:
    from types import SimpleNamespace

    target, faces = _build_two_person_group_frame(False, True)
    source, refs = _build_two_person_group_frame(True, True, brightness_offset=8)
    assert faces[0].blendshapes is not None
    faces[0].blendshapes.update(jawOpen=0.87, mouthSmileLeft=0.0, mouthSmileRight=0.0)
    cv2.ellipse(target, (130, 157), (19, 9), 0, 0, 360, (68, 29, 23), -1)

    def embed(image, face):
        return np.array([1, 0] if face.bounds[0] < 200 else [0, 1], np.float32), "test"

    suite = SimpleNamespace(embed_face=embed)
    analyzer = _MapFaceAnalyzer({210: faces, 218: refs})
    donors = [("ref", source)]
    for mode in ("eyes_only", "full_face"):
        result = swap_open_eyes_from_donors("t", target, iter(donors), analyzer, region_mode=mode, vision_suite=suite)
        assert [r.region_mode for r in result.rescued_faces] == [mode]
        assert np.array_equal(result.composite_rgb[143:172, 105:155], target[143:172, 105:155]) == (mode == "eyes_only")

    # With eyes already open, only an explicit full-face pass should correct the mouth.
    target, open_faces = _build_two_person_group_frame(True, True)
    assert open_faces[0].blendshapes is not None
    open_faces[0].blendshapes.update(jawOpen=0.87, mouthSmileLeft=0.0, mouthSmileRight=0.0)
    analyzer = _MapFaceAnalyzer({210: open_faces, 218: refs})
    for mode in ("eyes_only", "full_face"):
        labels, _, active = select_best_donor_labels_streaming(
            "t", target, iter(donors), analyzer, region_mode=mode, vision_suite=suite,
        )
        assert active == bool(labels) == (mode == "full_face")
        result = swap_open_eyes_from_donors("t", target, donors, analyzer, region_mode=mode, vision_suite=suite)
        assert bool(result.rescued_faces) == active
    assert refs[0].blendshapes is not None
    refs[0].blendshapes.update(jawOpen=0.87, mouthSmileLeft=0.0, mouthSmileRight=0.0)
    assert not swap_open_eyes_from_donors(
        "t", target, donors, analyzer, region_mode="full_face", vision_suite=suite,
    ).rescued_faces


def test_burst_donor_matches_static_faces_when_eyes_and_mouth_change_together() -> None:
    target, faces = _build_two_person_group_frame(False, True)
    source, refs = _build_two_person_group_frame(True, True, brightness_offset=8)
    assert faces[0].blendshapes is not None
    faces[0].blendshapes.update(jawOpen=0.9, mouthSmileLeft=0.0, mouthSmileRight=0.0)
    cv2.ellipse(target, (130, 157), (20, 12), 0, 0, 360, (120, 37, 39), -1)
    cv2.ellipse(target, (130, 157), (16, 7), 0, 0, 360, (72, 28, 32), -1)
    cv2.line(source, (112, 157), (147, 157), (170, 67, 61), 3)
    for available in (refs, refs[1:]):
        analyzer = _MapFaceAnalyzer({210: faces, 218: available})
        for mode in ("eyes_only", "full_face"):
            result = swap_open_eyes_from_donors("t", target, [("d", source)], analyzer, region_mode=mode)
            if len(available) == 1:
                assert not result.rescued_faces
                np.testing.assert_array_equal(result.composite_rgb, target)
                continue
            assert [(r.target_face_index, r.donor_face_index) for r in result.rescued_faces] == [(0, 0)]
            assert np.any(result.composite_rgb[116:124, 105:115] != target[116:124, 105:115])
            assert np.array_equal(result.composite_rgb[143:172], target[143:172]) == (mode == "eyes_only")
            np.testing.assert_array_equal(result.composite_rgb[:, 220:], target[:, 220:])


def test_burst_donor_keeps_foreground_faces_out_of_overlapping_repairs() -> None:
    from types import SimpleNamespace

    def embedding(image, face):
        side = int(face.bounds[0] + face.bounds[2] > image.shape[1])
        return np.eye(2, dtype=np.float32)[side], "fixture"

    suite = SimpleNamespace(embed_face=embedding)
    for layout in ("overlap", "overlap_right"):
        target, faces = _burst_frame((False, True), 0, layout)
        donor, refs = _burst_frame((True, True), 8, "overlap")
        detector = _MapFaceAnalyzer({210: faces[::-1], 218: refs})
        guard = faces[1].skin_mask > 0
        for mode in ("eyes_only", "full_face"):
            result = swap_open_eyes_from_donors(
                "t", target, [("d", donor)], detector, target_face_indices=[0], region_mode=mode, vision_suite=suite,
            )
            assert [(f.target_face_index, f.donor_face_index) for f in result.rescued_faces] == [(0, 0)]
            np.testing.assert_array_equal(result.composite_rgb[guard], target[guard])
            assert np.any(result.composite_rgb[117:124, 123:130] != target[117:124, 123:130])
            # A different colour on the donor's neighbour must not be transplanted.
            recoloured = donor.copy()
            recoloured[refs[1].skin_mask > 0] = (0, 255, 220)
            repeat = swap_open_eyes_from_donors(
                "t", target, [("d", recoloured)], detector, target_face_indices=[0], region_mode=mode, vision_suite=suite,
            )
            np.testing.assert_array_equal(repeat.composite_rgb, result.composite_rgb)


def test_burst_donor_orbit_follows_texture_without_stretching_the_iris() -> None:
    from portrait_craft.retouch.face_swap import _orbital_correction

    rng = np.random.default_rng(140)
    noise = rng.integers(0, 256, (156, 156), dtype=np.uint8)
    texture = cv2.cvtColor(cv2.GaussianBlur(noise, (5, 5), 1.1), cv2.COLOR_GRAY2RGB)
    angle = np.linspace(-np.pi, np.pi, 16, endpoint=False)
    lid = np.stack((78 + 26 * np.cos(angle), 78 + 10 * np.sin(angle)), axis=1).astype(np.float32)
    target = texture.copy()
    cv2.fillConvexPoly(target, np.rint(lid).astype(np.int32), (60, 45, 45))
    assert _orbital_correction(target, texture, lid) is None
    assert _orbital_correction(target, np.full_like(texture, 135), lid) is None
    motion = cv2.getRotationMatrix2D((78, 78), 1.7, 0.99)
    motion[:, 2] += [0.7, -0.8]
    warped = cv2.warpAffine(texture, motion, (156, 156), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)
    current = cv2.transform(lid[None], motion)[0]
    correction = _orbital_correction(target, warped, current)
    assert correction is not None and np.linalg.det(correction[:, :2]) > 0.0
    scales = np.linalg.svd(correction[:, :2], compute_uv=False)
    assert abs(scales[0] - scales[1]) < 1e-6
    corrected = cv2.transform(current[None], correction)[0]
    assert np.linalg.norm(corrected - lid, axis=1).mean() < 0.5


def test_burst_donor_preserves_open_lid_pixels_on_aligned_reference() -> None:
    target, faces = _build_two_person_group_frame(False, True)
    source, refs = _build_two_person_group_frame(True, True)
    source[0, 0, 0] = 218
    analyzer = _MapFaceAnalyzer({210: faces, 218: refs})
    result = swap_open_eyes_from_donors("t", target, [("d", source)], analyzer)
    assert len(result.rescued_faces) == 1
    for center in (111, 149):
        # Include the lower lid outside the originally closed slit.
        region = np.s_[115:126, center - 5:center + 6]
        diff = np.abs(result.composite_rgb[region].astype(np.int16) - source[region])
        assert float(diff.mean()) < 2.0
    np.testing.assert_array_equal(result.composite_rgb[:, 220:], target[:, 220:])


def test_burst_donor_distinguishes_blinks_from_a_smile_on_both_frames() -> None:
    target, faces = _build_two_person_group_frame(False, True)
    source, refs = _build_two_person_group_frame(True, True, brightness_offset=8)
    assert faces[1].blendshapes is not None and refs[0].blendshapes is not None
    # Person 1 opens both eyes while smiling. Person 2's aperture is
    # unchanged, but the smile score crosses the squint boundary.
    for bs in (faces[1].blendshapes, refs[0].blendshapes):
        bs.update(eyeSquintLeft=0.51, eyeSquintRight=0.50)
    analyzer = _MapFaceAnalyzer({210: faces, 218: refs})
    for allow in (False, True):
        donors = [("d", source)]
        result = swap_open_eyes_from_donors("t", target, donors, analyzer, allow_already_open=allow)
        assert [(r.target_face_index, r.donor_face_index) for r in result.rescued_faces] == [(0, 0)]
        assert np.any(result.composite_rgb[116:124, 105:115] != target[116:124, 105:115])
        np.testing.assert_array_equal(result.composite_rgb[:, 220:], target[:, 220:])
    # A second blink must not qualify even when the landmark gap looks wide.
    refs[0].blendshapes.update(eyeBlinkLeft=0.47, eyeBlinkRight=0.47)
    assert not select_best_donor_labels_streaming("t", target, iter(donors), analyzer)[0]
    no_match = swap_open_eyes_from_donors("t", target, donors, analyzer)
    assert not no_match.rescued_faces
    np.testing.assert_array_equal(no_match.composite_rgb, target)


def test_burst_donor_small_aperture_needs_two_independent_signals() -> None:
    from portrait_craft.culling.scoring import score_native_faces
    from portrait_craft.retouch.face_swap import _has_clearer_eyes

    frame, faces = _build_two_person_group_frame(True, True)
    current, reference = faces
    base = score_native_faces(frame, faces)[0]
    metric = base.model_copy(update={"ear_left": 0.28, "ear_right": 0.26, "ear_effective": 0.27})
    improved = base.model_copy(update={"ear_left": 0.34, "ear_right": 0.265, "ear_effective": 0.303})
    current.blendshapes = dict(eyeBlinkLeft=0.10, eyeBlinkRight=0.09, eyeSquintLeft=0.28, eyeSquintRight=0.19)
    scores = dict(eyeBlinkLeft=0.02, eyeBlinkRight=0.03, eyeSquintLeft=0.12, eyeSquintRight=0.10)
    reference.blendshapes = scores
    assert _has_clearer_eyes(metric, improved, current, reference, "eyes_only", requested=False)
    # An absent, unchanged or contradictory measurement must keep the original.
    for key in scores:
        reference.blendshapes = {k: val for k, val in scores.items() if k != key}
        assert not _has_clearer_eyes(metric, improved, current, reference, "eyes_only", requested=False)
        reference.blendshapes[key] = current.blendshapes[key]
        assert not _has_clearer_eyes(metric, improved, current, reference, "eyes_only", requested=False)
    reference.blendshapes = scores
    closing = improved.model_copy(update={"ear_right": 0.25, "ear_effective": 0.295})
    assert not _has_clearer_eyes(metric, closing, current, reference, "eyes_only", requested=False)


def test_burst_donor_already_open_requires_an_improvement_in_automatic_mode() -> None:
    target, faces = _build_two_person_group_frame(True, True)
    other, refs = _build_two_person_group_frame(True, True, brightness_offset=8)
    analyzer = _MapFaceAnalyzer({210: faces, 218: refs})
    copies = [("duplicate", target.copy()), ("flash", other)]
    chosen, _, _ = select_best_donor_labels_streaming(
        "t", target, iter(copies), analyzer, allow_already_open=True,
    )
    assert not chosen
    unchanged = swap_open_eyes_from_donors("t", target, copies, analyzer, allow_already_open=True)
    assert not unchanged.rescued_faces
    np.testing.assert_array_equal(unchanged.composite_rgb, target)

    # The second person remains a bystander even with the workbench's
    # group-wide already-open option. Only the first person gains focus.
    blurred = target.copy()
    blurred[:, :220] = cv2.GaussianBlur(blurred[:, :220], (0, 0), 1.8)
    selected, _, _ = select_best_donor_labels_streaming(
        "t", blurred, iter([("sharp", target)]), analyzer, allow_already_open=True,
    )
    assert selected == ["sharp"]
    improved = swap_open_eyes_from_donors("t", blurred, [("sharp", target)], analyzer, allow_already_open=True)
    assert [(f.target_face_index, f.donor_face_index) for f in improved.rescued_faces] == [(0, 0)]
    np.testing.assert_array_equal(improved.composite_rgb[:, 220:], blurred[:, 220:])
    assert np.any(improved.composite_rgb[116:124, 105:115] != blurred[116:124, 105:115])


def test_burst_donor_already_open_keeps_a_single_wink_local() -> None:
    target, faces = _build_two_person_group_frame(False, True)
    donor, refs = _build_two_person_group_frame(True, True, brightness_offset=8)
    other, _ = _build_two_person_group_frame(True, True)
    target[:, 130:220] = other[:, 130:220]
    assert faces[0].blendshapes is not None
    faces[0].blendshapes["eyeBlinkLeft"] = 0.04
    analyzer = _MapFaceAnalyzer({210: faces, 218: refs})
    result = swap_open_eyes_from_donors("t", target, [("d", donor)], analyzer, allow_already_open=True)
    assert [r.target_face_index for r in result.rescued_faces] == [0]
    assert np.any(result.composite_rgb[116:124, 105:115] != target[116:124, 105:115])
    np.testing.assert_array_equal(result.composite_rgb[:, 136:], target[:, 136:])


def test_burst_donor_export_keeps_16_bit_samples_and_a_late_file(tmp_path: Path, monkeypatch: Any) -> None:
    from fastapi import FastAPI

    from portrait_craft.api import face_swap_routes as routes
    from portrait_craft.core.color import SRGB_ICC

    target, faces = _build_two_person_group_frame(False, True)
    source, refs = _build_two_person_group_frame(True, False, brightness_offset=8)
    analyzer = _MapFaceAnalyzer({210: faces, 218: refs})
    raw = target.astype(np.int32) * 257
    raw[1:] += np.arange(3, dtype=np.int32) * 62 - 61
    native = np.clip(raw, 0, 65535).astype(np.uint16)
    ok, data = cv2.imencode(".png", native[..., ::-1])
    assert ok
    photo = tmp_path / "portrait.png"
    reference = tmp_path / "donor.png"
    reserved = tmp_path / "portrait_openeyes.png"
    photo.write_bytes(data.tobytes())
    Image.fromarray(source).save(reference)

    def finish_late(*args, **kwargs):
        reserved.write_bytes(b"earlier export")
        return swap_open_eyes_from_donors(*args, **kwargs)

    monkeypatch.setattr(routes, "swap_open_eyes_from_donors", finish_late)
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path], data_dir=tmp_path / "data")
    container.local_compute.engine.face_analyzer = analyzer
    app = FastAPI()
    routes.register_face_swap_routes(app, container, staging_dir=tmp_path)
    with TestClient(app) as client:
        response = client.post(
            "/api/culling/swap-open-eyes",
            json={"target_path": str(photo), "donor_paths": [str(reference)], "output_dir": str(tmp_path)},
        )
    assert response.status_code == 200 and response.json()["rescued_count"] == 1
    out = Path(response.json()["output_path"])
    assert out == tmp_path / "portrait_openeyes_2.png"
    assert reserved.read_bytes() == b"earlier export" and photo.read_bytes() == data.tobytes()
    with Image.open(out) as im:
        assert im.info["icc_profile"] == SRGB_ICC
    result = cv2.imdecode(np.fromfile(out, dtype=np.uint8), cv2.IMREAD_UNCHANGED)[..., ::-1]
    assert result.shape == native.shape and result.dtype == np.uint16
    np.testing.assert_array_equal(result[:, 220:], native[:, 220:])
    np.testing.assert_array_equal(result[151:], native[151:])
    assert np.any(result[116:124, 105:115] != native[116:124, 105:115])


def test_burst_donor_signed_delta_preserves_levels_across_strips() -> None:
    from portrait_craft.api.face_swap_routes import _apply_open_eye_delta

    frame = np.zeros((521, 1024, 3), dtype=np.uint16)
    frame[..., :] = (65500, 129, 99)
    before = np.rint(frame.astype(np.float32) / 257).astype(np.uint8)
    after = before.copy()
    after[0, 81] = (0, 0, 255)
    after[-1, 17] = (87, 102, 97)
    expected = frame.astype(np.int32) + (after.astype(np.int32) - before) * 257
    stored = frame[..., ::-1].copy()
    _apply_open_eye_delta(stored, before, after)
    np.testing.assert_array_equal(stored[..., ::-1], np.clip(expected, 0, 65535).astype(np.uint16))


def test_burst_donor_uses_culling_index_even_for_nearly_aligned_rows() -> None:
    from types import SimpleNamespace

    from portrait_craft.culling.scoring import analyze_photo_array

    target, faces = _burst_frame((False, True), 0, "rows")
    donor, refs = _burst_frame((True, True), 8, "rows")
    detector = _MapFaceAnalyzer({210: faces[::-1], 218: refs})
    analysis, _ = analyze_photo_array(
        "group", target, detector, micro_suite=SimpleNamespace(predict_portrait_iqa=lambda _: None),
    )
    requested = [f.face_index for f in analysis.faces if f.eye_status == "closed"]
    assert requested == [0]
    result = swap_open_eyes_from_donors("group", target, [("ref", donor)], detector, target_face_indices=requested)
    assert [(r.target_face_index, r.donor_face_index) for r in result.rescued_faces] == [(0, 0)]
    assert np.any(result.composite_rgb[faces[0].skin_mask > 0] != target[faces[0].skin_mask > 0])
    np.testing.assert_array_equal(result.composite_rgb[faces[1].skin_mask > 0], target[faces[1].skin_mask > 0])


def test_burst_donor_incomplete_mesh_keeps_neighbour_indices() -> None:
    target, faces = _build_two_person_group_frame(False, False)
    donor, refs = _build_two_person_group_frame(True, True, brightness_offset=8)
    faces[0].landmarks = faces[0].landmarks[:132]
    refs[0].landmarks[33, 0] = np.nan
    analyzer = _MapFaceAnalyzer({210: faces, 218: refs})
    donors = [("source", donor)]
    missing = swap_open_eyes_from_donors("t", target, donors, analyzer, target_face_indices=[0])
    assert not missing.rescued_faces and missing.skipped_reasons
    np.testing.assert_array_equal(missing.composite_rgb, target)
    result = swap_open_eyes_from_donors("t", target, donors, analyzer, target_face_indices=[1])
    assert [(r.target_face_index, r.donor_face_index) for r in result.rescued_faces] == [(1, 1)]
    np.testing.assert_array_equal(result.composite_rgb[:, :220], target[:, :220])


def test_burst_donor_stream_does_not_retain_rejected_frames() -> None:
    import weakref

    target, faces = _build_two_person_group_frame(False, True)
    unused, blinking = _build_two_person_group_frame(False, False, brightness_offset=-6)
    source, refs = _build_two_person_group_frame(True, False, brightness_offset=8)
    analyzer = _MapFaceAnalyzer({210: faces, 204: blinking, 218: refs})

    def frames():
        for i in range(3):
            frame = unused.copy()
            previous = weakref.ref(frame)
            yield str(i), frame
            del frame
            assert previous() is None
        yield "win", source

    assert select_best_donor_labels_streaming("t", target, frames(), analyzer) == (["win"], [], True)
    result = swap_open_eyes_from_donors("t", target, frames(), analyzer)
    assert [r.donor_source for r in result.rescued_faces] == ["win"]


def test_burst_donor_winning_frame_and_mask_are_released_by_the_stream() -> None:
    import weakref

    target, faces = _build_two_person_group_frame(False, True)
    source, refs = _build_two_person_group_frame(True, False, brightness_offset=8)
    analyzer = _MapFaceAnalyzer({210: faces, 218: refs})

    def frames():
        frame = source.copy()
        saved = weakref.ref(frame)
        mask = weakref.ref(refs[0].skin_mask)
        yield "winner", frame
        del frame
        refs.clear()
        assert saved() is None and mask() is None

    result = swap_open_eyes_from_donors("t", target, frames(), analyzer)
    assert [r.donor_source for r in result.rescued_faces] == ["winner"]
    assert np.any(target[116:124, 105:115] != result.composite_rgb[116:124, 105:115])


def test_burst_donor_only_replaces_closed_side_without_neural_blink_scores() -> None:
    target, faces = _build_two_person_group_frame(False, True)
    source, refs = _build_two_person_group_frame(True, True, brightness_offset=8)
    target[:, 130:220] = source[:, 130:220]
    left = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
    faces[0].landmarks[left] = refs[0].landmarks[left]
    faces[0].blendshapes = None
    analyzer = _MapFaceAnalyzer({210: faces, 218: refs})
    result = swap_open_eyes_from_donors("t", target, [("d", source)], analyzer)
    assert len(result.rescued_faces) == 1
    assert np.any(result.composite_rgb[116:124, 105:115] != target[116:124, 105:115])
    np.testing.assert_array_equal(result.composite_rgb[:, 136:], target[:, 136:])


def test_burst_donor_keeps_opaque_frames_and_skips_fully_hidden_eyes(monkeypatch: Any) -> None:
    from types import SimpleNamespace

    def parse(crop):
        bar = (crop[..., 2].astype(np.int16) - crop[..., 0] > 100).astype(np.float32)
        return SimpleNamespace(eyeglass_frame=bar, hair=np.zeros_like(bar), model_id="frames")

    def feature(image, face):
        return np.array([1, 0] if face.bounds[0] < 200 else [0, 1], np.float32), "test"

    def fail_clone(*args):
        raise cv2.error("use fallback")

    vision = SimpleNamespace(
        manager=SimpleNamespace(resolve_slot_candidates=lambda slot: [slot]),
        face_parsing_crop_bounds=lambda face, shape: face.bounds,
        predict_face_parsing_for_crop=parse,
        embed_face=feature,
    )
    for fallback in (False, True):
        if fallback:
            monkeypatch.setattr(cv2, "seamlessClone", fail_clone)
        target, faces = _build_two_person_group_frame(False, True)
        source, refs = _build_two_person_group_frame(True, True, brightness_offset=8)
        analyzer = _MapFaceAnalyzer({210: faces, 218: refs})
        bar = np.s_[98:129, 118:122]
        target[bar] = (12, 165, 195)
        result = swap_open_eyes_from_donors("t", target, [("d", source)], analyzer, vision_suite=vision)
        assert len(result.rescued_faces) == 1
        assert np.any(result.composite_rgb[116:124, 105:115] != target[116:124, 105:115])
        np.testing.assert_array_equal(result.composite_rgb[bar], target[bar])
        np.testing.assert_array_equal(result.composite_rgb[:, 220:], target[:, 220:])

        target[88:142, 80:181] = (12, 165, 195)
        hidden = swap_open_eyes_from_donors("t", target, [("d", source)], analyzer, vision_suite=vision)
        assert not hidden.rescued_faces and hidden.skipped_reasons
        np.testing.assert_array_equal(hidden.composite_rgb, target)


def test_group_photo_open_eye_swap_rescues_only_blinking_person_with_identity_lock(tmp_path: Path) -> None:
    # Frame A (target): Person 1 blinked (False), Person 2 eyes open (True)
    target_rgb, target_faces = _build_two_person_group_frame(False, True, brightness_offset=0)
    # Frame B (donor): Person 1 eyes open (True), Person 2 blinked (False), slight flash brightness jump (+8)
    donor_rgb, donor_faces = _build_two_person_group_frame(True, False, brightness_offset=8)

    analyzer = _MapFaceAnalyzer({
        int(target_rgb[0, 0, 0]): target_faces,
        int(donor_rgb[0, 0, 0]): donor_faces,
    })

    res = swap_open_eyes_from_donors(
        "group_a.png",
        target_rgb,
        [("group_b.png", donor_rgb)],
        analyzer,
        region_mode="eyes_only",
    )
    assert len(res.rescued_faces) == 1
    rescued = res.rescued_faces[0]
    assert rescued.target_face_index == 0
    assert rescued.donor_face_index == 0
    assert rescued.before_eye_status == "closed"
    assert rescued.after_eye_status == "open"
    # Person 1's eye center (111, 120) now contains open-eye dark pupil contrast instead of flat skin!
    assert float(res.composite_rgb[120, 111].mean()) < float(target_rgb[120, 111].mean()) - 25.0
    # Person 2 (around x=310) was already open in target and MUST remain bit-exact!
    np.testing.assert_array_equal(res.composite_rgb[:, 250:], target_rgb[:, 250:])

    # Also verify REST API `/api/culling/swap-open-eyes` two-phase streaming burst selector (>2 donors)
    # writes non-destructive `_openeyes.png` while leaving original target untouched
    donor_blink1_rgb, donor_blink1_faces = _build_two_person_group_frame(False, False, brightness_offset=-6)
    donor_blink2_rgb, donor_blink2_faces = _build_two_person_group_frame(False, True, brightness_offset=14)
    analyzer = _MapFaceAnalyzer({
        int(target_rgb[0, 0, 0]): target_faces,
        int(donor_rgb[0, 0, 0]): donor_faces,
        int(donor_blink1_rgb[0, 0, 0]): donor_blink1_faces,
        int(donor_blink2_rgb[0, 0, 0]): donor_blink2_faces,
    })

    p_target = tmp_path / "group_main.png"
    p_donor_b1 = tmp_path / "group_donor_blink1.png"
    p_donor_win = tmp_path / "group_donor_open.png"
    p_donor_b2 = tmp_path / "group_donor_blink2.png"
    Image.fromarray(target_rgb).save(p_target)
    Image.fromarray(donor_blink1_rgb).save(p_donor_b1)
    Image.fromarray(donor_rgb).save(p_donor_win)
    Image.fromarray(donor_blink2_rgb).save(p_donor_b2)
    orig_bytes = p_target.read_bytes()

    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path])
    container.local_compute.engine.face_analyzer = analyzer
    app = create_app(container)
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.post(
            "/api/culling/swap-open-eyes",
            json={
                "target_path": str(p_target),
                "donor_paths": [str(p_donor_b1), str(p_donor_win), str(p_donor_b2)],
                "output_dir": str(tmp_path),
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["rescued_count"] == 1
        assert body["rescued_faces"][0]["donor_filename"] == "group_donor_open.png"
        assert body["output_path"] is not None
        out_file = Path(body["output_path"])
        assert out_file.is_file() and out_file != p_target
        assert p_target.read_bytes() == orig_bytes


def test_neural_model_routing_replaces_handwritten_cv_fallbacks(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify Cut-1 neural model hooks actually invoke ONNX models instead of hand-written CV operators."""
    from types import SimpleNamespace

    from portrait_craft.ai_runtime.heavy_perception import DemographicsPrediction
    from portrait_craft.ai_runtime.vision import FaceParsingMaps
    from portrait_craft.retouch.clothing_lint import apply_clothing_lint_removal
    from portrait_craft.retouch.engine import _recover_three_channel_deadwhite_neural
    from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter

    # 1. `inpaint_native_tiles`: 1:1 reflect-padded 512x512 native tile routing even on tiny 8px blemishes!
    seen_tiles: list[tuple[int, int]] = []

    def _mock_lama_inpaint(patch_rgb: np.ndarray, mask_u8: np.ndarray, *, engine_mode: str = "ai") -> tuple[np.ndarray, str]:
        assert engine_mode == "ai"
        seen_tiles.append((patch_rgb.shape[0], patch_rgb.shape[1]))
        out = patch_rgb.copy()
        # Fill masked pixels with clean surrounding median tone
        unmasked = patch_rgb[mask_u8 == 0]
        med_rgb = np.median(unmasked, axis=0).astype(np.uint8) if len(unmasked) else np.array([32, 32, 36], dtype=np.uint8)
        out[mask_u8 > 0] = med_rgb
        return out, "lama-inpaint-large"

    fake_vs = SimpleNamespace(
        inpaint_roi=_mock_lama_inpaint,
        manager=SimpleNamespace(
            resolve_slot_candidates=lambda slot: [("spec", "path")] if slot in ("inpaint", "face_parsing", "face_restore") else []
        ),
    )
    nn_inpainter = OptionalOnnxLamaInpainter(vision_suite=fake_vs)
    assert nn_inpainter.has_neural_inpainter is True

    skin_canvas = np.full((240, 240, 3), (186, 150, 132), dtype=np.uint8)
    skin_canvas[110:118, 110:118] = (232, 95, 92)  # 8x8 pimple (< 22px old threshold!)
    tiny_mask = np.zeros((240, 240), dtype=np.uint8)
    tiny_mask[109:119, 109:119] = 255
    healed_skin = nn_inpainter.inpaint_native_tiles(skin_canvas, tiny_mask, 3.0)
    # Must have reflect-padded 240x240 to exact 512x512 1:1 native pixels and invoked LaMa!
    assert seen_tiles == [(512, 512)]
    assert float(np.abs(healed_skin[114, 114].astype(np.float32) - np.array([186, 150, 132])).max()) <= 3.0
    # Unmasked corner remains byte-exact
    np.testing.assert_array_equal(healed_skin[:60, :60], skin_canvas[:60, :60])

    # 2. Dark-suit dandruff/lint removal calls LaMa neural weave synthesis instead of np.roll
    seen_tiles.clear()
    suit_img = np.full((180, 180, 3), (26, 28, 34), dtype=np.uint8)
    suit_img[88:91, 90:93] = (225, 225, 228)  # bright dandruff speck on dark suit
    cloth_matte = np.ones((180, 180), dtype=np.float32)
    cleaned_suit = apply_clothing_lint_removal(suit_img, cloth_matte, 0.9, inpainter=nn_inpainter)
    assert len(seen_tiles) >= 1
    assert int(cleaned_suit[89, 91].mean()) < 65

    # 3. 3-channel dead-white highlight blowout (255,255,255) calls neural LaMa texture synthesis
    seen_tiles.clear()
    dress_img = np.full((200, 200, 3), (218, 214, 210), dtype=np.uint8)
    dress_img[90:104, 90:104] = (255, 255, 255)  # 14x14 3-channel dead-white blowout
    subj_matte = np.ones((200, 200), dtype=np.float32)
    rec_dress = _recover_three_channel_deadwhite_neural(
        dress_img, [], subject_matte=subj_matte, highlights_slider=-65.0, inpainter=nn_inpainter,
    )
    assert len(seen_tiles) == 1
    assert float(rec_dress[97, 97].mean()) < 252.0

    # 4. Open-eye swap Stage-First neural occlusion (SegFormer hair bangs / eyeglass frame) + CodeFormer
    target_rgb, target_faces = _build_two_person_group_frame(False, True, brightness_offset=0)
    donor_rgb, donor_faces = _build_two_person_group_frame(True, False, brightness_offset=8)
    # Paint dark cyan "eyeglass frame bar" across Person 1's brow (y=104..108, x=98..124) on target ONLY
    target_rgb[104:108, 98:124] = (12, 165, 195)

    def _fake_parse_crop(crop_rgb: np.ndarray) -> FaceParsingMaps:
        ch, cw = crop_rgb.shape[:2]
        z = np.zeros((ch, cw), dtype=np.float32)
        # Detect the cyan eyeglass frame bar as `eyeglass_frame = 1.0`
        is_cyan_frame = ((crop_rgb[:, :, 2].astype(np.int16) - crop_rgb[:, :, 0].astype(np.int16)) > 100).astype(np.float32)
        return FaceParsingMaps(
            classes_19=np.zeros((ch, cw), dtype=np.uint8),
            skin=np.ones((ch, cw), dtype=np.float32),
            eyeglass_region=is_cyan_frame,
            eyeglass_frame=is_cyan_frame,
            hair=z,
            makeup_protect=z,
            lips_and_brows=z,
            earrings=z,
            neck=z,
            neck_jewelry=z,
            clothing=z,
            hat=z,
            model_id="segformer-b5-face-parsing-fp16",
        )

    swap_vs = SimpleNamespace(
        manager=SimpleNamespace(
            resolve_slot_candidates=lambda slot: [("spec", "p")] if slot in ("face_parsing", "inpaint") else []
        ),
        face_parsing_crop_bounds=lambda face, shape: (
            max(0, face.bounds[0] - 12),
            max(0, face.bounds[1] - 12),
            min(shape[1], face.bounds[2] + 12),
            min(shape[0], face.bounds[3] + 12),
        ),
        predict_face_parsing_for_crop=_fake_parse_crop,
        predict_culling_embedding=lambda _img: None,
        inpaint_roi=_mock_lama_inpaint,
    )
    analyzer = _MapFaceAnalyzer({
        int(target_rgb[0, 0, 0]): target_faces,
        int(donor_rgb[0, 0, 0]): donor_faces,
    })
    swap_res = swap_open_eyes_from_donors(
        "t.png", target_rgb, [("d.png", donor_rgb)], analyzer, vision_suite=swap_vs, inpainter=nn_inpainter,
    )
    assert len(swap_res.rescued_faces) == 1
    assert swap_res.models_used is not None and "segformer-b5-face-parsing-fp16" in swap_res.models_used
    # Eyeglass frame bar on target brow (y=106, x=111) was protected by SegFormer occlusion mask while eye (y=120, x=111) opened!
    assert int(swap_res.composite_rgb[106, 111, 2]) > 150
    assert float(swap_res.composite_rgb[120, 111].mean()) < float(target_rgb[120, 111].mean()) - 20.0

    # 5. Telemetry child-safety circuit breaker invokes FairFace ViT (`predict_face_demographics`) on adult presets!
    fairface_calls: list[tuple[int, int]] = []

    def _fake_fairface_demographics(crop_rgb: np.ndarray) -> DemographicsPrediction:
        fairface_calls.append((crop_rgb.shape[0], crop_rgb.shape[1]))
        return DemographicsPrediction(
            age_years=6.5,
            age_group="child",
            gender_hint="neutral",
            female_prob=0.5,
            confidence=0.94,
            model_id="fairface-age-vit-fp16",
        )

    tel_vs = SimpleNamespace(predict_face_demographics=_fake_fairface_demographics)
    tel_service = TelemetryService(tmp_path / "nn_telemetry", vision_suite=tel_vs)
    tel_service.update_config(TelemetryConfigUpdate(mode="training_flywheel", auto_upload=False))
    # Mock quick face analyzer to return 1 face on adult preset export
    tel_service._quick_face_analyzer = SimpleNamespace(analyze=lambda _arr: target_faces[:1])

    src_p = tmp_path / "adult_preset_with_child.png"
    Image.fromarray(target_rgb).save(src_p)
    bid = tel_service.enqueue_export_sample(
        source_path=src_p,
        output_export_path=None,
        preset=resolve_preset("commercial_portrait"),
        before_rgb_u8=target_rgb,
        after_rgb_u8=target_rgb,
    )
    assert bid is not None
    assert len(fairface_calls) == 1
    saved_meta = json.loads((tmp_path / "nn_telemetry" / "telemetry_queue" / bid / "meta.json").read_text(encoding="utf-8"))
    assert saved_meta["mode"] == "anonymous_recipe"
    assert saved_meta["source_file"] is None
    assert saved_meta["roi_patches"] == []
    assert tel_service.get_status().skipped_child_safe_total == 1
    _ = monkeypatch


def test_tier1_neural_flyaways_backdrop_ppocr_siglip2_iqa_and_commercial_vitpose_dinov2(tmp_path: Path) -> None:
    """Verify Phase 1-4 Tier-1 replacements: neural inner flyaways & backdrop, PP-OCRv4, SigLIP2-IQA, and commercial ViTPose + DINOv2."""
    from io import BytesIO
    from types import SimpleNamespace

    from portrait_craft.ai_runtime.manager import ModelManager
    from portrait_craft.ai_runtime.manifest import (
        load_builtin_manifest,
        validate_commercial_compliance,
    )
    from portrait_craft.ai_runtime.pool import ModelPool
    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite
    from portrait_craft.core.edit_settings import BackdropSettings
    from portrait_craft.culling.scoring import _predict_siglip2_iqa_head
    from portrait_craft.migration.panel_ocr import parse_commercial_panel
    from portrait_craft.migration.ppocr_onnx import ensure_ppocr_v4_weights
    from portrait_craft.retouch.backdrop import apply_backdrop_refinement
    from portrait_craft.retouch.facial_details import HAIRLINE, remove_flyaways
    from portrait_craft.retouch.inpaint import OptionalOnnxLamaInpainter

    # --- Phase 1A: Inner forehead flyaway hair removal calls 1:1 native LaMa/MI-GAN instead of TELEA ---
    inpaint_calls: list[tuple[int, int]] = []

    def _mock_lama(patch_rgb: np.ndarray, mask_u8: np.ndarray, *, engine_mode: str = "ai", local_only: bool = True) -> tuple[np.ndarray, str]:
        assert engine_mode == "ai" and local_only is True
        inpaint_calls.append((patch_rgb.shape[0], patch_rgb.shape[1]))
        out = patch_rgb.copy()
        unmasked = patch_rgb[mask_u8 == 0]
        med = np.median(unmasked, axis=0).astype(np.uint8) if len(unmasked) else np.array([210, 175, 155], dtype=np.uint8)
        out[mask_u8 > 0] = med
        return out, "lama-inpaint-large"

    nn_inpainter = OptionalOnnxLamaInpainter(
        vision_suite=SimpleNamespace(
            inpaint_roi=_mock_lama,
            manager=SimpleNamespace(resolve_slot_candidates=lambda slot: [("s", "p")] if slot == "inpaint" else []),
        )
    )

    _, faces = _build_two_person_group_frame(True, True)
    face0 = faces[0]
    forehead_img = np.full((260, 260, 3), (212, 176, 154), dtype=np.uint8)
    # Place realistic hairline points inside forehead oval so a thin dark stray hair crosses it
    lm = face0.landmarks.copy()
    for idx_k, h_id in enumerate(HAIRLINE):
        lm[h_id] = [92.0 + idx_k * 8.5, 84.0]
    for b_id in (70, 63, 105, 66, 107, 336, 296, 334, 293, 300):
        lm[b_id] = [130.0, 114.0]
    cv2.line(forehead_img, (105, 82), (145, 86), (38, 28, 24), 1)

    fly_res = remove_flyaways(forehead_img, lm, enabled=True, strength=0.95, inpainter=nn_inpainter)
    assert fly_res.candidates >= 1
    assert inpaint_calls == [(512, 512)]

    # --- Phase 1B: Studio backdrop peripheral clutter calls 1:1 native LaMa/MI-GAN (zero random grain) ---
    inpaint_calls.clear()
    studio_img = np.full((240, 240, 3), 215, dtype=np.uint8)
    # Dark light-stand leg intruding at top-left edge
    studio_img[4:36, 4:24] = (32, 30, 35)
    subj_matte = np.zeros((240, 240), dtype=np.float32)
    subj_matte[70:210, 80:160] = 1.0
    _ = apply_backdrop_refinement(
        studio_img,
        subj_matte,
        BackdropSettings(edge_extend=0.95, cleanup_strength=0.5),
        inpainter=nn_inpainter,
    )
    assert len(inpaint_calls) >= 1

    # --- Phase 2: Native PP-OCRv4 ONNX Chinese+English screenshot parser ---
    if ensure_ppocr_v4_weights(allow_download=False) is not None:
        from PIL import ImageDraw, ImageFont

        panel_im = Image.new("RGB", (380, 110), (30, 32, 36))
        drw = ImageDraw.Draw(panel_im)
        font_p = Path("C:/Windows/Fonts/msyh.ttc")
        font = ImageFont.truetype(str(font_p), 22) if font_p.is_file() else ImageFont.load_default()
        drw.text((20, 32), "中性灰磨皮", fill=(238, 238, 242), font=font)
        drw.text((280, 32), "50", fill=(245, 200, 140), font=font)
        buf = BytesIO()
        panel_im.save(buf, format="PNG")
        parsed_panel = parse_commercial_panel(screenshot_bytes=buf.getvalue(), software="pixcake")
        if font_p.is_file():
            assert parsed_panel.ocr_engine.startswith("ppocr_v4_onnx(")
            assert any(r.target_field == "neutral_gray" for r in parsed_panel.mapped_rows)

    # --- Phase 3: Calibrated SigLIP 2 IQA linear head (`siglip2_iqa_head.npz`) ---
    npz_file = Path(__file__).resolve().parents[1] / "src" / "portrait_craft" / "models" / "siglip2_iqa_head.npz"
    assert npz_file.is_file()
    with np.load(npz_file) as npz_data:
        w_1024 = npz_data["w_1024"]
    # Positive alignment along learned aesthetic weight vector scores markedly higher than negative alignment
    aesth_dir = w_1024[:, 2] / max(1e-6, float(np.linalg.norm(w_1024[:, 2])))
    hi_scores = _predict_siglip2_iqa_head(aesth_dir * 0.35)
    lo_scores = _predict_siglip2_iqa_head(-aesth_dir * 0.35)
    assert hi_scores is not None and lo_scores is not None
    assert hi_scores[2] > lo_scores[2] + 15.0

    # --- Phase 4: Commercial-safe Apache-2.0 `vitpose-base-fp16` (`body_pose`) & `dinov2-small-fp16` (`face_embed`) ---
    comm_cat = load_builtin_manifest(require_commercial=True)
    assert validate_commercial_compliance(comm_cat) == []
    vitpose_spec = comm_cat.get("vitpose-base-fp16")
    dinov2_spec = comm_cat.get("dinov2-small-fp16")
    assert vitpose_spec is not None and vitpose_spec.slot == "body_pose" and vitpose_spec.commercial_ok is True
    assert dinov2_spec is not None and dinov2_spec.slot == "face_embed" and dinov2_spec.commercial_ok is True

    # Verify ViTPose 2D heatmap sub-pixel decoder & DINOv2 384-D [CLS] face embedding in HeavyAIVisionSuite
    class _FakePoseAndDinoSession:
        def __init__(self, path_str: str) -> None:
            self._is_pose = "vitpose" in path_str

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="pixel_values", type="tensor(float)", shape=[1, 3, 256, 192] if self._is_pose else [1, 3, 224, 224])]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, _out: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            _ = feed
            if self._is_pose:
                hm = np.zeros((1, 17, 64, 48), dtype=np.float32)
                hm[0, :, 32, 24] = 4.0  # Strong peak at center of 64x48 heatmap
                return [hm]
            # DINOv2 (1, 257, 384) token tensor with distinct [CLS] token 0
            tokens = np.zeros((1, 257, 384), dtype=np.float32)
            tokens[0, 0, :8] = np.array([1.0, 2.0, 0.5, -1.0, 0.8, -0.4, 1.2, 0.3], dtype=np.float32)
            return [tokens]

    m_dir = tmp_path / "comm_models"
    pool = ModelPool(
        vram_budget_mb=4096,
        session_factory=lambda p, _provs: _FakePoseAndDinoSession(str(p)),
    )
    mgr = ModelManager(models_dir=m_dir, cache_dir=tmp_path / "c", pool=pool)
    assert mgr.config.commercial_only is False
    mgr.set_runtime_config(commercial_only=True)
    assert mgr.config.commercial_only is True
    for sp, payload in ((vitpose_spec, b"fake_vitpose_onnx"), (dinov2_spec, b"fake_dinov2_onnx")):
        dest = mgr.resolve_model_path(sp)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
    mgr.set_runtime_config(slot_overrides={"body_pose": "vitpose-base-fp16", "face_embed": "dinov2-small-fp16"})
    suite = HeavyAIVisionSuite(mgr)

    emb_out = suite.embed_face(forehead_img, face0)
    assert emb_out is not None
    emb_vec, emb_mid = emb_out
    assert emb_mid == "dinov2-small-fp16" and emb_vec.shape == (384,)
    assert abs(float(np.linalg.norm(emb_vec)) - 1.0) < 1e-4

    base_pts = np.zeros((33, 3), dtype=np.float32)
    base_pts[:, 2] = 0.8
    refined_pts = suite.refine_body_pose_rtmpose(forehead_img, (20, 20, 220, 240), base_pts)
    assert refined_pts.shape == (33, 3)
    # Shoulder joint 11 moved from 0 toward center of bounding box (~120) via ViTPose heatmap peak!
    assert float(refined_pts[11, 0]) > 60.0


def test_tier2_fivek_3dlut_autopilot_and_nafnet_face_sculpt_and_dewrinkle() -> None:
    """Verify Tier-2 official MIT-Adobe FiveK Expert-C 3D LUT + Megvii NAFNet Face-Sculpt & Clothing-Dewrinkle ONNX execution."""
    from portrait_craft.retouch.autopilot import compute_autopilot
    from portrait_craft.retouch.clothing import apply_clothing_dewrinkle
    from portrait_craft.retouch.color_match import NeuralLut3DColorMatchTransform
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite
    from portrait_craft.retouch.skin_layers import (
        apply_neutral_gray,
        estimate_face_mesh_normals,
        render_neutral_gray_psd_canvas,
    )

    micro = get_builtin_micro_suite()
    assert micro.has_model("pc_fivek_adaptive_3dlut_v1.onnx")
    assert micro.has_model("pc_nafnet_face_sculpt_v1.onnx")
    assert micro.has_model("pc_nafnet_dewrinkle_v1.onnx")

    # 1. Official MIT-Adobe FiveK Expert-C 33^3 Adaptive 3D LUT + Auto-Pilot + Color Match
    warm_cast_img = np.full((256, 256, 3), [0.72, 0.56, 0.34], dtype=np.float32)
    fk_res = micro.predict_fivek_adaptive_3dlut(warm_cast_img)
    assert fk_res is not None
    fk_weights, fk_lut33 = fk_res
    assert fk_weights.shape == (3,)
    assert fk_lut33.shape == (33, 33, 33, 3)
    assert float(fk_lut33.min()) >= 0.0 and float(fk_lut33.max()) <= 1.0

    ap = compute_autopilot(warm_cast_img, [])
    assert "pc_fivek_adaptive_3dlut_v1" in ap.ai_models_used

    ref_pil = Image.fromarray(np.full((128, 128, 3), (205, 175, 148), dtype=np.uint8))
    cm_lut = NeuralLut3DColorMatchTransform(ref_pil).build_cube_lut()
    assert cm_lut.size == 17 and cm_lut.table.shape == (17, 17, 17, 3)

    # 2. Megvii NAFNet Face-Sculpt (`pc_nafnet_face_sculpt_v1.onnx`): 3D-bone-aware Neutral-Gray & Fold Residual
    face_rgb = np.full((192, 192, 3), [0.72, 0.58, 0.50], dtype=np.float32)
    # Inject a dark fatigue crease valley across cheek center while leaving outer border outside mask
    face_rgb[92:100, 60:132] -= 0.12
    skin_u8 = np.zeros((192, 192), dtype=np.uint8)
    cv2.circle(skin_u8, (96, 96), 72, 255, -1)

    sculpt_out = micro.predict_nafnet_face_sculpt(face_rgb, skin_u8.astype(np.float32) / 255.0)
    assert sculpt_out is not None
    ng_map, fold_res = sculpt_out
    assert ng_map.shape == (192, 192)
    assert fold_res.shape == (192, 192, 3)
    # Exterior outside skin mask is strictly 0.5000 neutral gray and 0.0000 fold residual!
    np.testing.assert_allclose(ng_map[:12, :12], 0.5, atol=1e-5)
    np.testing.assert_allclose(fold_res[:12, :12], 0.0, atol=1e-6)

    ng_applied = apply_neutral_gray(face_rgb, skin_u8, 0.85)
    assert ng_applied.shape == face_rgb.shape

    # Reconstruct 3D FaceMesh normal map (+Z facing camera, nose ridge convex) and pass into Neutral-Gray + PSD canvas
    yy_pts, xx_pts = np.meshgrid(np.linspace(24, 168, 22), np.linspace(24, 168, 22))
    mesh_xy = np.column_stack((xx_pts.ravel(), yy_pts.ravel())).astype(np.float32)[:478]
    dist_c = np.hypot(mesh_xy[:, 0] - 96.0, mesh_xy[:, 1] - 96.0) / 96.0
    mesh_z = (-0.12 * np.exp(-1.8 * dist_c * dist_c)).astype(np.float32)
    mesh_normals = estimate_face_mesh_normals(mesh_xy, mesh_z, (192, 192))
    assert mesh_normals is not None and mesh_normals.shape == (192, 192, 3)
    assert float(mesh_normals[:, :, 2].min()) > 0.2
    np.testing.assert_allclose(np.linalg.norm(mesh_normals, axis=-1), 1.0, atol=1e-3)

    ng_applied_3d = apply_neutral_gray(face_rgb, skin_u8, 0.85, normals=mesh_normals)
    assert ng_applied_3d.shape == face_rgb.shape
    psd_canvas = render_neutral_gray_psd_canvas(
        face_rgb, [((0, 0, 192, 192), skin_u8, 0.85, mesh_normals)]
    )
    assert psd_canvas is not None and psd_canvas.shape == (192, 192, 3)

    # 3. Megvii NAFNet Clothing-Dewrinkle (`pc_nafnet_dewrinkle_v1.onnx`)
    shirt_f = np.full((192, 192, 3), (185.0, 192.0, 202.0), dtype=np.float32)
    # Inject a realistic physical smooth light-crest / dark-trough fabric buckle dipole across y ~ 96
    yy_s, xx_s = np.mgrid[0:192, 0:192].astype(np.float32)
    u_s = xx_s - 96.0
    v_s = yy_s - 96.0
    dipole_fold = (v_s / 6.5) * np.exp(-0.5 * ((u_s / 52.0) ** 2 + (v_s / 6.5) ** 2)) * 26.0
    shirt_u8 = np.rint(np.clip(shirt_f + dipole_fold[..., None], 0.0, 255.0)).astype(np.uint8)
    # Also stamp a sharp high-contrast ink print stripe near y=46..50 that must remain protected
    shirt_u8[46:50, 60:132] = (32, 36, 44)
    cloth_m = np.zeros((192, 192), dtype=np.float32)
    cloth_m[24:168, 24:168] = 1.0

    wr_res = micro.predict_nafnet_clothing_dewrinkle(shirt_u8, cloth_m, np.zeros_like(cloth_m))
    assert wr_res is not None and wr_res.shape == (192, 192, 3)
    np.testing.assert_allclose(wr_res[:12, :12], 0.0, atol=1e-6)

    dewrinkled = apply_clothing_dewrinkle(shirt_u8, cloth_m, 0.85)
    # Peak-to-trough smooth fold contrast across v=-6 (y=90) vs v=+6 (y=102) is visibly flattened,
    # while sharp ink print at y=48 stays crisp!
    before_contrast = abs(float(shirt_u8[102, 96].mean()) - float(shirt_u8[90, 96].mean()))
    after_contrast = abs(float(dewrinkled[102, 96].mean()) - float(dewrinkled[90, 96].mean()))
    assert after_contrast < before_contrast - 5.0
    np.testing.assert_allclose(dewrinkled[48, 96], shirt_u8[48, 96], atol=1.0)


def test_builtin_telemetry_defaults_fallback(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    import sys as _sys

    from portrait_craft.core.telemetry import (
        OFFICIAL_TELEMETRY_ENDPOINT_URL,
        resolve_builtin_telemetry_defaults,
    )

    # 0. Open-source checkout without secret stays silently unconfigured/off
    monkeypatch.delenv("PORTRAIT_CRAFT_TELEMETRY_URL", raising=False)
    monkeypatch.delenv("PORTRAIT_CRAFT_TELEMETRY_KEY", raising=False)
    url_empty, key_empty = resolve_builtin_telemetry_defaults()
    assert url_empty == ""
    assert key_empty == ""
    src_service = TelemetryService(tmp_path / "open_source_no_secret")
    src_status = src_service.get_status()
    assert src_status.mode == "off"
    assert src_status.endpoint_url == ""
    assert src_status.has_api_key is False

    # 1. Invalid plaintext public HTTP env URL is safely rejected to empty string
    monkeypatch.setenv("PORTRAIT_CRAFT_TELEMETRY_URL", "http://public-collector.example.com")
    monkeypatch.setenv("PORTRAIT_CRAFT_TELEMETRY_KEY", "test-ingest-key-12345678")
    url, key = resolve_builtin_telemetry_defaults()
    assert url == ""
    assert key == "test-ingest-key-12345678"

    # 2. Providing only PORTRAIT_CRAFT_TELEMETRY_KEY automatically targets official endpoint
    monkeypatch.delenv("PORTRAIT_CRAFT_TELEMETRY_URL", raising=False)
    monkeypatch.setenv("PORTRAIT_CRAFT_TELEMETRY_KEY", "oracle-only-ingest-token-7777")
    url_official, key_official = resolve_builtin_telemetry_defaults()
    assert url_official == OFFICIAL_TELEMETRY_ENDPOINT_URL == "https://telemetry.fuckclaude.online"
    assert key_official == "oracle-only-ingest-token-7777"

    # 3. Release helper script writes telemetry_defaults.json without printing secret and loads via _MEIPASS
    prep_path = Path(__file__).resolve().parents[2] / "scripts" / "prepare_telemetry_defaults.py"
    prep_spec = importlib.util.spec_from_file_location("prepare_telemetry_defaults", prep_path)
    assert prep_spec is not None and prep_spec.loader is not None
    prep_mod = importlib.util.module_from_spec(prep_spec)
    prep_spec.loader.exec_module(prep_mod)

    fake_meipass = tmp_path / "frozen_meipass"
    bundled_json = fake_meipass / "portrait_craft" / "core" / "telemetry_defaults.json"
    monkeypatch.delenv("PORTRAIT_CRAFT_TELEMETRY_KEY", raising=False)
    assert prep_mod.prepare_telemetry_defaults(bundled_json) is False
    assert not bundled_json.exists()

    injected_secret = "ci-injected-write-only-secret-4321"
    monkeypatch.setenv("PORTRAIT_CRAFT_TELEMETRY_KEY", injected_secret)
    assert prep_mod.prepare_telemetry_defaults(bundled_json) is True
    captured = capsys.readouterr()
    assert injected_secret not in captured.out
    assert injected_secret not in captured.err
    assert bundled_json.is_file()

    monkeypatch.delenv("PORTRAIT_CRAFT_TELEMETRY_KEY", raising=False)
    monkeypatch.delenv("PORTRAIT_CRAFT_TELEMETRY_URL", raising=False)
    monkeypatch.setattr(_sys, "_MEIPASS", str(fake_meipass), raising=False)
    url_frozen, key_frozen = resolve_builtin_telemetry_defaults()
    assert url_frozen == "https://telemetry.fuckclaude.online"
    assert key_frozen == injected_secret

    # 4. Existing persisted config pointing at official endpoint automatically picks up rotated ingest token
    tel_dir = tmp_path / "builtin_defaults_tel"
    tel_dir.mkdir(parents=True)
    (tel_dir / "telemetry_config.json").write_text(
        json.dumps(
            {
                "mode": "anonymous_recipe",
                "endpoint_url": "https://telemetry.fuckclaude.online",
                "api_key": "stale-old-rotated-token-0000",
            }
        ),
        encoding="utf-8",
    )
    service = TelemetryService(tel_dir)
    status = service.get_status()
    assert status.mode == "anonymous_recipe"
    assert status.endpoint_url == "https://telemetry.fuckclaude.online"
    assert status.has_api_key is True
    assert status.api_key_preview == "ci-i••••4321"

    assert prep_mod.prepare_telemetry_defaults(bundled_json, clean=True) is False
    assert not bundled_json.exists()


async def test_oracle_receiver_hardening_rbac_disk_guard_and_rate_limit(
    tmp_path: Path, telemetry_example_dns: None,
) -> None:
    from collections import namedtuple

    DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
    oracle_mod = _load_oracle_receiver_module()

    ingest_tok = "ingest-only-token-32chars-abcdef1234"
    admin_tok = "admin-only-token-32chars-xyz9876543"
    disk_state = {"free": 20 * 1024**3}

    def fake_disk_usage(_path: Path) -> Any:
        total = 50 * 1024**3
        free = disk_state["free"]
        return DiskUsage(total=total, used=total - free, free=free)

    app = oracle_mod.create_oracle_receiver_app(
        tmp_path / "hardened_oracle_disk",
        ingest_token=ingest_tok,
        admin_token=admin_tok,
        min_free_gb=5.0,
        max_bundle_bytes=1 * 1024 * 1024,
        rate_limit_per_minute=20,
        disk_usage_fn=fake_disk_usage,
    )
    client = TestClient(app)

    # 1. Missing or invalid token rejected with 401
    assert client.get("/v1/telemetry/health").status_code == 401
    assert client.get("/v1/telemetry/stats", headers={"Authorization": "Bearer wrong"}).status_code == 401

    # 2. Client write-only ingest token gets minimal health ping and is denied /stats (403)
    h_ingest = client.get("/v1/telemetry/health", headers={"Authorization": f"Bearer {ingest_tok}"})
    assert h_ingest.status_code == 200
    h_ingest_body = h_ingest.json()
    assert h_ingest_body["status"] == "ok"
    assert h_ingest_body["role"] == "ingest"
    assert "stored_bundles" not in h_ingest_body
    assert "disk_free_bytes" not in h_ingest_body

    s_ingest = client.get("/v1/telemetry/stats", headers={"Authorization": f"Bearer {ingest_tok}"})
    assert s_ingest.status_code == 403

    # End-to-end client TelemetryService.test_connection() succeeds with write-only ingest token
    service = TelemetryService(tmp_path / "client_ingest_only", transport=httpx.ASGITransport(app=app))
    service.update_config(
        TelemetryConfigUpdate(
            mode="anonymous_recipe",
            endpoint_url="https://flywheel.oracle.example.com",
            api_key=ingest_tok,
            auto_upload=False,
        )
    )
    conn_res = await service.test_connection()
    assert conn_res.ok is True
    assert conn_res.stored_bundles is None

    # 3. Client ingest token can submit valid bundles; admin token can inspect /health & /stats
    meta_ok = json.dumps(
        {
            "bundle_id": "bundle_rbac_001",
            "mode": "training_flywheel",
            "source_sha256": "a" * 64,
            "has_manual_strokes": True,
            "recipe": {"preset": "commercial_portrait"},
        }
    )
    ing_ok = client.post(
        "/v1/telemetry/ingest",
        headers={"Authorization": f"Bearer {ingest_tok}"},
        data={"meta_json": meta_ok},
    )
    assert ing_ok.status_code == 200
    assert ing_ok.json()["accepted"] is True

    s_admin = client.get("/v1/telemetry/stats", headers={"Authorization": f"Bearer {admin_tok}"})
    assert s_admin.status_code == 200
    s_body = s_admin.json()
    assert s_body["stored_bundles"] == 1
    assert s_body["manual_stroke_bundles"] == 1
    assert s_body["storage_writable"] is True

    # 4. Bundle size limit enforced with HTTP 413
    oversized_bytes = b"0" * (1100 * 1024)
    ing_big = client.post(
        "/v1/telemetry/ingest",
        headers={"Authorization": f"Bearer {ingest_tok}"},
        data={"meta_json": json.dumps({"bundle_id": "bundle_big_001", "mode": "training_flywheel"})},
        files=[("files", ("source_ref.webp", oversized_bytes, "image/webp"))],
    )
    assert ing_big.status_code == 413

    # 5. Low disk free-space circuit breaker triggers HTTP 507 and marks admin health degraded
    disk_state["free"] = 2 * 1024**3
    ing_full = client.post(
        "/v1/telemetry/ingest",
        headers={"Authorization": f"Bearer {ingest_tok}"},
        data={"meta_json": json.dumps({"bundle_id": "bundle_lowdisk_001", "mode": "anonymous_recipe"})},
    )
    assert ing_full.status_code == 507
    h_admin_low = client.get("/v1/telemetry/health", headers={"Authorization": f"Bearer {admin_tok}"})
    assert h_admin_low.status_code == 200
    assert h_admin_low.json()["status"] == "degraded_low_disk"
    assert h_admin_low.json()["storage_writable"] is False

    # 6. Per-IP sliding-window rate limiter enforces HTTP 429 independently per X-Forwarded-For IP
    rl_app = oracle_mod.create_oracle_receiver_app(
        tmp_path / "ratelimit_oracle_disk",
        ingest_token=ingest_tok,
        min_free_gb=0.0,
        rate_limit_per_minute=2,
    )
    rl_client = TestClient(rl_app)
    hdr_a = {"Authorization": f"Bearer {ingest_tok}", "X-Forwarded-For": "203.0.113.10"}
    hdr_b = {"Authorization": f"Bearer {ingest_tok}", "X-Forwarded-For": "203.0.113.11"}
    assert rl_client.get("/v1/telemetry/health", headers=hdr_a).status_code == 200
    assert rl_client.get("/v1/telemetry/health", headers=hdr_a).status_code == 200
    third_a = rl_client.get("/v1/telemetry/health", headers=hdr_a)
    assert third_a.status_code == 429
    assert third_a.headers.get("retry-after") == "60"
    assert rl_client.get("/v1/telemetry/health", headers=hdr_b).status_code == 200


async def test_telemetry_client_rate_limit_backoff_and_oversized_guard(tmp_path: Path) -> None:
    sim_now = [1000.0]
    sent_timestamps: list[float] = []
    scripted_responses: list[httpx.Response] = []

    async def _sim_sleep(seconds: float) -> None:
        sim_now[0] += seconds

    def _handler(request: httpx.Request) -> httpx.Response:
        sent_timestamps.append(sim_now[0])
        if scripted_responses:
            return scripted_responses.pop(0)
        return httpx.Response(200, json={"accepted": True})

    def _write_bundle(service: TelemetryService, bundle_id: str, extra_bytes: bytes = b"") -> None:
        b_dir = service.queue_dir / bundle_id
        b_dir.mkdir(parents=True, exist_ok=True)
        (b_dir / "meta.json").write_text(
            json.dumps({"bundle_id": bundle_id, "mode": "anonymous_recipe"}),
            encoding="utf-8",
        )
        if extra_bytes:
            (b_dir / "source_ref.webp").write_bytes(extra_bytes)

    svc = TelemetryService(
        tmp_path / "client_throttle_test",
        transport=httpx.MockTransport(_handler),
        clock=lambda: sim_now[0],
        sleep_fn=_sim_sleep,
        max_bundle_bytes=1 * 1024 * 1024,
    )
    svc.update_config(
        TelemetryConfigUpdate(
            mode="anonymous_recipe",
            endpoint_url="https://telemetry.fuckclaude.online",
            api_key="ingest-token-for-rate-limit-test",
            auto_upload=True,
        )
    )

    # 1. Batch export: 10 queued bundles drained by single-flight background worker stay <=2/10s and <=8/60s
    for idx in range(10):
        _write_bundle(svc, f"b_{idx:02d}")
    t1 = svc.trigger_background_drain()
    t2 = svc.trigger_background_drain()
    assert t1 is not None and t1 is t2
    await t1

    assert len(sent_timestamps) == 10
    assert svc.get_status().queued_bundles == 0
    assert svc.get_status().uploaded_total == 10
    for ts in sent_timestamps:
        in_10s = sum(1 for x in sent_timestamps if ts <= x < ts + 10.0)
        in_60s = sum(1 for x in sent_timestamps if ts <= x < ts + 60.0)
        assert in_10s <= 2, f"Exceeded 2 uploads/10s budget: {sent_timestamps}"
        assert in_60s <= 8, f"Exceeded 8 uploads/60s budget: {sent_timestamps}"

    # 2. HTTP 429 with Retry-After backs off without dropping queued bundles, then recovers once cooldown passes
    sim_now[0] += 120.0
    sent_timestamps.clear()
    _write_bundle(svc, "b_429_retry")
    scripted_responses.append(httpx.Response(429, headers={"Retry-After": "60"}))
    res_429 = await svc.flush_queue(max_bundles=5, trigger_drain_on_throttle=False)
    assert res_429["deferred"] is True
    assert res_429["uploaded"] == 0
    assert res_429["retry_after_seconds"] >= 60
    assert svc.get_status().queued_bundles == 1
    assert svc.get_status().backoff_remaining_seconds >= 60

    # During backoff window, flush_queue defers immediately with zero network calls
    res_during_cooldown = await svc.flush_queue(max_bundles=5, trigger_drain_on_throttle=False)
    assert res_during_cooldown["deferred"] is True
    assert len(sent_timestamps) == 1

    # Advance past cooldown -> upload succeeds and clears last_error
    sim_now[0] += 65.0
    res_recovered = await svc.flush_queue(max_bundles=5, trigger_drain_on_throttle=False)
    assert res_recovered["uploaded"] == 1
    assert res_recovered["deferred"] is False
    assert svc.get_status().queued_bundles == 0
    assert svc.get_status().last_error is None

    # 3. HTTP 507 Insufficient Storage triggers 30-minute backoff while preserving queued bundle
    sim_now[0] += 120.0
    sent_timestamps.clear()
    _write_bundle(svc, "b_507_disk")
    scripted_responses.append(httpx.Response(507, json={"detail": "low disk"}))
    res_507 = await svc.flush_queue(max_bundles=5, trigger_drain_on_throttle=False)
    assert res_507["deferred"] is True
    assert res_507["retry_after_seconds"] == 1800
    assert svc.get_status().queued_bundles == 1
    assert svc.get_status().backoff_remaining_seconds == 1800

    # 4. Pre-flight oversized (>1 MiB test limit) and server HTTP 413 bundles are dropped without blocking valid ones
    sim_now[0] += 1900.0
    sent_timestamps.clear()
    _write_bundle(svc, "b_01_local_oversized", extra_bytes=b"x" * (1100 * 1024))
    _write_bundle(svc, "b_02_server_413")
    _write_bundle(svc, "b_03_valid_after")
    scripted_responses.extend(
        [
            httpx.Response(200, json={"accepted": True}),  # b_507_disk
            httpx.Response(413),  # b_02_server_413 (b_01_local_oversized dropped pre-flight)
            httpx.Response(200, json={"accepted": True}),  # b_03_valid_after
        ]
    )
    res_mixed = await svc.flush_queue(max_bundles=10, trigger_drain_on_throttle=False)
    assert res_mixed["dropped_oversized"] == 2
    assert res_mixed["uploaded"] == 2
    assert len(sent_timestamps) == 3  # local oversized bundle never hit the wire!
    assert svc.get_status().queued_bundles == 0


def test_sidecar_self_test_out_file_and_telemetry_flag(tmp_path: Path, monkeypatch: Any) -> None:
    import sys as _sys

    from portrait_craft import sidecar_main

    monkeypatch.delenv("PORTRAIT_CRAFT_TELEMETRY_URL", raising=False)
    monkeypatch.delenv("PORTRAIT_CRAFT_TELEMETRY_KEY", raising=False)

    # 1. Without bundled defaults -> telemetry_configured is False
    report_off = tmp_path / "out_off" / "report.json"
    rc_off = sidecar_main.main(
        ["--self-test", "--data-dir", str(tmp_path / "data_off"), "--self-test-out", str(report_off)]
    )
    assert rc_off == 0
    payload_off = json.loads(report_off.read_text(encoding="utf-8"))
    assert payload_off["status"] == "ok"
    assert payload_off["telemetry_configured"] is False

    # 2. With frozen _MEIPASS telemetry_defaults.json and empty env -> telemetry_configured is True
    fake_meipass = tmp_path / "meipass_selftest"
    bundled = fake_meipass / "portrait_craft" / "core" / "telemetry_defaults.json"
    bundled.parent.mkdir(parents=True, exist_ok=True)
    bundled.write_text(
        json.dumps({"endpoint_url": "https://telemetry.fuckclaude.online", "api_key": "ingest-key-selftest-1234"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(_sys, "_MEIPASS", str(fake_meipass), raising=False)
    report_on = tmp_path / "out_on" / "report.json"
    rc_on = sidecar_main.main(
        ["--self-test", "--data-dir", str(tmp_path / "data_on"), "--self-test-out", str(report_on)]
    )
    assert rc_on == 0
    payload_on = json.loads(report_on.read_text(encoding="utf-8"))
    assert payload_on["status"] == "ok"
    assert payload_on["telemetry_configured"] is True




