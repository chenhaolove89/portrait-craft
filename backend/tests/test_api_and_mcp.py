"""Tests for FastAPI REST + WebSockets and FastMCP unified tool registration/invocation."""

from __future__ import annotations

import json
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.agent.runner import AgentRunner
from portrait_craft.api.app import create_app
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.color import SRGB_ICC
from portrait_craft.core.edit_settings import Framing
from portrait_craft.core.framing import Frame
from portrait_craft.core.models import FaceDetectionSummary
from portrait_craft.core.precision import WorkingImage
from portrait_craft.core.presets import get_preset
from portrait_craft.mcp_server.server import create_mcp_server
from portrait_craft.retouch.face import AnalyzedFace, FaceAnalyzer
from portrait_craft.retouch.pose import StaticBodyAnalyzer
from portrait_craft.runtime import create_container


def _seed_photo(path: Path) -> None:
    img = Image.new("RGB", (96, 96), (210, 160, 130))
    img.save(path, format="JPEG")


def test_fastapi_rest_and_websockets(tmp_path: Path) -> None:
    in_dir = tmp_path / "originals"
    out_dir = tmp_path / "outputs"
    in_dir.mkdir()
    heif_path = in_dir / "family_01.jpg"
    Image.new("RGB", (240, 160), (210, 160, 130)).save(heif_path, format="HEIF")

    launched: list[list[str]] = []
    fake_gui = tmp_path / "photocraft.exe"
    fake_gui.write_text("stub")
    pc_adapter = PhotoCraftAdapter(
        cli_path=tmp_path / "missing-cli.exe",
        gui_path=fake_gui,
        launcher=lambda cmd: launched.append(cmd) or type("P", (), {"pid": 101})(),
    )

    container = create_container(
        read_roots=[in_dir],
        write_roots=[out_dir],
        photocraft=pc_adapter,
    )
    app = create_app(container=container)

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["mcp"]["tool_count"] == 8

        presets = client.get("/presets")
        assert presets.status_code == 200
        assert presets.json()["count"] == 16
        assert presets.json()["presets"][0]["name"] == "cool_glow_portrait"

        inspect_resp = client.post("/inspect", json={"folder": str(in_dir)})
        assert inspect_resp.status_code == 200
        assert inspect_resp.json()["supported_images"] == 1
        original_preview = client.get("/files/preview", params={"path": str(heif_path)})
        assert original_preview.status_code == 200
        assert original_preview.headers["content-type"] == "image/jpeg"
        with Image.open(BytesIO(original_preview.content)) as preview_image:
            assert preview_image.size == (240, 160)
            assert preview_image.info["icc_profile"] == SRGB_ICC

        thumbnail = client.get("/files/preview", params={"path": str(heif_path), "max_edge": 64})
        assert thumbnail.status_code == 200
        with Image.open(BytesIO(thumbnail.content)) as preview_image:
            assert preview_image.size == (64, 43)
            assert preview_image.info["icc_profile"] == SRGB_ICC

        recipe = {
            "preset": "vivid_portrait",
            "adjustments": {"color": {"exposure": 0.6}, "framing": {"rotation": 90, "aspect_ratio": "4:5"}},
            "face_edits": [{"face_index": 0, "overrides": {"skin_smoothing": 0.25}}],
            "export_max_edge": 160,
        }
        checked = client.post("/edit/recipe", json=recipe)
        assert checked.status_code == 200
        assert checked.json()["adjustments"]["color"]["exposure"] == 0.6
        assert checked.json()["face_edits"][0]["overrides"]["skin_smoothing"] == 0.25
        allowed_liquify = client.post("/edit/recipe", json={**recipe, "strength_overrides": {"allow_liquify": True}})
        assert allowed_liquify.status_code == 200
        rejected = client.post(
            "/edit/recipe",
            json={**recipe, "preset": "child_safe", "strength_overrides": {"allow_liquify": True}},
        )
        assert rejected.status_code == 422
        rendered = client.post("/edit/preview", json={"input_path": str(heif_path), **recipe})
        assert rendered.status_code == 200
        preview = rendered.json()
        assert preview["face_regions"] == []
        assert preview["source_size"] == [240, 160]
        assert preview["clothing_coverage"] is None
        assert preview["clothing_mask"] is None
        assert sum(preview["histogram"]) == 160 * 200
        before_bytes = b64decode(preview["before"].split(",", 1)[1])
        after_bytes = b64decode(preview["after"].split(",", 1)[1])
        with Image.open(BytesIO(before_bytes)) as before, Image.open(BytesIO(after_bytes)) as after:
            assert before.size == after.size == (160, 200)
            assert sum(after.getpixel((40, 40))) > sum(before.getpixel((40, 40))) + 20

        # In-place overwrite must return 403
        blocked = client.post(
            "/jobs",
            json={"input_dir": str(in_dir), "output_dir": str(in_dir)},
        )
        assert blocked.status_code == 403

        # Valid async batch job + WebSocket streaming
        submitted = client.post(
            "/jobs",
            json={
                "input_dir": str(in_dir),
                "output_dir": str(out_dir),
                **recipe,
                "compute_mode": "local",
            },
        )
        assert submitted.status_code == 202
        job_id = submitted.json()["job_id"]

        ws_frames: list[dict[str, Any]] = []
        with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
            while True:
                try:
                    frame = ws.receive_json()
                except Exception:
                    break
                ws_frames.append(frame)
                if frame.get("status") in {"completed", "partial_failed", "failed", "cancelled"}:
                    break

        assert ws_frames[-1]["status"] == "completed", ws_frames[-1]
        export_path = ws_frames[-1]["results"][0]["output_export_path"]
        assert Path(export_path).exists()
        with Image.open(export_path) as exported:
            assert exported.size == (128, 160)

        # Preview endpoint serves generated export securely
        preview = client.get("/files/preview", params={"path": export_path})
        assert preview.status_code == 200

        # Open in editor endpoint
        opened = client.post("/editor/open", json={"path": export_path})
        assert opened.status_code == 200
        assert opened.json()["launched"] is True
        assert launched == [[str(fake_gui), str(Path(export_path).resolve())]]

        # Native Agent WebSocket offline mode
        with client.websocket_connect("/ws/agent") as agent_ws:
            agent_ws.send_json({"message": f"inspect {in_dir}"})
            events: list[dict[str, Any]] = []
            while True:
                ev = agent_ws.receive_json()
                events.append(ev)
                if ev["event_type"] in {"done", "error"}:
                    break

            event_types = [e["event_type"] for e in events]
            assert "tool_call" in event_types
            assert "tool_result" in event_types
            assert "assistant_delta" in event_types
            assert event_types[-1] == "done"


def test_raw_thumbnail_preview_without_retouching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "portrait.arw"
    original_bytes = b"fake raw data for an adapter test"
    source.write_bytes(original_bytes)
    developed = tmp_path / "developed.tif"
    Image.new("RGB", (960, 640), (210, 160, 130)).save(developed, format="TIFF")
    container = create_container(read_roots=[tmp_path], write_roots=[tmp_path / "out"])

    async def fake_raw_decode(path: Path, work_dir: Path) -> tuple[Path, None]:
        assert path == source
        assert work_dir.is_dir()
        return developed, None

    monkeypatch.setattr(container.pipeline, "_stage_raw_decode", fake_raw_decode)
    with TestClient(create_app(container=container), client=("127.0.0.1", 50000)) as client:
        response = client.get("/files/preview", params={"path": str(source), "max_edge": 64})
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        with Image.open(BytesIO(response.content)) as preview:
            assert preview.size == (64, 43)
            assert preview.info["icc_profile"] == SRGB_ICC
    assert source.read_bytes() == original_bytes


async def test_agent_runner_openai_tool_calling_loop(tmp_path: Path) -> None:
    in_dir = tmp_path / "originals"
    in_dir.mkdir()
    _seed_photo(in_dir / "kid.jpg")

    container = create_container(read_roots=[in_dir], write_roots=[tmp_path / "out"])
    turn = 0

    def llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "list_presets",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        assert any(msg.get("role") == "tool" for msg in body["messages"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "You can use child_safe for natural kid portraits.",
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(llm_handler)) as client:
        runner = AgentRunner(
            container.tools,
            base_url="https://llm.example.test/v1",
            api_key="test-key",
            client=client,
        )
        events = [ev async for ev in runner.run("Which preset is safest for kids?")]

    assert [e.event_type for e in events] == [
        "tool_call",
        "tool_result",
        "assistant_delta",
        "done",
    ]
    assert "child_safe" in events[2].content


async def test_fastmcp_tool_registration_and_invocation(tmp_path: Path) -> None:
    in_dir = tmp_path / "originals"
    out_dir = tmp_path / "exports"
    in_dir.mkdir()
    _seed_photo(in_dir / "sample.jpg")

    container = create_container(
        read_roots=[in_dir],
        write_roots=[out_dir],
        photocraft=PhotoCraftAdapter(cli_path=tmp_path / "missing-cli.exe"),
    )
    mcp = create_mcp_server(container.tools)

    tools = await mcp.list_tools()
    tool_names = {tool.name for tool in tools}
    assert tool_names == {
        "inspect_folder",
        "list_presets",
        "prepare_edit",
        "retouch_batch",
        "get_job_status",
        "retouch_single",
        "open_in_editor",
        "smart_cull",
    }

    description = next(tool.description for tool in tools if tool.name == "list_presets")
    assert "child_safe flag" in description and "all built-in child-safe" not in description
    catalog = (await mcp.call_tool("list_presets", {}))[1]
    assert catalog["count"] == 16
    assert sum(preset["child_safe"] for preset in catalog["presets"]) == 1

    # Invoke inspect_folder and retouch_single through FastMCP directly
    inspect_res = await mcp.call_tool("inspect_folder", {"folder": str(in_dir)})
    inspect_payload = json.loads(inspect_res[0][0].text)
    assert inspect_payload["supported_images"] == 1
    assert inspect_res[1]["supported_images"] == 1

    # PathGuard should block reading outside configured read_roots via MCP
    forbidden = tmp_path / "forbidden"
    forbidden.mkdir()
    try:
        await mcp.call_tool("inspect_folder", {"folder": str(forbidden)})
        raise AssertionError("Expected ToolError from PathGuard")
    except Exception as exc:
        assert "read_roots" in str(exc)

    single_res = await mcp.call_tool(
        "retouch_single",
        {
            "input_path": str(in_dir / "sample.jpg"),
            "output_dir": str(out_dir),
            "preset": "child_safe",
            "wait": True,
        },
    )
    single_payload = json.loads(single_res[0][0].text)
    assert single_payload["status"] == "completed"
    assert single_payload["succeeded_images"] == 1


class _DualSkinFaceAnalyzer(FaceAnalyzer):
    name = "dual-skin-synthetic"

    def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
        faces: list[AnalyzedFace] = []
        h, w = image.shape[:2]
        for (fx0, fy0, fx1, fy1) in (
            (int(w * 0.22), int(h * 0.20), int(w * 0.44), int(h * 0.56)),
            (int(w * 0.56), int(h * 0.22), int(w * 0.78), int(h * 0.58)),
        ):
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[fy0 + 8 : fy1 - 8, fx0 + 8 : fx1 - 8] = 255
            center = np.array([(fx0 + fx1) * 0.5, (fy0 + fy1) * 0.5], dtype=np.float32)
            landmarks = np.tile(center, (468, 1))
            faces.append(AnalyzedFace(landmarks=landmarks, skin_mask=mask, bounds=(fx0, fy0, fx1, fy1)))
        return faces


def test_frame_unmap_framed_box_roundtrip_all_orientations() -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    source = Image.fromarray(arr, mode="RGB")
    for rotation in (0, 90, 180, 270):
        for flip in (False, True):
            for aspect in ("original", "4:5", "16:9"):
                framing = Framing(rotation=rotation, flip_horizontal=flip, aspect_ratio=aspect)
                frame = Frame.create(source.size, framing)
                fw, fh = frame.framed_size
                box = (fw // 7, fh // 6, max(fw // 7 + 8, fw * 2 // 3), max(fh // 6 + 8, fh * 3 // 4))
                expected = frame.apply(source).crop(box)
                src_box = frame.unmap_framed_box(box)
                actual = frame.apply_oriented_only(source.crop(src_box))
                assert actual.size == expected.size
                assert np.array_equal(np.asarray(actual), np.asarray(expected))


def test_preview_wysiwyg_roi_color_match_diagnostics_and_inspect_paths(tmp_path: Path) -> None:
    in_dir = tmp_path / "originals"
    out_dir = tmp_path / "outputs"
    in_dir.mkdir()

    arr = np.full((1500, 2000, 3), 90, dtype=np.uint8)
    arr[300:840, 440:880] = (232, 205, 186)  # bright fair face
    arr[330:870, 1120:1560] = (170, 128, 96)  # warmer tan face
    # Add fine grid pattern in face-1 ROI so 1:1 sharpness vs downscaled is measurable
    arr[420:620:2, 500:760] = np.clip(arr[420:620:2, 500:760].astype(np.int16) - 25, 0, 255).astype(np.uint8)
    portrait_path = in_dir / "session_portrait.jpg"
    Image.fromarray(arr, mode="RGB").save(portrait_path, format="JPEG", quality=96)

    ref_arr = np.full((200, 200, 3), (85, 135, 195), dtype=np.uint8)
    ref_path = in_dir / "cool_ref.jpg"
    Image.fromarray(ref_arr, mode="RGB").save(ref_path, format="JPEG", quality=95)

    local_compute = LocalComputeProvider(
        face_analyzer=_DualSkinFaceAnalyzer(),
        body_analyzer=StaticBodyAnalyzer(),
    )
    container = create_container(
        read_roots=[in_dir],
        write_roots=[out_dir],
        local_compute=local_compute,
    )
    app = create_app(container=container)

    def _decode_data_url(url: str) -> Image.Image:
        payload = url.split(",", 1)[1]
        return Image.open(BytesIO(b64decode(payload)))

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        inspected = client.post(
            "/inspect/paths",
            json={"paths": [str(portrait_path), str(in_dir)], "recursive": False},
        )
        assert inspected.status_code == 200
        inspected_json = inspected.json()
        assert inspected_json["supported_images"] == 2
        assert str(portrait_path) in {item["path"] for item in inspected_json["images"]}

        base_req = {
            "input_path": str(portrait_path),
            "preset": "studio_portrait",
            "strength_overrides": {"skin_whitening": 0.45, "preserve_texture": 0.92},
        }
        fit_plain = client.post("/edit/preview", json=base_req)
        assert fit_plain.status_code == 200
        plain_data = fit_plain.json()
        assert plain_data["source_size"] == [2000, 1500]
        assert plain_data["framed_size"] == [2000, 1500]
        assert plain_data["full_resolution_roi"] is False
        assert plain_data["roi_box"] is None
        assert len(plain_data["face_diagnostics"]) == 2
        diag0, diag1 = plain_data["face_diagnostics"]
        assert diag0["ita_deg"] > diag1["ita_deg"]
        assert diag0["l_med"] > diag1["l_med"]
        assert diag0["whitening_hint"]
        assert 0.0 <= diag0["effective_whitening_gain"] <= 1.0

        matched_req = {
            **base_req,
            "color_match": {
                "reference_path": str(ref_path),
                "strength": 0.85,
                "protect_skin": False,
                "method": "reinhard",
            },
        }
        fit_matched = client.post("/edit/preview", json=matched_req)
        assert fit_matched.status_code == 200
        plain_img = np.asarray(_decode_data_url(plain_data["after"]), dtype=np.int16)
        matched_img = np.asarray(_decode_data_url(fit_matched.json()["after"]), dtype=np.int16)
        assert np.mean(np.abs(matched_img - plain_img)) > 5.0

        roi_resp = client.post(
            "/edit/preview",
            json={
                **matched_req,
                "crop_rect": {"x": 0.20, "y": 0.20, "width": 0.30, "height": 0.30},
                "full_resolution_roi": True,
            },
        )
        assert roi_resp.status_code == 200
        roi_data = roi_resp.json()
        assert roi_data["full_resolution_roi"] is True
        assert roi_data["framed_size"] == [2000, 1500]
        rx, ry, rw, rh = roi_data["roi_box"]
        assert rw >= 600 and rh >= 450
        with _decode_data_url(roi_data["after"]) as roi_after_img:
            assert roi_after_img.size == (rw, rh)
            roi_arr = np.asarray(roi_after_img, dtype=np.int16)

        export_req = client.post(
            "/deliveries",
            json={
                "output_dir": str(out_dir),
                "compute_mode": "local",
                "items": [
                    {
                        "input_path": str(portrait_path),
                        "recipe": {
                            **matched_req,
                            "export_quality": 95,
                        },
                        "rating": 5,
                        "flag": "keep",
                    }
                ],
            },
        )
        assert export_req.status_code == 202
        job_id = export_req.json()["job_id"]
        job_detail = None
        with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
            while True:
                frame = ws.receive_json()
                if frame.get("status") in {"completed", "partial_failed", "failed", "cancelled"}:
                    job_detail = frame
                    break
        assert job_detail is not None and job_detail["status"] == "completed", job_detail
        exported_file = Path(job_detail["results"][0]["output_export_path"])
        assert exported_file.is_file()
        with Image.open(exported_file) as exported_img:
            assert exported_img.size == (2000, 1500)
            full_crop_arr = np.asarray(exported_img.crop((rx, ry, rx + rw, ry + rh)), dtype=np.int16)
        assert np.mean(np.abs(roi_arr - full_crop_arr)) < 4.5


def test_roi_clone_samples_graded_pixels_across_boundary(tmp_path: Path) -> None:
    """Codex P2 #1: clone strokes in ROI preview must sample graded/repaired pixels matching full export."""
    in_dir = tmp_path / "originals"
    out_dir = tmp_path / "outputs"
    in_dir.mkdir()

    arr = np.full((1200, 1600, 3), 75, dtype=np.uint8)
    arr[60:320, 60:320] = (145, 110, 95)  # warm-ish off-ROI clone source block
    photo_path = in_dir / "clone_scene.jpg"
    Image.fromarray(arr, mode="RGB").save(photo_path, format="JPEG", quality=96)

    container = create_container(
        read_roots=[in_dir],
        write_roots=[out_dir],
        local_compute=LocalComputeProvider(
            face_analyzer=_DualSkinFaceAnalyzer(),
            body_analyzer=StaticBodyAnalyzer(),
        ),
    )
    app = create_app(container=container)
    recipe_req = {
        "preset": "natural_portrait",
        "adjustments": {
            "color": {"exposure": 1.35, "temperature": 0.65},
            "repairs": [
                {
                    "kind": "clone",
                    "size": 0.08,
                    "feather": 0.25,
                    "flow": 1.0,
                    "source": [0.12, 0.16],
                    "points": [[0.76, 0.78]],
                }
            ],
        },
        "export_quality": 95,
    }

    def _decode_data_url(url: str) -> Image.Image:
        payload = url.split(",", 1)[1]
        return Image.open(BytesIO(b64decode(payload)))

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        roi_resp = client.post(
            "/edit/preview",
            json={
                "input_path": str(photo_path),
                **recipe_req,
                "crop_rect": {"x": 0.65, "y": 0.65, "width": 0.30, "height": 0.30},
                "full_resolution_roi": True,
            },
        )
        assert roi_resp.status_code == 200
        roi_json = roi_resp.json()
        rx, ry, rw, rh = roi_json["roi_box"]
        with _decode_data_url(roi_json["after"]) as roi_img:
            roi_arr = np.asarray(roi_img, dtype=np.int16)

        export_req = client.post(
            "/deliveries",
            json={
                "output_dir": str(out_dir),
                "compute_mode": "local",
                "items": [{"input_path": str(photo_path), "recipe": recipe_req, "rating": 5, "flag": "keep"}],
            },
        )
        assert export_req.status_code == 202
        job_id = export_req.json()["job_id"]
        job_detail = None
        with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
            while True:
                frame = ws.receive_json()
                if frame.get("status") in {"completed", "partial_failed", "failed", "cancelled"}:
                    job_detail = frame
                    break
        assert job_detail is not None and job_detail["status"] == "completed", job_detail
        exported_file = Path(job_detail["results"][0]["output_export_path"])
        with Image.open(exported_file) as exported_img:
            full_crop_arr = np.asarray(exported_img.crop((rx, ry, rx + rw, ry + rh)), dtype=np.int16)

        dest_ly = round(0.78 * (1200 - 1)) - ry
        dest_lx = round(0.76 * (1600 - 1)) - rx
        patch_roi = roi_arr[dest_ly - 24 : dest_ly + 24, dest_lx - 24 : dest_lx + 24]
        patch_full = full_crop_arr[dest_ly - 24 : dest_ly + 24, dest_lx - 24 : dest_lx + 24]
        assert np.mean(patch_roi[:, :, 0]) > 210
        assert np.mean(np.abs(patch_roi - patch_full)) < 4.5


def test_roi_partial_face_geometry_preserves_skin_layer_neutral_gray() -> None:
    """Codex P2 #2: reshaping a partially visible face must retain neutral-gray skin layers."""
    h, w = 600, 800
    img = np.full((h, w, 3), 100, dtype=np.uint8)
    face_box = (160, 120, 440, 440)
    fx0, fy0, fx1, fy1 = face_box
    yy, xx = np.mgrid[0 : fy1 - fy0, 0 : fx1 - fx0]
    face_base = np.full((fy1 - fy0, fx1 - fx0), 192.0, dtype=np.float32)
    # Create smooth medium-scale shadow blotches (sigma ~11px) so neutral-gray soft light activates strongly.
    face_base -= 36.0 * np.exp(-(((xx - 175.0) ** 2 + (yy - 165.0) ** 2) / (2.0 * 11.0**2)))
    face_base -= 32.0 * np.exp(-(((xx - 210.0) ** 2 + (yy - 215.0) ** 2) / (2.0 * 11.0**2)))
    img[fy0:fy1, fx0:fx1] = np.repeat(np.clip(face_base, 90, 245).astype(np.uint8)[:, :, None], 3, axis=2)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[fy0 + 14 : fy1 - 14, fx0 + 14 : fx1 - 14] = 255
    center = np.array([(fx0 + fx1) * 0.5, (fy0 + fy1) * 0.5], dtype=np.float32)
    landmarks = np.tile(center, (468, 1))
    landmarks[33] = [fx0 + 80, fy0 + 110]
    landmarks[263] = [fx0 + 200, fy0 + 110]
    landmarks[61] = [fx0 + 100, fy0 + 220]
    landmarks[291] = [fx0 + 180, fy0 + 220]
    face = AnalyzedFace(landmarks=landmarks, skin_mask=mask, bounds=face_box)

    class _SinglePartialFaceAnalyzer(FaceAnalyzer):
        name = "single-partial-face"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face]

    provider = LocalComputeProvider(
        face_analyzer=_SinglePartialFaceAnalyzer(),
        body_analyzer=StaticBodyAnalyzer(),
    )
    summary = FaceDetectionSummary(
        faces_detected=1,
        skin_mask_coverage=0.1,
        subject_regions=[{"x": fx0, "y": fy0, "width": fx1 - fx0, "height": fy1 - fy0}],
        retouched=True,
    )
    base_preset = get_preset("studio_portrait")
    with_gray = base_preset.model_copy(
        update={
            "strengths": base_preset.strengths.model_copy(
                update={
                    "skin_smoothing": 0.0,
                    "blemish_removal": 0.0,
                    "skin_whitening": 0.0,
                    "skin_tone_unify": 0.0,
                    "neutral_gray": 0.85,
                    "allow_face_reshape": True,
                    "jaw_slim": 0.35,
                }
            )
        }
    )
    no_gray = with_gray.model_copy(
        update={"strengths": with_gray.strengths.model_copy(update={"neutral_gray": 0.0})}
    )

    roi_bounds = (280, 220, 720, 540)  # slices directly across the face crop
    rx0, ry0, rx1, ry1 = roi_bounds
    source_view = Image.fromarray(img, mode="RGB")

    full_gray, _ = provider.retouch_precision(
        WorkingImage(img.astype(np.float32) / 255.0),
        with_gray,
        summary,
        faces=[face],
        source_view=source_view,
    )
    roi_gray, _ = provider.retouch_precision(
        WorkingImage(img.astype(np.float32) / 255.0),
        with_gray,
        summary,
        faces=[face],
        roi_bounds=roi_bounds,
        source_view=source_view,
    )
    roi_no_gray, _ = provider.retouch_precision(
        WorkingImage(img.astype(np.float32) / 255.0),
        no_gray,
        summary,
        faces=[face],
        roi_bounds=roi_bounds,
        source_view=source_view,
    )

    full_slice = full_gray.rgb[ry0:ry1, rx0:rx1]
    overlap = np.s_[10:180, 10:140]  # inside visible face region of ROI
    blotch_roi = np.s_[50:80, 40:70]  # centered on face_base shadow blotch at (335, 285)
    assert np.mean(np.abs(roi_gray.rgb[blotch_roi] - roi_no_gray.rgb[blotch_roi])) > 0.012
    assert np.mean(np.abs(roi_gray.rgb[overlap] - full_slice[overlap])) < 0.005
    assert np.mean(np.abs(roi_gray.rgb[blotch_roi] - full_slice[blotch_roi])) < 0.005


def test_roi_semantic_mattes_track_reshaped_geometry(tmp_path: Path) -> None:
    from portrait_craft.retouch.clothing import SemanticMatte
    from portrait_craft.retouch.pose import BodyPose

    h, w = 640, 800
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Checkerboard background so background blur changes variance only where matte is background
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.where(((xx // 8 + yy // 8) % 2) == 0, 50, 120).astype(np.uint8)
    img[:, :, :] = bg[:, :, None]
    # Bright vertical torso rectangle (x=280..520, y=140..600)
    img[140:600, 280:520] = (230, 185, 165)

    photo_path = tmp_path / "body_reshape.png"
    Image.fromarray(img, mode="RGB").save(photo_path, format="PNG")

    face_mask = np.zeros((h, w), dtype=np.uint8)
    face_mask[80:160, 360:440] = 255
    face_lm = np.tile(np.array([400.0, 120.0], dtype=np.float32), (468, 1))
    face_lm[33] = [380.0, 108.0]
    face_lm[263] = [420.0, 108.0]
    face_lm[1] = [400.0, 120.0]
    face_lm[10] = [400.0, 72.0]
    face_lm[152] = [400.0, 165.0]
    face = AnalyzedFace(landmarks=face_lm, skin_mask=face_mask, bounds=(360, 80, 440, 160))

    pose_lm = np.tile(np.array([400.0, 120.0, 1.0], dtype=np.float32), (33, 1))
    pose_lm[11, :2] = [310.0, 220.0]
    pose_lm[12, :2] = [490.0, 220.0]
    pose_lm[23, :2] = [330.0, 460.0]
    pose_lm[24, :2] = [470.0, 460.0]
    pose_matte = np.zeros((h, w), dtype=np.float32)
    pose_matte[60:620, 240:560] = 1.0
    pose = BodyPose(landmarks=pose_lm, segmentation=pose_matte, bounds=(240, 60, 560, 620))

    class _FixtureFaces(FaceAnalyzer):
        name = "reshape-matte-faces"

        def analyze(self, image: np.ndarray) -> list[AnalyzedFace]:
            return [face]

    class _ReshapeAwareSubjectMasker:
        def __init__(self) -> None:
            self.seen_images: list[np.ndarray] = []

        def matte(self, image: np.ndarray) -> np.ndarray:
            self.seen_images.append(image.copy())
            return np.where(image[:, :, 0] > 180, 1.0, 0.0).astype(np.float32)

    class _ReshapeAwareClothingSegmenter:
        available = True

        def __init__(self) -> None:
            self.seen_images: list[np.ndarray] = []

        def matte(self, image: np.ndarray, *, include_body_skin: bool = False) -> SemanticMatte:
            self.seen_images.append(image.copy())
            clothes = np.where(image[:, :, 0] > 180, 1.0, 0.0).astype(np.float32)
            return SemanticMatte(
                clothing=clothes,
                person=clothes,
                clothing_coverage=float(np.mean(clothes)),
                body_skin=np.zeros_like(clothes) if include_body_skin else None,
            )

    subject_masker = _ReshapeAwareSubjectMasker()
    clothing_segmenter = _ReshapeAwareClothingSegmenter()
    provider = LocalComputeProvider(
        face_analyzer=_FixtureFaces(),
        body_analyzer=StaticBodyAnalyzer([pose]),
        clothing_segmenter=clothing_segmenter,
    )
    provider.subject_masker = subject_masker
    container = create_container(
        read_roots=[tmp_path],
        write_roots=[tmp_path / "out"],
        local_compute=provider,
        asset_dir=tmp_path / "assets",
        review_dir=tmp_path / "reviews",
    )
    app = create_app(container)

    body_req = {
        "input_path": str(photo_path),
        "preset": "studio_portrait",
        "strength_overrides": {
            "skin_smoothing": 0.0,
            "blemish_removal": 0.0,
            "skin_whitening": 0.0,
            "skin_tone_unify": 0.0,
            "neutral_gray": 0.0,
            "jaw_slim": 0.0,
            "allow_face_reshape": False,
            "allow_body_reshape": True,
            "waist_slim": 0.90,
        },
        "adjustments": {
            "background_blur": 0.90,
            "clothing": {"exposure": -0.6},
        },
        "crop_rect": {"x": 0.25, "y": 0.30, "width": 0.50, "height": 0.45},
        "full_resolution_roi": True,
    }
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        resp = client.post("/edit/preview", json=body_req)
        assert resp.status_code == 200
        assert len(subject_masker.seen_images) == 1
        assert len(clothing_segmenter.seen_images) == 1
        segmented = subject_masker.seen_images[0]
        # Waist region (~y=380) must already be slimmed in the image passed to both segmenters
        original_width = int(np.count_nonzero(img[380, :, 0] > 180))
        reshaped_width = int(np.count_nonzero(segmented[380, :, 0] > 180))
        assert reshaped_width < original_width - 10

        # Newly exposed margin (x=282..288) after waist slimming must be blurred cleanly
        # (checkerboard contrast collapses when matte tracks reshaped boundary),
        # while interior torso remains darkened by the clothing adjustment.
        with Image.open(BytesIO(b64decode(resp.json()["after"].split(",", 1)[1]))) as roi_img:
            roi_arr = np.asarray(roi_img, dtype=np.float32)
        rx, ry, _, _ = resp.json()["roi_box"]
        wy = 380 - ry
        # Compare outside blurred checkerboard region variance vs stripped margin (both < 12 std)
        strip = roi_arr[wy - 12 : wy + 12, 281 - rx : 287 - rx, 0]
        assert float(np.std(strip)) < 12.0
        # Interior torso received negative clothing exposure (-0.6) relative to unadjusted 230
        assert float(np.mean(roi_arr[wy - 10 : wy + 10, 400 - rx - 10 : 400 - rx + 10, 0])) < 205.0

        # Panning another ROI with the same geometry reuses cached semantic mattes
        panned = {**body_req, "crop_rect": {"x": 0.30, "y": 0.32, "width": 0.50, "height": 0.45}}
        resp2 = client.post("/edit/preview", json=panned)
        assert resp2.status_code == 200
        assert len(subject_masker.seen_images) == 1
        assert len(clothing_segmenter.seen_images) == 1


def test_resolve_framed_roi_preserves_requested_viewport_when_limiting_padding() -> None:
    from portrait_craft.core.models import PreviewCropRect
    from portrait_craft.core.pipeline import _ROI_MAX_EDGE, _resolve_framed_roi

    # Large viewport exceeding _ROI_MAX_EDGE (e.g. 6000x4000 requesting x=1500..4500) must keep full requested span
    large_crop = PreviewCropRect(x=0.25, y=0.10, width=0.50, height=0.70)
    fx0, fy0, fx1, fy1 = _resolve_framed_roi((6000, 4000), large_crop)
    assert fx0 <= 1500 and fx1 >= 4500
    assert fx1 - fx0 == 3000
    assert fy0 <= 400 and fy1 >= 3200
    assert fy1 - fy0 == 2800

    # Viewport near _ROI_MAX_EDGE (1950px wide) compresses padding cleanly while keeping full requested bounds <= 2200
    near_cap = PreviewCropRect(x=1000 / 6000, y=500 / 4000, width=1950 / 6000, height=1950 / 4000)
    nx0, ny0, nx1, ny1 = _resolve_framed_roi((6000, 4000), near_cap)
    assert nx0 <= 1000 and nx1 >= 2950
    assert nx1 - nx0 <= _ROI_MAX_EDGE
    assert ny0 <= 500 and ny1 >= 2450
    assert ny1 - ny0 <= _ROI_MAX_EDGE

    # Edge-anchored near-cap viewport reallocates unused padding cleanly
    left_edge = PreviewCropRect(x=10 / 6000, y=10 / 4000, width=2000 / 6000, height=1800 / 4000)
    lx0, ly0, lx1, ly1 = _resolve_framed_roi((6000, 4000), left_edge)
    assert lx0 == 0 and lx1 >= 2010 and (lx1 - lx0) <= _ROI_MAX_EDGE
    assert ly0 == 0 and ly1 >= 1810 and (ly1 - ly0) <= _ROI_MAX_EDGE


async def test_raw_color_match_reference_works_across_preview_and_job_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from portrait_craft.core.models import ColorMatchSettings, SingleRetouchRequest
    from portrait_craft.core.security import PathSecurityError

    in_dir = tmp_path / "originals"
    out_dir = tmp_path / "exports"
    in_dir.mkdir()
    photo = in_dir / "subject.jpg"
    Image.new("RGB", (240, 180), (140, 145, 155)).save(photo, format="JPEG")

    raw_ref = in_dir / "warm_film.dng"
    raw_ref.write_bytes(b"synthetic-dng-reference")
    developed_ref = tmp_path / "developed_ref.tif"
    Image.new("RGB", (240, 180), (225, 175, 130)).save(developed_ref, format="TIFF")

    container = create_container(read_roots=[in_dir], write_roots=[out_dir])
    orig_raw_decode = container.pipeline._stage_raw_decode
    decoded_refs: list[Path] = []

    async def fake_raw_decode(path: Path, work_dir: Path) -> tuple[Path, Path | None]:
        if path == raw_ref:
            assert work_dir.is_dir()
            decoded_refs.append(path)
            return developed_ref, None
        return await orig_raw_decode(path, work_dir)

    monkeypatch.setattr(container.pipeline, "_stage_raw_decode", fake_raw_decode)

    with TestClient(create_app(container=container), client=("127.0.0.1", 50000)) as client:
        preview_resp = client.post(
            "/edit/preview",
            json={
                "input_path": str(photo),
                "preset": "natural_portrait",
                "color_match": {
                    "reference_path": str(raw_ref),
                    "strength": 0.85,
                    "protect_skin": False,
                    "method": "reinhard",
                },
            },
        )
        assert preview_resp.status_code == 200
    assert raw_ref in decoded_refs

    job = await container.job_manager.submit_single(
        SingleRetouchRequest(
            input_path=str(photo),
            output_dir=str(out_dir),
            preset="natural_portrait",
            create_psd=False,
            create_proof=False,
            color_match=ColorMatchSettings(
                reference_path=str(raw_ref),
                strength=0.85,
                protect_skin=False,
                method="reinhard",
            ),
        )
    )
    async for _ in container.job_manager.subscribe(job.job_id):
        pass

    final = container.job_manager.get_job(job.job_id)
    assert final.status == "completed"
    assert final.color_match is not None and final.color_match.reference_path == str(raw_ref)
    assert any(layer.name == "Reference Color Match" for layer in final.results[0].layers)

    with pytest.raises(PathSecurityError):
        await container.job_manager.submit_single(
            SingleRetouchRequest(
                input_path=str(photo),
                output_dir=str(out_dir),
                preset="natural_portrait",
                color_match=ColorMatchSettings(
                    reference_path=r"\\attacker\share\ref.dng",
                    strength=0.85,
                    method="reinhard",
                ),
            )
        )


def test_roi_broad_healing_stroke_matches_full_export(tmp_path: Path) -> None:
    h, w = 1600, 1600
    img = np.full((h, w, 3), (110, 120, 115), dtype=np.uint8)
    # Paint a bright defect patch strictly inside the center of a 20% healing stroke
    img[720:880, 720:880] = (245, 245, 245)

    in_dir = tmp_path / "originals"
    out_dir = tmp_path / "exports"
    in_dir.mkdir()
    photo = in_dir / "heal_broad.png"
    Image.fromarray(img, mode="RGB").save(photo, format="PNG")

    container = create_container(read_roots=[in_dir], write_roots=[out_dir])
    req_body = {
        "input_path": str(photo),
        "preset": "natural_portrait",
        "strength_overrides": {
            "skin_smoothing": 0.0,
            "blemish_removal": 0.0,
            "skin_whitening": 0.0,
            "skin_tone_unify": 0.0,
            "neutral_gray": 0.0,
            "under_eye_cleanup": 0.0,
            "dodge_burn": 0.0,
            "warmth_shift": 0.0,
            "shadow_lift": 0.0,
            "highlight_recovery": 0.0,
        },
        "adjustments": {
            "repairs": [
                {
                    "kind": "heal",
                    "size": 0.20,
                    "feather": 0.2,
                    "flow": 1.0,
                    "points": [[0.46, 0.50], [0.54, 0.50]],
                }
            ]
        },
        # Small 200% viewport completely enclosed inside the broad 20% healing stroke
        "crop_rect": {"x": 0.48, "y": 0.48, "width": 0.04, "height": 0.04},
        "full_resolution_roi": True,
    }
    with TestClient(create_app(container=container), client=("127.0.0.1", 50000)) as client:
        resp = client.post("/edit/preview", json=req_body)
        assert resp.status_code == 200
        with Image.open(BytesIO(b64decode(resp.json()["after"].split(",", 1)[1]))) as roi_img:
            roi_arr = np.asarray(roi_img, dtype=np.float32)

    # Without full-stroke context reconstruction, comp_box is smaller than the heal stroke so
    # _heal skips due to np.all(mask) and the center would remain bright white (~245).
    center = roi_arr[roi_arr.shape[0] // 2 - 20 : roi_arr.shape[0] // 2 + 20,
                     roi_arr.shape[1] // 2 - 20 : roi_arr.shape[1] // 2 + 20]
    assert float(np.mean(center)) < 145.0


def test_roi_clone_source_patch_uses_full_background_blur_halo(tmp_path: Path) -> None:
    """Clone source patches outside the viewport must see the full background-blur halo."""
    h, w = 1600, 2400
    img = np.full((h, w, 3), 250, dtype=np.uint8)
    # Carve a dark box around the clone source block (size=0.08 -> radius=64, src_box ~[534..666, 334..466])
    # with a 50px margin on all sides: halo//2 (48px) stays strictly inside black (10),
    # while the full halo (96px at sigma=24) pulls in the surrounding white walls.
    img[284:516, 484:716] = 10

    in_dir = tmp_path / "originals"
    out_dir = tmp_path / "exports"
    in_dir.mkdir()
    photo = in_dir / "clone_blur_halo.png"
    Image.fromarray(img, mode="RGB").save(photo, format="PNG")

    class _BackgroundOnlySegmenter:
        def matte(self, image: np.ndarray) -> np.ndarray:
            return np.zeros(image.shape[:2], dtype=np.float32)

    provider = LocalComputeProvider(
        face_analyzer=_DualSkinFaceAnalyzer(),
        body_analyzer=StaticBodyAnalyzer(),
    )
    provider.subject_masker = _BackgroundOnlySegmenter()
    container = create_container(
        read_roots=[in_dir],
        write_roots=[out_dir],
        local_compute=provider,
    )
    recipe_req = {
        "preset": "natural_portrait",
        "export_format": "png",
        "create_psd": False,
        "create_proof": False,
        "strength_overrides": {
            "skin_smoothing": 0.0,
            "blemish_removal": 0.0,
            "skin_whitening": 0.0,
            "skin_tone_unify": 0.0,
            "neutral_gray": 0.0,
            "under_eye_cleanup": 0.0,
            "dodge_burn": 0.0,
            "warmth_shift": 0.0,
            "shadow_lift": 0.0,
            "highlight_recovery": 0.0,
        },
        "adjustments": {
            "background_blur": 1.0,
            "repairs": [
                {
                    "kind": "clone",
                    "size": 0.08,
                    "feather": 0.0,
                    "flow": 1.0,
                    "source": [600 / (w - 1), 400 / (h - 1)],
                    "points": [[0.85, 0.75]],
                }
            ],
        },
    }

    with TestClient(create_app(container=container), client=("127.0.0.1", 50000)) as client:
        roi_resp = client.post(
            "/edit/preview",
            json={
                "input_path": str(photo),
                **recipe_req,
                "crop_rect": {"x": 0.75, "y": 0.65, "width": 0.20, "height": 0.20},
                "full_resolution_roi": True,
            },
        )
        assert roi_resp.status_code == 200
        roi_json = roi_resp.json()
        rx, ry, rw, rh = roi_json["roi_box"]
        with Image.open(BytesIO(b64decode(roi_json["after"].split(",", 1)[1]))) as roi_img:
            roi_arr = np.asarray(roi_img, dtype=np.int16)

        export_req = client.post(
            "/deliveries",
            json={
                "output_dir": str(out_dir),
                "compute_mode": "local",
                "items": [{"input_path": str(photo), "recipe": recipe_req}],
            },
        )
        assert export_req.status_code == 202
        job_id = export_req.json()["job_id"]
        with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
            while True:
                frame = ws.receive_json()
                if frame.get("status") in {"completed", "partial_failed", "failed", "cancelled"}:
                    job_detail = frame
                    break
        assert job_detail["status"] == "completed", job_detail
        with Image.open(Path(job_detail["results"][0]["output_export_path"])) as exported_img:
            full_arr = np.asarray(exported_img.crop((rx, ry, rx + rw, ry + rh)), dtype=np.int16)

    dest_lx = round(0.85 * (w - 1)) - rx
    dest_ly = round(0.75 * (h - 1)) - ry
    # Center of cloned circle is far from white walls (stays at dark 10);
    # rim band captures the white-wall blur spillover beyond halo//2.
    center_full = full_arr[dest_ly - 4 : dest_ly + 4, dest_lx - 4 : dest_lx + 4]
    edge_roi = roi_arr[dest_ly - 4 : dest_ly + 4, dest_lx + 55 : dest_lx + 59]
    edge_full = full_arr[dest_ly - 4 : dest_ly + 4, dest_lx + 55 : dest_lx + 59]
    assert float(np.mean(edge_full)) > float(np.mean(center_full)) + 1.0
    assert float(np.mean(edge_roi)) > float(np.mean(center_full)) + 1.0
    assert abs(float(np.mean(edge_roi)) - float(np.mean(edge_full))) < 1.0
    assert float(np.mean(np.abs(edge_roi - edge_full))) < 3.5


def test_preset_thumbnails_and_session_identities_api_with_path_security(tmp_path: Path) -> None:
    in_dir = tmp_path / "originals"
    out_dir = tmp_path / "outputs"
    outside = tmp_path / "outside.jpg"
    in_dir.mkdir()
    out_dir.mkdir()

    photo = in_dir / "session_01.jpg"
    photo2 = in_dir / "session_02.jpg"
    Image.new("RGB", (320, 220), (195, 152, 132)).save(photo, format="JPEG", quality=95)
    Image.new("RGB", (320, 220), (170, 132, 112)).save(photo2, format="JPEG", quality=95)
    Image.new("RGB", (120, 120), (180, 140, 120)).save(outside, format="JPEG")

    container = create_container(read_roots=[in_dir], write_roots=[out_dir])
    app = create_app(container=container)

    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        for endpoint in ("/presets/thumbnails", "/api/presets/thumbnails"):
            resp = client.post(
                endpoint,
                json={"input_path": str(photo), "presets": ["natural_portrait", "commercial_portrait"], "max_edge": 160},
            )
            assert resp.status_code == 200, resp.text
            payload = resp.json()
            assert set(payload["thumbnails"].keys()) == {"natural_portrait", "commercial_portrait"}
            for data_url in payload["thumbnails"].values():
                assert data_url.startswith("data:image/jpeg;base64,")
                with Image.open(BytesIO(b64decode(data_url.split(",", 1)[1]))) as thumb_img:
                    assert max(thumb_img.size) == 160

        # Reject UNC, network URI, device namespace, and paths outside read_roots.
        for bad_path in (
            r"\\attacker\share\evil.jpg",
            "//attacker/share/evil.jpg",
            "smb://attacker/share/evil.jpg",
            r"\\.\PhysicalDrive0",
            str(outside),
        ):
            blocked = client.post(
                "/presets/thumbnails",
                json={"input_path": bad_path},
            )
            assert blocked.status_code == 403, f"Expected 403 for {bad_path}, got {blocked.status_code}"

        id_resp = client.post(
            "/session/identities",
            json={"paths": [str(photo), str(photo2)]},
        )
        assert id_resp.status_code == 200, id_resp.text
        id_data = id_resp.json()
        assert len(id_data["photos"]) == 2
        assert id_data["photos"][0]["input_path"] == str(photo)

        blocked_id = client.post(
            "/session/identities",
            json={"paths": [str(photo), r"\\attacker\share\evil.jpg"]},
        )
        assert blocked_id.status_code == 403
