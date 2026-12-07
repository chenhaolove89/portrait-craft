"""Tests for FastAPI REST + WebSockets and FastMCP unified tool registration/invocation."""

from __future__ import annotations

import json
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.agent.runner import AgentRunner
from portrait_craft.api.app import create_app
from portrait_craft.core.color import SRGB_ICC
from portrait_craft.mcp_server.server import create_mcp_server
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
        assert health.json()["mcp"]["tool_count"] == 7

        presets = client.get("/presets")
        assert presets.status_code == 200
        assert presets.json()["count"] == 8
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
        rejected = client.post("/edit/recipe", json={**recipe, "strength_overrides": {"allow_liquify": True}})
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
    }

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
