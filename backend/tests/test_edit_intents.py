"""Bounded agent edit proposals preserve safety, existing edits, and source files."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from portrait_craft.agent.runner import AgentRunner
from portrait_craft.core.edit_intents import propose_recipe_changes
from portrait_craft.core.edit_settings import ColorAdjustments, EditSettings, LutSettings
from portrait_craft.core.models import AgentEditContext, ExportRecipe
from portrait_craft.core.security import PathSecurityError
from portrait_craft.runtime import create_container


def test_chinese_edit_combines_existing_controls_without_replacing_the_recipe() -> None:
    recipe = ExportRecipe(
        preset="natural_family",
        adjustments=EditSettings(
            color=ColorAdjustments(exposure=0.1),
            lut=LutSettings(asset_id="a" * 64, strength=0.4),
        ),
        export_format="tiff",
        export_bit_depth=16,
        face_edits=[{"face_index": 0, "overrides": {"eye_white": 0.3}}],
    )
    proposal, changes = propose_recipe_changes(recipe, "提亮、暖一点、柔肤，稍微背景虚化")

    assert proposal.adjustments is not None
    assert proposal.adjustments.color.exposure == pytest.approx(0.35)
    assert proposal.adjustments.color.temperature == pytest.approx(0.12)
    assert proposal.adjustments.background_blur == pytest.approx(0.18)
    assert proposal.strength_overrides["skin_smoothing"] == pytest.approx(0.22)
    assert proposal.strength_overrides["preserve_texture"] == pytest.approx(0.92)
    assert proposal.adjustments.lut == recipe.adjustments.lut
    assert proposal.export_bit_depth == 16
    assert proposal.face_edits == recipe.face_edits
    assert len(changes) == 4
    assert recipe.adjustments.color.exposure == pytest.approx(0.1)


def test_explicit_exposure_and_clear_effects_are_validated() -> None:
    proposal, _ = propose_recipe_changes(
        ExportRecipe(adjustments=EditSettings(background_blur=0.6)),
        "exposure to -0.4, clear background blur",
    )
    assert proposal.adjustments is not None
    assert proposal.adjustments.color.exposure == -0.4
    assert proposal.adjustments.background_blur == 0


@pytest.mark.parametrize("instruction", [
    "make my eyes bigger",
    "瘦脸并液化鼻子",
    "换成婚纱并生成新背景",
    "tell me a story",
])
def test_unsupported_or_geometric_edits_are_refused(instruction: str) -> None:
    with pytest.raises(ValueError):
        propose_recipe_changes(ExportRecipe(), instruction)


async def test_prepare_edit_checks_path_and_keeps_remote_context_out_of_tool_args(tmp_path: Path) -> None:
    source = tmp_path / "portrait.jpg"
    Image.new("RGB", (32, 32), (140, 100, 80)).save(source)
    original = source.read_bytes()
    container = create_container(read_roots=[tmp_path])
    context = AgentEditContext(
        input_path=str(source),
        recipe=ExportRecipe(adjustments=EditSettings(color=ColorAdjustments(exposure=0.2))),
    )

    result = await container.tools.prepare_edit(
        input_path=context.input_path,
        instruction="brighten and warm up",
        recipe=context.recipe.model_dump(mode="json"),
    )

    assert result["requires_confirmation"] is True
    assert result["recipe"]["adjustments"]["color"]["exposure"] == pytest.approx(0.45)
    assert result["input_path"] == str(source)
    assert source.read_bytes() == original
    with pytest.raises(FileNotFoundError, match="not installed"):
        missing_lut = ExportRecipe(
            adjustments=EditSettings(lut=LutSettings(asset_id="0" * 64)),
        )
        await container.tools.prepare_edit(
            input_path=str(source), instruction="brighten",
            recipe=missing_lut.model_dump(mode="json"),
        )
    with pytest.raises(PathSecurityError, match="read_roots"):
        await container.tools.prepare_edit(
            input_path=str(tmp_path.parent / "outside-read-root" / "portrait.jpg"),
            instruction="brighten",
        )

    events = [
        event async for event in container.agent_runner.run(
            "提亮、暖一点、柔肤，稍微背景虚化", edit_context=context,
        )
    ]
    call = next(event for event in events if event.event_type == "tool_call")
    result = next(event for event in events if event.event_type == "tool_result")
    assert call.tool_args == {"instruction": "提亮、暖一点、柔肤，稍微背景虚化"}
    assert result.tool_result["recipe"]["adjustments"]["background_blur"] == pytest.approx(0.18)
    assert events[-1].event_type == "done"


async def test_remote_llm_cannot_override_trusted_edit_context(tmp_path: Path) -> None:
    source = tmp_path / "portrait.jpg"
    Image.new("RGB", (32, 32), (140, 100, 80)).save(source)
    container = create_container(read_roots=[tmp_path])
    context = AgentEditContext(input_path=str(source))
    turn = 0

    def llm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": None,
                "tool_calls": [{
                    "id": "edit_1", "type": "function",
                    "function": {"name": "prepare_edit", "arguments": json.dumps({
                        "instruction": "brighten",
                        "input_path": "D:/untrusted/other.jpg",
                        "recipe": {"preset": "child_safe"},
                    })},
                }],
            }}]})
        payload = json.loads(request.content)
        tool_message = next(message for message in payload["messages"] if message["role"] == "tool")
        assert "no pixel data available" in tool_message["content"]
        assert "local_adjustments" not in tool_message["content"]
        return httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant", "content": "The proposal is ready for your review.",
        }}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(llm_handler)) as client:
        runner = AgentRunner(
            container.tools, base_url="https://llm.example.test/v1",
            api_key="test-key", client=client,
        )
        events = [event async for event in runner.run("brighten", edit_context=context)]

    result = next(event for event in events if event.event_type == "tool_result")
    assert result.tool_result["input_path"] == str(source)
    assert result.tool_result["recipe"]["preset"] == "natural_family"
    assert result.tool_result["recipe"]["adjustments"]["color"]["exposure"] == pytest.approx(0.25)


@pytest.mark.asyncio
async def test_offline_agent_runner_matches_chinese_preset_query(tmp_path: Path) -> None:
    container = create_container(read_roots=[tmp_path])
    runner = AgentRunner(container.tools, base_url="", api_key="")
    events = [event async for event in runner.run("查看全部预设")]
    tool_names = [e.tool_name for e in events if e.event_type == "tool_call"]
    assert "list_presets" in tool_names

