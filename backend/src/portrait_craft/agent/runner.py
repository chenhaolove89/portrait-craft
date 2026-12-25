"""Native In-App Agent Runner with OpenAI-compatible loop and offline deterministic fallback."""

from __future__ import annotations

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

import httpx

from portrait_craft.agent.tools import PortraitTools
from portrait_craft.ai_runtime.llamacpp_runner import LlamaCppServerManager
from portrait_craft.core.models import AgentEditContext, AgentEvent

SYSTEM_PROMPT = (
    "You are Portrait Craft Studio Assistant. You help photographers inspect portrait folders, "
    "select non-destructive child-safe presets, launch batch/single retouching jobs using local "
    "or cloud compute, monitor job progress, and open layered PSD outputs in PhotoCraft. "
    "For current-image adjustments, call prepare_edit with only the user's instruction. Its path "
    "and recipe come from the trusted desktop context, never from invented paths. It prepares a "
    "recipe for actual desktop preview and explicit confirmation; do not claim to have inspected "
    "pixels or applied an edit. Do not enable face/body geometry or generative replacement. "
    "Never recommend overwriting camera originals."
)

_WINDOWS_OR_UNIX_PATH_RE = re.compile(
    r'(?:[A-Za-z]:\\[^\s"\']+|/(?:[^\s"\']+/)+[^\s"\']*|\./[^\s"\']+)'
)


class AgentRunner:
    """Provider-agnostic tool-calling agent yielding streaming AgentEvent messages."""

    def __init__(
        self,
        tools: PortraitTools,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        max_steps: int = 5,
        client: httpx.AsyncClient | None = None,
        model_manager: Any = None,
    ) -> None:
        self.tools = tools
        self.model_manager = model_manager
        self.base_url = (
            base_url
            if base_url is not None
            else (
                os.environ.get("PORTRAIT_CRAFT_AGENT_BASE_URL", "").strip()
                or os.environ.get("PORTRAIT_CRAFT_LOCAL_VLM_URL", "").strip()
            )
        ).rstrip("/")
        self.api_key = (
            api_key
            if api_key is not None
            else os.environ.get("PORTRAIT_CRAFT_AGENT_API_KEY", "")
        )
        self.model = (
            model
            if model is not None
            else os.environ.get("PORTRAIT_CRAFT_AGENT_MODEL", "")
        ) or self._resolve_default_model()
        self.max_steps = max_steps
        self._injected_client = client
        self._managed_llama = LlamaCppServerManager(model_manager) if model_manager is not None else None

    def _resolve_default_model(self) -> str:
        if self.model_manager is not None:
            try:
                cands = self.model_manager.resolve_slot_candidates("vlm_agent", runtime="gguf")
                if cands:
                    return str(cands[0][0].id)
            except Exception:
                pass
        return "gpt-4o-mini"

    @property
    def is_loopback_vlm(self) -> bool:
        if not self.base_url:
            return False
        host = (urlparse(self.base_url).hostname or "").lower()
        return host in {"127.0.0.1", "localhost", "::1"}

    @property
    def has_remote_llm(self) -> bool:
        return bool(self.base_url and (self.api_key or self.is_loopback_vlm))

    async def run(
        self,
        message: str,
        *,
        history: list[dict[str, Any]] | None = None,
        session_id: str | None = None,
        edit_context: AgentEditContext | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Execute a user prompt through the LLM tool loop or deterministic offline parser."""
        prompt = message.strip()
        if not prompt:
            yield AgentEvent(
                event_type="error",
                content="Prompt cannot be empty.",
                session_id=session_id,
            )
            return

        if not self.has_remote_llm and self._managed_llama is not None:
            started = await asyncio.to_thread(self._managed_llama.ensure_started)
            if started is not None:
                managed_url, managed_model = started
                self.base_url = managed_url
                if not os.environ.get("PORTRAIT_CRAFT_AGENT_MODEL", ""):
                    self.model = managed_model

        if self.has_remote_llm:
            async for event in self._run_openai_compatible(
                prompt,
                history=history,
                session_id=session_id,
                edit_context=edit_context,
            ):
                yield event
            return

        async for event in self._run_offline_fallback(
            prompt, session_id=session_id, edit_context=edit_context,
        ):
            yield event

    async def _execute_tool_and_emit(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        session_id: str | None,
        edit_context: AgentEditContext | None = None,
    ) -> tuple[dict[str, Any], list[AgentEvent]]:
        dispatch_args = tool_args
        emitted_args = tool_args
        if tool_name == "prepare_edit":
            instruction = tool_args.get("instruction")
            emitted_args = {"instruction": instruction if isinstance(instruction, str) else ""}
            if edit_context is None:
                dispatch_args = {}
            else:
                dispatch_args = {
                    **emitted_args,
                    "input_path": edit_context.input_path,
                    "recipe": edit_context.recipe.model_dump(mode="json"),
                }
        events: list[AgentEvent] = [
            AgentEvent(
                event_type="tool_call",
                tool_name=tool_name,
                tool_args=emitted_args,
                content=f"Calling {tool_name}",
                session_id=session_id,
            )
        ]
        try:
            result = await self.tools.dispatch(tool_name, dispatch_args)
            events.append(
                AgentEvent(
                    event_type="tool_result",
                    tool_name=tool_name,
                    tool_result=result,
                    content=f"{tool_name} completed",
                    session_id=session_id,
                )
            )
            return result, events
        except Exception as exc:
            error_payload = {"error": str(exc)}
            events.append(
                AgentEvent(
                    event_type="tool_result",
                    tool_name=tool_name,
                    tool_result=error_payload,
                    content=f"{tool_name} failed: {exc}",
                    session_id=session_id,
                )
            )
            return error_payload, events

    async def _run_offline_fallback(
        self,
        prompt: str,
        *,
        session_id: str | None,
        edit_context: AgentEditContext | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Deterministic offline parser for testing and no-API-key desktop operation."""
        lower = prompt.lower()
        paths = _WINDOWS_OR_UNIX_PATH_RE.findall(prompt)
        batch_request = ("retouch" in lower or "batch" in lower) and len(paths) >= 2

        preset = "natural_family"
        for candidate in ("child_safe", "backlit_warm", "cool_glow_portrait", "vivid_portrait", "natural_family"):
            if candidate in lower:
                preset = candidate
                break

        compute_mode = "local"
        if "cloud" in lower:
            compute_mode = "cloud"
        elif "hybrid" in lower:
            compute_mode = "hybrid"

        if ("preset" in lower or "预设" in lower) and not batch_request:
            result, events = await self._execute_tool_and_emit("list_presets", {}, session_id)
            for ev in events:
                yield ev
            names = ", ".join(p["name"] for p in result.get("presets", []))
            yield AgentEvent(
                event_type="assistant_delta",
                content=f"Available presets ({result.get('count', 0)}): {names}.",
                session_id=session_id,
            )
            yield AgentEvent(event_type="done", content="done", session_id=session_id)
            return

        if "inspect" in lower or "scan" in lower or "check folder" in lower:
            if not paths:
                yield AgentEvent(
                    event_type="assistant_delta",
                    content="Please provide a folder path to inspect (for example: inspect D:\\Photos\\Shoot).",
                    session_id=session_id,
                )
                yield AgentEvent(event_type="done", content="done", session_id=session_id)
                return
            result, events = await self._execute_tool_and_emit(
                "inspect_folder",
                {"folder": paths[0]},
                session_id,
            )
            for ev in events:
                yield ev
            if "error" in result:
                summary = f"Inspection failed: {result['error']}"
            else:
                summary = (
                    f"Inspected {result.get('folder')}: {result.get('supported_images', 0)} "
                    f"supported image(s) ({result.get('raw_count', 0)} RAW, "
                    f"{result.get('raster_count', 0)} raster)."
                )
            yield AgentEvent(
                event_type="assistant_delta",
                content=summary,
                session_id=session_id,
            )
            yield AgentEvent(event_type="done", content="done", session_id=session_id)
            return

        if "job" in lower and ("status" in lower or "check" in lower):
            match = re.search(r"\b([0-9a-f]{8,16})\b", lower)
            if match:
                result, events = await self._execute_tool_and_emit(
                    "get_job_status",
                    {"job_id": match.group(1)},
                    session_id,
                )
                for ev in events:
                    yield ev
                summary = (
                    f"Error: {result['error']}"
                    if "error" in result
                    else (
                        f"Job {result.get('job_id')} is {result.get('status')} "
                        f"({result.get('completed_images', 0)}/{result.get('total_images', 0)} processed)."
                    )
                )
                yield AgentEvent(
                    event_type="assistant_delta",
                    content=summary,
                    session_id=session_id,
                )
                yield AgentEvent(event_type="done", content="done", session_id=session_id)
                return

        if "open" in lower and paths:
            result, events = await self._execute_tool_and_emit(
                "open_in_editor",
                {"path": paths[0]},
                session_id,
            )
            for ev in events:
                yield ev
            msg = result.get("message") or result.get("error") or "Editor command finished."
            yield AgentEvent(event_type="assistant_delta", content=msg, session_id=session_id)
            yield AgentEvent(event_type="done", content="done", session_id=session_id)
            return

        if batch_request:
            result, events = await self._execute_tool_and_emit(
                "retouch_batch",
                {
                    "input_dir": paths[0],
                    "output_dir": paths[1],
                    "preset": preset,
                    "compute_mode": compute_mode,
                    "wait": False,
                },
                session_id,
            )
            for ev in events:
                yield ev
            if "error" in result:
                reply = f"Could not start batch job: {result['error']}"
            else:
                reply = (
                    f"Started batch job {result.get('job_id')} with preset '{preset}' "
                    f"({result.get('total_images', 0)} image(s)) outputting to {result.get('output_dir')}."
                )
            yield AgentEvent(event_type="assistant_delta", content=reply, session_id=session_id)
            yield AgentEvent(event_type="done", content="done", session_id=session_id)
            return

        if edit_context is not None and lower not in {"help", "commands", "?", "帮助"}:
            result, events = await self._execute_tool_and_emit(
                "prepare_edit", {"instruction": prompt}, session_id, edit_context,
            )
            for ev in events:
                yield ev
            if "error" in result:
                reply = f"Could not prepare this edit: {result['error']}"
            else:
                reply = (
                    "Edit proposal: " + "; ".join(result.get("changes", [])) +
                    ". Review the actual preview, then choose Apply to add it to undo history."
                )
            yield AgentEvent(event_type="assistant_delta", content=reply, session_id=session_id)
            yield AgentEvent(event_type="done", content="done", session_id=session_id)
            return

        yield AgentEvent(
            event_type="assistant_delta",
            content=(
                "Offline assistant ready (no LLM API key configured). Try commands like "
                "'list presets', 'inspect <folder>', 'retouch batch <input_dir> <output_dir> "
                "using child_safe', 'job status <job_id>', or 'open <psd_path>'. With a photo "
                "selected, try 'brighten, warm up, smooth skin and slightly blur the background' "
                "or '提亮、暖一点、柔肤，稍微背景虚化'."
            ),
            session_id=session_id,
        )
        yield AgentEvent(event_type="done", content="done", session_id=session_id)

    async def _run_openai_compatible(
        self,
        prompt: str,
        *,
        history: list[dict[str, Any]] | None,
        session_id: str | None,
        edit_context: AgentEditContext | None = None,
    ) -> AsyncIterator[AgentEvent]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": prompt})

        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.is_loopback_vlm:
            headers["Authorization"] = "Bearer local-vlm"
        tools = self.tools.openai_tool_schemas()

        async def _loop(client: httpx.AsyncClient) -> AsyncIterator[AgentEvent]:
            for _ in range(self.max_steps):
                payload = {
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                }
                response = await client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                body = response.json()
                choice = body["choices"][0]["message"]
                messages.append(choice)

                tool_calls = choice.get("tool_calls") or []
                if not tool_calls:
                    content = choice.get("content") or ""
                    if content:
                        yield AgentEvent(
                            event_type="assistant_delta",
                            content=content,
                            session_id=session_id,
                        )
                    yield AgentEvent(event_type="done", content="done", session_id=session_id)
                    return

                for tc in tool_calls:
                    fn = tc["function"]
                    name = fn["name"]
                    raw_args = fn.get("arguments") or "{}"
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    result, events = await self._execute_tool_and_emit(
                        name,
                        parsed_args,
                        session_id,
                        edit_context,
                    )
                    for ev in events:
                        yield ev
                    model_result = result
                    if name == "prepare_edit" and isinstance(result.get("recipe"), dict):
                        model_result = {key: value for key, value in result.items() if key != "recipe"}
                        model_result["recipe"] = (
                            "Validated recipe returned directly to the desktop; no pixel data available."
                        )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(model_result),
                        }
                    )

            yield AgentEvent(
                event_type="error",
                content="Agent exceeded maximum tool-calling steps.",
                session_id=session_id,
            )

        try:
            if self._injected_client is not None:
                async for ev in _loop(self._injected_client):
                    yield ev
            else:
                async with httpx.AsyncClient(timeout=60.0) as client:
                    async for ev in _loop(client):
                        yield ev
        except Exception as exc:
            if self.is_loopback_vlm and not self.api_key:
                async for ev in self._run_offline_fallback(
                    prompt, session_id=session_id, edit_context=edit_context,
                ):
                    yield ev
                return
            yield AgentEvent(
                event_type="error",
                content=f"Agent request failed: {exc}",
                session_id=session_id,
            )
