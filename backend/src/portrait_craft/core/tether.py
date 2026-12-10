"""Non-destructive hot-folder capture for camera manufacturers' tether software."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from portrait_craft.core.delivery import file_fingerprint
from portrait_craft.core.models import (
    EditRecipe,
    PresetConfig,
    TetherCapture,
    TetherRequest,
    TetherSession,
    TetherSettingsUpdate,
    TetherUpdate,
)
from portrait_craft.core.pipeline import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_RAW_EXTENSIONS,
    RetouchPipeline,
)
from portrait_craft.core.presets import resolve_preset
from portrait_craft.core.security import PathGuard


class TetherNotFoundError(KeyError):
    """Raised when a capture session does not exist."""


@dataclass(slots=True)
class _Candidate:
    size: int
    modified_ns: int
    stable_polls: int = 0
    attempted: bool = False


@dataclass(slots=True)
class _Session:
    snapshot: TetherSession
    live_recipe: EditRecipe | None = None
    task: asyncio.Task[None] | None = None
    subscribers: set[asyncio.Queue[TetherUpdate]] = field(default_factory=set)
    audit_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    stop_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    copies: dict[Path, asyncio.Task[None]] = field(default_factory=dict)


class TetherManager:
    """Wait for stable camera files, decode-check, then copy with hash verification."""

    def __init__(
        self,
        path_guard: PathGuard,
        pipeline: RetouchPipeline,
        *,
        poll_interval: float = 0.4,
        stable_polls: int = 2,
    ) -> None:
        self.path_guard = path_guard
        self.pipeline = pipeline
        self.poll_interval = poll_interval
        self.stable_polls = stable_polls
        self._sessions: dict[str, _Session] = {}
        self._seen: dict[str, set[Path]] = {}
        self._audit_paths: dict[str, Path] = {}

    def list_sessions(self) -> list[TetherSession]:
        return [
            session.snapshot.model_copy(deep=True)
            for session in sorted(
                self._sessions.values(),
                key=lambda item: item.snapshot.created_at,
                reverse=True,
            )
        ]

    def get_session(self, session_id: str) -> TetherSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise TetherNotFoundError(f"Unknown tether session: {session_id}")
        return session.snapshot.model_copy(deep=True)

    async def start_session(self, request: TetherRequest) -> TetherSession:
        watch_dir, session_dir = self.path_guard.ensure_non_destructive_batch(
            request.watch_dir, request.session_dir,
        )
        for existing in self._sessions.values():
            if existing.snapshot.status != "watching":
                continue
            other_watch = Path(existing.snapshot.watch_dir)
            other_session = Path(existing.snapshot.session_dir)
            if session_dir == other_session or session_dir.is_relative_to(other_session):
                raise ValueError("This capture directory already belongs to an active session.")
            if watch_dir == other_watch or watch_dir.is_relative_to(other_watch):
                raise ValueError("This watch directory already belongs to an active session.")
        session_id = uuid4().hex[:12]
        now = datetime.now(UTC)
        resolved_live_preset = (
            request.live_recipe.preset
            if request.live_recipe is not None
            else request.live_preset
        )
        # Validate live recipe/preset upfront so invalid presets fail fast before watching starts.
        if request.auto_grade or resolved_live_preset is not None or request.live_recipe is not None:
            self._resolve_live_preset(request.live_recipe, resolved_live_preset)
        snapshot = TetherSession(
            session_id=session_id,
            status="watching",
            watch_dir=str(watch_dir),
            session_dir=str(session_dir),
            recursive=request.recursive,
            auto_grade=request.auto_grade,
            auto_advance=request.auto_advance,
            live_preset=resolved_live_preset,
            created_at=now,
        )
        session_dir.mkdir(parents=True, exist_ok=True)
        audit = session_dir / "_tether" / f"{session_id}.json"
        audit.parent.mkdir(parents=True, exist_ok=True)
        audit.write_text(json.dumps({
            "schema_version": 1,
            "session": snapshot.model_dump(mode="json"),
            "captures": [],
            "errors": [],
        }, indent=2), encoding="utf-8")
        self._audit_paths[session_id] = audit
        # Existing images are a baseline, not silently imported as new camera captures.
        self._seen[session_id] = set(self._image_paths(snapshot))
        session = _Session(
            snapshot=snapshot,
            live_recipe=request.live_recipe.model_copy(deep=True) if request.live_recipe else None,
        )
        self._sessions[session_id] = session
        session.task = asyncio.create_task(
            self._watch(session_id), name=f"portrait-craft-tether-{session_id}",
        )
        return snapshot.model_copy(deep=True)

    @staticmethod
    def _resolve_live_preset(
        live_recipe: EditRecipe | None,
        live_preset: str | None,
    ) -> PresetConfig:
        if live_recipe is not None:
            return resolve_preset(
                live_recipe.preset,
                live_recipe.strength_overrides,
                adjustments=live_recipe.adjustments,
                face_edits=live_recipe.face_edits,
            )
        return resolve_preset(live_preset or "natural_portrait")

    async def update_settings(
        self,
        session_id: str,
        payload: TetherSettingsUpdate,
    ) -> TetherSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise TetherNotFoundError(f"Unknown tether session: {session_id}")
        next_auto_grade = (
            payload.auto_grade if payload.auto_grade is not None else session.snapshot.auto_grade
        )
        next_auto_advance = (
            payload.auto_advance if payload.auto_advance is not None else session.snapshot.auto_advance
        )
        next_live_recipe = session.live_recipe
        next_live_preset = session.snapshot.live_preset
        if payload.live_recipe is not None:
            next_live_recipe = payload.live_recipe.model_copy(deep=True)
            next_live_preset = next_live_recipe.preset
        elif payload.live_preset is not None:
            next_live_recipe = None
            next_live_preset = payload.live_preset or None
        if next_auto_grade or next_live_preset is not None or next_live_recipe is not None:
            self._resolve_live_preset(next_live_recipe, next_live_preset)

        async with session.audit_lock:
            next_snapshot = session.snapshot.model_copy(
                update={
                    "auto_grade": next_auto_grade,
                    "auto_advance": next_auto_advance,
                    "live_preset": next_live_preset,
                }
            )
            session.live_recipe = next_live_recipe
            await asyncio.to_thread(self._audit, session, None, None, next_snapshot)
            session.snapshot = next_snapshot
        self._emit(session, "session", message="Updated tether live-grade settings.")
        return session.snapshot.model_copy(deep=True)

    async def stop_session(self, session_id: str) -> TetherSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise TetherNotFoundError(f"Unknown tether session: {session_id}")
        async with session.stop_lock:
            if session.snapshot.status == "watching":
                if session.task is not None:
                    session.task.cancel()
                    await asyncio.gather(session.task, return_exceptions=True)
                # Flush accepted copies and publish the final snapshot under the same audit lock.
                if session.copies:
                    await asyncio.gather(*session.copies.values(), return_exceptions=True)
                async with session.audit_lock:
                    session.snapshot.status = "stopped"
                    self._emit(session, "stopped", message="Capture session stopped.")
                    await asyncio.to_thread(self._audit, session, None, None)
            return session.snapshot.model_copy(deep=True)

    async def close(self) -> None:
        await asyncio.gather(*(self.stop_session(key) for key in list(self._sessions)))
        await asyncio.gather(
            *(task for session in self._sessions.values() for task in session.copies.values()),
            return_exceptions=True,
        )

    async def subscribe(self, session_id: str) -> AsyncIterator[TetherUpdate]:
        session = self._sessions.get(session_id)
        if session is None:
            raise TetherNotFoundError(f"Unknown tether session: {session_id}")
        queue: asyncio.Queue[TetherUpdate] = asyncio.Queue()
        session.subscribers.add(queue)
        try:
            yield TetherUpdate(event_type="session", session=self.get_session(session_id))
            if session.snapshot.status != "watching":
                return
            while True:
                update = await queue.get()
                yield update
                if update.event_type == "stopped":
                    return
        finally:
            session.subscribers.discard(queue)

    def _image_paths(self, session: TetherSession) -> list[Path]:
        root = Path(session.watch_dir)
        iterator = root.rglob("*") if session.recursive else root.iterdir()
        return [
            path for path in iterator
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]

    def _emit(
        self,
        session: _Session,
        event_type: Literal["session", "capture", "error", "stopped"],
        *,
        capture: TetherCapture | None = None,
        message: str = "",
    ) -> None:
        update = TetherUpdate(
            event_type=event_type,
            session=session.snapshot.model_copy(deep=True),
            capture=capture,
            message=message,
        )
        for queue in list(session.subscribers):
            queue.put_nowait(update)

    def _audit(
        self,
        session: _Session,
        capture: TetherCapture | None,
        error: str | None,
        snapshot: TetherSession | None = None,
    ) -> None:
        path = self._audit_paths[session.snapshot.session_id]
        document = json.loads(path.read_text(encoding="utf-8"))
        document["session"] = (snapshot or session.snapshot).model_dump(mode="json")
        if capture is not None:
            document["captures"].append(capture.model_dump(mode="json"))
        if error is not None:
            document["errors"].append({"time": datetime.now(UTC).isoformat(), "message": error})
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(document, indent=2), encoding="utf-8")
        temporary.replace(path)

    async def _watch(self, session_id: str) -> None:
        candidates: dict[Path, _Candidate] = {}
        try:
            while True:
                session = self._sessions[session_id]
                paths = set(await asyncio.to_thread(self._image_paths, session.snapshot))
                current = {path for path in paths if path not in self._seen[session_id]}
                for path in set(candidates) - current:
                    del candidates[path]
                for path in sorted(current):
                    if path in session.copies:
                        continue
                    try:
                        stat = path.stat()
                    except OSError:
                        candidates.pop(path, None)
                        continue
                    candidate = candidates.get(path)
                    if candidate is None or (candidate.size, candidate.modified_ns) != (
                        stat.st_size, stat.st_mtime_ns,
                    ):
                        candidates[path] = _Candidate(stat.st_size, stat.st_mtime_ns)
                    elif not candidate.attempted:
                        candidate.stable_polls += 1
                        if candidate.stable_polls >= self.stable_polls:
                            # A failed version can be retried after the camera changes the file.
                            candidate.attempted = True
                            copy = asyncio.create_task(self._import(session_id, path))
                            session.copies[path] = copy
                            copy.add_done_callback(
                                lambda _, key=path, copies=session.copies: copies.pop(key, None),
                            )
                await asyncio.sleep(self.poll_interval)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            session = self._sessions[session_id]
            async with session.audit_lock:
                next_snapshot = session.snapshot.model_copy(
                    update={"status": "error", "last_error": str(exc)},
                )
                await asyncio.to_thread(self._audit, session, None, str(exc), next_snapshot)
                session.snapshot = next_snapshot
            self._emit(session, "error", message=str(exc))

    async def _import(self, session_id: str, source: Path) -> None:
        session = self._sessions[session_id]
        try:
            validated = self.path_guard.validate_read_path(
                source, must_exist=True, expect_dir=False,
            )
            # Decode RAW/raster before accepting a capture; never copy a corrupt camera file.
            await self.pipeline.source_preview(validated, 64)
            capture_id = uuid4().hex[:12]
            target = Path(session.snapshot.session_dir) / f"{capture_id}_{validated.name}"
            self.path_guard.assert_target_not_source(target, [validated])
            if target.exists():
                raise FileExistsError(f"Capture destination already exists: {target}")

            def copy() -> str:
                digest = hashlib.sha256()
                with validated.open("rb") as reader, target.open("xb") as writer:
                    while chunk := reader.read(1024 * 1024):
                        digest.update(chunk)
                        writer.write(chunk)
                return digest.hexdigest()

            source_digest = await asyncio.to_thread(copy)
            size, destination_digest = await file_fingerprint(target)
            source_size, current_source_digest = await file_fingerprint(validated)
            if (
                source_digest != destination_digest
                or current_source_digest != destination_digest
                or size != source_size
            ):
                target.unlink(missing_ok=True)
                raise OSError("Imported capture hash does not match its source.")
            auto_graded = False
            grade_preset_name: str | None = None
            preview_warmed = False
            if session.snapshot.auto_grade:
                try:
                    live_preset_cfg = self._resolve_live_preset(
                        session.live_recipe,
                        session.snapshot.live_preset,
                    )
                    # Warm first-frame Stage-1 fit decode + face analysis + graded cache
                    # before broadcasting the capture so the canvas displays it instantly.
                    await self.pipeline.render_preview_details(str(target), live_preset_cfg)
                    auto_graded = True
                    grade_preset_name = live_preset_cfg.name
                    preview_warmed = True
                except Exception:
                    auto_graded = False
                    preview_warmed = False
            else:
                try:
                    warm_info = await self.pipeline.prefetch_preview(str(target))
                    preview_warmed = bool(warm_info.get("warmed"))
                except Exception:
                    preview_warmed = False

            capture = TetherCapture(
                capture_id=capture_id,
                filename=validated.name,
                source_path=str(validated),
                imported_path=str(target),
                size_bytes=size,
                sha256=source_digest,
                is_raw=validated.suffix.lower() in SUPPORTED_RAW_EXTENSIONS,
                captured_at=datetime.now(UTC),
                auto_graded=auto_graded,
                grade_preset=grade_preset_name,
                preview_warmed=preview_warmed,
            )
            # Persist the audit file before advancing the visible session counters.
            async with session.audit_lock:
                next_snapshot = session.snapshot.model_copy(
                    update={"captured_count": session.snapshot.captured_count + 1},
                )
                await asyncio.to_thread(self._audit, session, capture, None, next_snapshot)
                session.snapshot = next_snapshot
            self._seen[session_id].add(source)
            self._emit(session, "capture", capture=capture, message=f"Captured {validated.name}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error_message = f"{source.name}: {exc}"
            async with session.audit_lock:
                next_snapshot = session.snapshot.model_copy(
                    update={
                        "failed_count": session.snapshot.failed_count + 1,
                        "last_error": error_message,
                    },
                )
                await asyncio.to_thread(self._audit, session, None, str(exc), next_snapshot)
                session.snapshot = next_snapshot
            self._emit(session, "error", message=error_message)
