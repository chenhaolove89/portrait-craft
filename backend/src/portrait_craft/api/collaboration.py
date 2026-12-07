"""Bearer-authenticated collaboration routes, separate from desktop administrator access."""

from __future__ import annotations

import asyncio
import contextlib
import secrets
import tempfile
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import BinaryIO, Literal
from urllib.parse import quote

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from portrait_craft.core.collaboration import (
    AuthenticationError,
    CollaborationConflictError,
    CollaborationError,
    CollaborationNotFoundError,
    CollaborationPermissionError,
    CollaborationStore,
    ImageConflictError,
    LoginRateLimitError,
)
from portrait_craft.core.collaboration_models import (
    AccountRequest,
    CollaborationIdentity,
    CollaborationSession,
    CollaborationStatus,
    CollaborationUser,
    LoginRequest,
    MemberRequest,
    MemberUpdateRequest,
    OriginalStorageStatus,
    OriginalUploadReceipt,
    ProjectCreateRequest,
    ProjectEvent,
    ProjectEventPage,
    SharedImageUpdate,
    SharedProjectDetail,
    SharedProjectSummary,
)
from portrait_craft.core.original_storage import OriginalStorageError, OriginalTooLargeError
from portrait_craft.core.security import is_loopback_host


class SocketMessage(BaseModel):
    type: str = Field(min_length=1, max_length=32)


class SocketAuthenticate(BaseModel):
    type: Literal["authenticate"] = "authenticate"
    token: str = Field(min_length=20, max_length=256, repr=False)
    after: int = Field(default=0, ge=0)


@dataclass
class ProjectSubscription:
    token: str = field(repr=False)
    after: int
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def register_collaboration_routes(
    api: FastAPI,
    store: CollaborationStore | None,
    *,
    bootstrap_token: str | None = None,
) -> None:
    """Register account authentication, with optional protected proxy bootstrap."""

    connections: dict[str, dict[WebSocket, ProjectSubscription]] = {}

    def forget(project_id: str, socket: WebSocket) -> None:
        members = connections.get(project_id)
        if members is not None:
            members.pop(socket, None)
            if not members:
                connections.pop(project_id, None)

    async def send(socket: WebSocket, project_id: str, message: dict) -> None:
        subscription = connections.get(project_id, {}).get(socket)
        if subscription is None:
            return
        try:
            async with subscription.lock:
                if socket in connections.get(project_id, {}):
                    await socket.send_json(message)
        except (RuntimeError, OSError, WebSocketDisconnect):
            forget(project_id, socket)

    async def sync_events(socket: WebSocket, project_id: str, *, initial: bool = False) -> None:
        subscription = connections.get(project_id, {}).get(socket)
        if subscription is None:
            return
        async with subscription.lock:
            if socket not in connections.get(project_id, {}):
                return
            try:
                # Reading through the durable stream rechecks project access and
                # preserves revision order even when concurrent writes finish out of order.
                page = await asyncio.to_thread(
                    enabled().events, subscription.token, project_id,
                    after=subscription.after, limit=500,
                )
                for event in page.events:
                    await socket.send_json({
                        "type": "project.event", "event": event.model_dump(mode="json"),
                    })
                    subscription.after = event.revision
                if initial or page.has_more:
                    await socket.send_json({
                        "type": "ready", "project_id": project_id, "revision": page.revision,
                        "resync_required": page.has_more,
                    })
            except (AuthenticationError, CollaborationPermissionError, CollaborationNotFoundError) as exc:
                forget(project_id, socket)
                with contextlib.suppress(RuntimeError, OSError, WebSocketDisconnect):
                    await socket.send_json({
                        "type": "error", "code": "authorization_expired", "message": str(exc),
                    })
                    await socket.close(code=1008)
            except (RuntimeError, OSError, WebSocketDisconnect):
                forget(project_id, socket)

    async def publish(project_id: str) -> None:
        await asyncio.gather(*(
            sync_events(socket, project_id) for socket in list(connections.get(project_id, {}))
        ))

    def enabled() -> CollaborationStore:
        if store is None:
            raise HTTPException(
                status_code=503,
                detail="Collaboration is disabled. Start the server with --collaboration-db.",
            )
        return store

    def token(request: Request) -> str:
        scheme, separator, value = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not separator or not value.strip():
            raise HTTPException(
                status_code=401, detail="Use an Authorization: Bearer session token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return value.strip()

    @contextlib.contextmanager
    def errors():
        try:
            yield
        except AuthenticationError as exc:
            raise HTTPException(
                status_code=401, detail=str(exc), headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        except CollaborationPermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except CollaborationNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ImageConflictError as exc:
            raise HTTPException(status_code=409, detail={
                "message": str(exc), "current_image": exc.current.model_dump(mode="json"),
                "project_revision": exc.project_revision,
            }) from exc
        except CollaborationConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except LoginRateLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc), headers={"Retry-After": "60"}) from exc
        except OriginalTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except (OriginalStorageError, OSError) as exc:
            raise HTTPException(status_code=502, detail="Original object storage is unavailable.") from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.get("/collaboration/status", response_model=CollaborationStatus)
    async def status() -> CollaborationStatus:
        if store is None:
            return CollaborationStatus(enabled=False, needs_bootstrap=False)
        return await asyncio.to_thread(store.status)

    @api.post("/collaboration/bootstrap", response_model=CollaborationSession, status_code=201)
    async def bootstrap(payload: AccountRequest, request: Request) -> CollaborationSession:
        enabled()
        host = request.client.host if request.client else ""
        loopback = is_loopback_host(host)
        supplied = request.headers.get("X-Review-Admin-Token", "")
        protected = bootstrap_token is not None
        authorized = (
            bool(bootstrap_token) and secrets.compare_digest(supplied, bootstrap_token)
        ) if protected else loopback
        if not authorized:
            detail = (
                "Initial administrator setup requires the configured X-Review-Admin-Token."
                if protected else
                "Create the initial administrator on this server's loopback interface first."
            )
            raise HTTPException(status_code=403, detail=detail)
        with errors():
            return await asyncio.to_thread(enabled().bootstrap, payload)

    @api.post("/collaboration/session", response_model=CollaborationSession)
    async def login(payload: LoginRequest, request: Request) -> CollaborationSession:
        client = request.client.host if request.client else ""
        with errors():
            return await asyncio.to_thread(
                enabled().login, payload.username, payload.password, client=client,
            )

    @api.get("/collaboration/me", response_model=CollaborationIdentity)
    async def me(request: Request) -> CollaborationIdentity:
        with errors():
            return await asyncio.to_thread(enabled().me, token(request))

    @api.delete("/collaboration/session", status_code=204)
    async def logout(request: Request) -> Response:
        with errors():
            await asyncio.to_thread(enabled().logout, token(request))
        return Response(status_code=204)

    @api.post("/collaboration/users", response_model=CollaborationUser, status_code=201)
    async def create_user(payload: AccountRequest, request: Request) -> CollaborationUser:
        with errors():
            return await asyncio.to_thread(enabled().create_user, token(request), payload)

    @api.get("/collaboration/users", response_model=list[CollaborationUser])
    async def list_users(request: Request) -> list[CollaborationUser]:
        with errors():
            return await asyncio.to_thread(enabled().list_users, token(request))

    @api.post("/collaboration/projects", response_model=SharedProjectDetail, status_code=201)
    async def create_project(
        payload: ProjectCreateRequest, request: Request,
    ) -> SharedProjectDetail:
        with errors():
            return await asyncio.to_thread(enabled().create_project, token(request), payload)

    @api.get("/collaboration/projects", response_model=list[SharedProjectSummary])
    async def list_projects(request: Request) -> list[SharedProjectSummary]:
        with errors():
            return await asyncio.to_thread(enabled().list_projects, token(request))

    @api.get("/collaboration/projects/{project_id}", response_model=SharedProjectDetail)
    async def get_project(project_id: str, request: Request) -> SharedProjectDetail:
        with errors():
            return await asyncio.to_thread(enabled().project, token(request), project_id)

    @api.post("/collaboration/projects/{project_id}/members", response_model=SharedProjectDetail)
    async def add_member(
        project_id: str, payload: MemberRequest, request: Request,
    ) -> SharedProjectDetail:
        with errors():
            project = await asyncio.to_thread(enabled().add_member, token(request), project_id, payload)
        await publish(project_id)
        return project

    @api.patch("/collaboration/projects/{project_id}/members/{user_id}", response_model=SharedProjectDetail)
    async def update_member(
        project_id: str, user_id: str, payload: MemberUpdateRequest, request: Request,
    ) -> SharedProjectDetail:
        with errors():
            project = await asyncio.to_thread(
                enabled().update_member, token(request), project_id, user_id, payload,
            )
        await publish(project_id)
        return project

    @api.delete("/collaboration/projects/{project_id}/members/{user_id}", response_model=SharedProjectDetail)
    async def remove_member(project_id: str, user_id: str, request: Request) -> SharedProjectDetail:
        with errors():
            project = await asyncio.to_thread(enabled().remove_member, token(request), project_id, user_id)
        await publish(project_id)
        return project

    @api.get("/collaboration/originals/status", response_model=OriginalStorageStatus)
    async def original_status() -> OriginalStorageStatus:
        if store is None:
            return OriginalStorageStatus(enabled=False)
        return await asyncio.to_thread(store.original_status)

    @api.put(
        "/collaboration/projects/{project_id}/images/{image_id}/original",
        response_model=OriginalUploadReceipt,
    )
    async def upload_original(
        project_id: str, image_id: str, request: Request,
        filename: str = Query(min_length=1, max_length=255),
        match_existing: bool = False,
    ) -> OriginalUploadReceipt:
        service = enabled()
        with errors():
            await asyncio.to_thread(
                service.authorize_original_upload, token(request), project_id, image_id,
            )
            declared = request.headers.get("Content-Length")
            if declared is not None and (
                not declared.isdecimal() or int(declared) > service.max_original_bytes
            ):
                raise OriginalTooLargeError(
                    f"Original bytes exceed the {service.max_original_bytes}-byte upload limit.",
                )
            with tempfile.TemporaryFile() as temporary:
                remaining = service.max_original_bytes
                async for chunk in request.stream():
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise OriginalTooLargeError(
                            f"Original bytes exceed the {service.max_original_bytes}-byte upload limit.",
                        )
                    await asyncio.to_thread(temporary.write, chunk)
                await asyncio.to_thread(temporary.seek, 0)
                receipt, event = await asyncio.to_thread(
                    service.upload_original,
                    token(request), project_id, image_id, filename, temporary,
                    match_existing=match_existing,
                )
        if event is not None:
            await publish(project_id)
        return receipt

    @api.get("/collaboration/projects/{project_id}/images/{image_id}/original")
    async def download_original(project_id: str, image_id: str, request: Request) -> StreamingResponse:
        with errors():
            original = await asyncio.to_thread(
                enabled().download_original, token(request), project_id, image_id,
            )

        async def chunks(stream: BinaryIO) -> AsyncIterator[bytes]:
            try:
                while chunk := await asyncio.to_thread(stream.read, 1024 * 1024):
                    yield chunk
            finally:
                await asyncio.to_thread(stream.close)

        return StreamingResponse(
            chunks(original.stream), media_type="application/octet-stream",
            headers={
                "Content-Length": str(original.size),
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(original.filename, safe='')}",
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
                "ETag": f'"{original.sha256}"',
            },
        )

    @api.put("/collaboration/projects/{project_id}/images/{image_id}", response_model=ProjectEvent)
    async def save_image(
        project_id: str, image_id: str, payload: SharedImageUpdate, request: Request,
    ) -> ProjectEvent:
        with errors():
            event = await asyncio.to_thread(
                enabled().save_image, token(request), project_id, image_id, payload,
            )
        await publish(project_id)
        return event

    @api.get("/collaboration/projects/{project_id}/events", response_model=ProjectEventPage)
    async def project_events(
        project_id: str, request: Request,
        after: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> ProjectEventPage:
        with errors():
            return await asyncio.to_thread(
                enabled().events, token(request), project_id, after=after, limit=limit,
            )

    @api.websocket("/collaboration/ws/projects/{project_id}")
    async def project_socket(socket: WebSocket, project_id: str) -> None:
        if store is None:
            await socket.close(code=1013)
            return
        await socket.accept()
        try:
            raw = await asyncio.wait_for(socket.receive_text(), timeout=10)
            if len(raw) > 2048:
                raise ValueError("Authentication message is too large.")
            authentication = SocketAuthenticate.model_validate_json(raw)
            project = await asyncio.to_thread(store.project, authentication.token, project_id)
            if authentication.after > project.revision:
                raise ValueError("The requested event offset is ahead of the project.")
        except WebSocketDisconnect:
            return
        except (TimeoutError, ValueError, CollaborationError) as exc:
            message = str(exc) if isinstance(exc, CollaborationError) else "Valid socket authentication is required."
            with contextlib.suppress(RuntimeError, OSError):
                await socket.send_json({"type": "error", "code": "authentication_failed", "message": message})
                await socket.close(code=1008)
            return

        connections.setdefault(project_id, {})[socket] = ProjectSubscription(
            authentication.token, authentication.after,
        )
        try:
            await sync_events(socket, project_id, initial=True)
            while socket in connections.get(project_id, {}):
                try:
                    message = await asyncio.wait_for(socket.receive_text(), timeout=30)
                except TimeoutError:
                    await sync_events(socket, project_id)
                    continue
                if len(message) > 2048:
                    await send(socket, project_id, {"type": "error", "code": "message_too_large"})
                    continue
                try:
                    message_type = SocketMessage.model_validate_json(message).type
                except ValueError:
                    await send(socket, project_id, {"type": "error", "code": "invalid_message"})
                    continue
                if message_type == "ping":
                    await sync_events(socket, project_id)
                    await send(socket, project_id, {"type": "pong"})
                else:
                    await send(socket, project_id, {"type": "error", "code": "unsupported_message"})
        except WebSocketDisconnect:
            pass
        finally:
            forget(project_id, socket)
            with contextlib.suppress(RuntimeError, OSError):
                await socket.close()
