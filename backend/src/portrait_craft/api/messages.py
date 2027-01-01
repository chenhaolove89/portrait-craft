"""Add localized error fields alongside the legacy FastAPI detail payload."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException
from starlette.requests import HTTPConnection

from portrait_craft.core.messages import accept_language, translate
from portrait_craft.core.security import PathSecurityError

_STATUS_CODES = {
    401: "auth.required",
    403: "auth.forbidden",
    404: "request.not_found",
    409: "request.conflict",
    413: "request.too_large",
    429: "request.rate_limited",
    499: "request.cancelled",
}

# Only these fixed, non-sensitive diagnostics may pass through from a chained exception.
_SAFE_DETAILS = {
    # str(ProjectNotFoundError) historically includes the KeyError quotes.
    "'This local project does not exist.'": "project.not_found",
    "Project name cannot be empty.": "project.invalid",
    "项目已更新，请合并最新记录后重试。": "project.conflict",
    "无法读取当前项目工作区，已保留原存档。请检查 workspace.json。": "project.workspace",
    "原尺寸结果已过期，请重新消除。": "model.result_expired",
    "局部追色依赖照片蒙版，无法导出为全局 LUT。": "preset.local_color",
    "Network, UNC, and device paths are not permitted. Select a local file.": "path.denied",
    "Network, UNC, and device paths are not permitted for color-match references.": "path.denied",
    "Network, UNC, and device paths are not permitted for watermark logos.": "path.denied",
    "Project cover thumbnail not available.": "project.cover_missing",
    "Preview frame expired or not found.": "preview.expired",
    "Chunk upload session not found or expired.": "upload.expired",
}


def _classify(path: str, status: int, detail: str, cause: BaseException | None) -> str:
    if detail in _SAFE_DETAILS:
        return _SAFE_DETAILS[detail]
    if isinstance(cause, PathSecurityError):
        return "path.denied"
    if detail.startswith("Photographer administration requires"):
        return "auth.admin_required"
    if detail.startswith("Commercial edition locks"):
        return "license.restricted"
    if detail.startswith("Missing chunks"):
        return "upload.incomplete"
    if detail.startswith("SHA-256 integrity mismatch"):
        return "upload.integrity"
    if "局部消除" in detail:
        return "model.local_removal"
    if status == 403 and ("仅限本机" in detail or "loopback" in detail):
        return "model.local_only"
    if status in (401, 403, 413, 429, 499):
        return _STATUS_CODES[status]
    if path.startswith("/projects"):
        return {404: "project.not_found", 409: "project.conflict"}.get(status, "project.invalid")
    if path.startswith(("/public/shares/", "/reviews", "/share/")):
        return {404: "review.not_found", 410: "review.expired", 409: "request.conflict"}.get(status, "review.invalid")
    if path.startswith("/remote/upload"):
        return "upload.invalid"
    if path.startswith("/remote/"):
        return "remote.not_found" if status == 404 else "remote.failed"
    if path.startswith("/culling/swap-open-eyes"):
        return "face_swap.save" if detail.startswith("无法保存") else "face_swap.failed"
    if path.startswith("/system/acceleration") and ("mirror" in detail.lower() or "镜像" in detail):
        return "model.mirror"
    if path.startswith(("/system/cloud-compute", "/models/personal/cloud")):
        return "model.cloud"
    if path.startswith(("/models", "/personal", "/system/acceleration")):
        if status == 409:
            return "model.busy"
        if "download" in path or "install" in path:
            return "model.download"
        return "model.unavailable"
    if path.startswith("/presets"):
        return "preset.failed"
    return _STATUS_CODES.get(status, "request.failed" if status >= 500 else "request.invalid")


def message_fields(request: HTTPConnection, code: str, response: Response | None = None) -> dict[str, Any]:
    """Return the same public fields for HTTP results and WebSocket events."""
    locale = accept_language(request.headers.get("accept-language"))
    if response is not None:
        response.headers["Content-Language"] = locale
        response.headers.add_vary_header("Accept-Language")
    return {"code": code, "params": {}, "message": translate(code, locale)}


def cloud_error(request: Request, response: Response) -> dict[str, Any]:
    """Connection probes return HTTP 200, including on provider errors."""
    fields = message_fields(request, "model.cloud", response)
    return {"error": fields["message"], **fields}


def error_response(
    request: Request,
    status: int,
    detail: Any,
    code: str,
    *,
    headers: dict[str, str] | None = None,
    **legacy_fields: Any,
) -> JSONResponse:
    locale = accept_language(request.headers.get("accept-language"))
    response = JSONResponse(
        {"detail": detail, **legacy_fields, "code": code, "params": {}, "message": translate(code, locale)},
        status_code=status,
        headers=headers,
    )
    response.headers["Content-Language"] = locale
    response.headers.add_vary_header("Accept-Language")
    return response


async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    status, detail = exc.status_code, exc.detail
    route = getattr(request.scope.get("route"), "path", request.url.path).removeprefix("/api")
    if status == 409 and isinstance(detail, dict) and "current_image" in detail:
        code = "image.conflict"
    else:
        text = detail if isinstance(detail, str) else ""
        code = _classify(route, status, text, exc.__cause__)
        # Chained exceptions often contain absolute paths, URL credentials or provider bodies.
        # Localize only after classification. The legacy field keeps its original JSON type.
        if isinstance(detail, str) and exc.__cause__ is not None and text not in _SAFE_DETAILS:
            detail = translate(code, "en")
    return error_response(request, status, detail, code, headers=exc.headers)


async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Keep FastAPI's array of location/type/message entries without echoing the submitted
    # payload (which may include images, paths, passwords or pairing tokens).
    errors = [
        {key: value for key, value in error.items() if key not in {"input", "ctx"}}
        for error in exc.errors()
    ]
    code = "model.mirror" if any("download_mirror" in error["loc"] for error in errors) else "request.validation"
    return error_response(request, 422, jsonable_encoder(errors), code)


def register_error_handlers(api: FastAPI) -> None:
    api.add_exception_handler(HTTPException, http_error)
    api.add_exception_handler(RequestValidationError, validation_error)
