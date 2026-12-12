"""FastAPI routes for opt-in telemetry preferences & Oracle dataset flywheel queue management."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from portrait_craft.core.telemetry import (
    TelemetryConfigUpdate,
    TelemetryConnectionTestRequest,
    TelemetryConnectionTestResponse,
    TelemetryService,
    TelemetryStatusResponse,
)


def register_telemetry_routes(api: FastAPI, telemetry: TelemetryService) -> None:
    """Mount `/api/settings/telemetry` management endpoints onto the FastAPI app."""

    @api.get("/api/settings/telemetry", response_model=TelemetryStatusResponse)
    async def get_telemetry_settings() -> TelemetryStatusResponse:
        return telemetry.get_status()

    @api.put("/api/settings/telemetry", response_model=TelemetryStatusResponse)
    async def update_telemetry_settings(payload: TelemetryConfigUpdate) -> TelemetryStatusResponse:
        try:
            return telemetry.update_config(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/settings/telemetry/test", response_model=TelemetryConnectionTestResponse)
    async def test_telemetry_server(
        payload: TelemetryConnectionTestRequest,
    ) -> TelemetryConnectionTestResponse:
        try:
            return await telemetry.test_connection(
                endpoint_url=payload.endpoint_url,
                api_key=payload.api_key,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.post("/api/settings/telemetry/flush")
    async def flush_telemetry_queue() -> dict[str, Any]:
        try:
            return await telemetry.flush_queue()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @api.delete("/api/settings/telemetry/queue", response_model=TelemetryStatusResponse)
    async def clear_telemetry_queue() -> TelemetryStatusResponse:
        return telemetry.clear_queue()
