"""Endpoint WebSocket en tiempo real para actualizaciones de ocupación."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.schemas import WebSocketEnvelopeDTO
from app.common.exceptions import ParkingVisionError
from app.services.persistence import utc_now_iso

router = APIRouter(tags=["websocket"])


@router.websocket("/api/ws/installations/{installation_id}")
async def installation_occupancy_ws(websocket: WebSocket, installation_id: str) -> None:
    svc = websocket.app.state.services
    try:
        svc.persistence.get_installation(installation_id)
    except ParkingVisionError:
        await websocket.close(code=4004, reason="Instalación no encontrada")
        return

    await websocket.accept()
    await svc.ws_hub.register(installation_id, websocket)
    try:
        worker = svc.sessions.get_worker(installation_id)
        initial = WebSocketEnvelopeDTO(
            event="initial_state",
            timestamp=utc_now_iso(),
            payload=worker.get_state_dto().model_dump(),
        )
        await websocket.send_text(initial.model_dump_json())

        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() in ("ping", '{"type":"ping"}'):
                pong = WebSocketEnvelopeDTO(
                    event="pong",
                    timestamp=utc_now_iso(),
                    payload={"installation_id": installation_id},
                )
                await websocket.send_text(pong.model_dump_json())
    except WebSocketDisconnect:
        pass
    finally:
        svc.ws_hub.unregister(installation_id, websocket)
