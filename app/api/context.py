"""Contenedor de servicios compartidos inyectados en ``app.state``."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from app.services.calibration_service import CalibrationService
from app.services.persistence import AppPersistence
from app.services.session_runner import SessionManager, WebSocketHub


@dataclass
class AppServices:
    persistence: AppPersistence
    calibration: CalibrationService
    ws_hub: WebSocketHub
    sessions: SessionManager


def get_services(request: Request) -> AppServices:
    return request.app.state.services
