"""Fábrica principal de la aplicación FastAPI (Fase 6)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.context import AppServices
from app.api.routes import calibration, installations, sessions, sources, streams, ws
from app.api.schemas import HealthResponseDTO
from app.config.logging_config import setup_logging
from app.geometry.versioning import verify_canonical_integrity
from app.services.calibration_service import CalibrationService
from app.services.persistence import PROJECT_ROOT, AppPersistence
from app.services.session_runner import SessionManager, WebSocketHub

logger = logging.getLogger(__name__)

_MANIFEST_PATH = PROJECT_ROOT / "outputs" / "stage2_semiauto_geometry" / "backups" / "baseline_157_manifest.json"
_MODEL_PATH = PROJECT_ROOT / "models" / "yolo11s.pt"
_FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


def create_app(state_dir: Path | None = None) -> FastAPI:
    """Construye una instancia aislada y lista para producción/pruebas de FastAPI."""
    persistence = AppPersistence(state_dir=state_dir)
    ws_hub = WebSocketHub()
    calibration_svc = CalibrationService(persistence)
    session_mgr = SessionManager(
        persistence=persistence,
        ws_hub=ws_hub,
        model_path=str(_MODEL_PATH),
    )
    services = AppServices(
        persistence=persistence,
        calibration=calibration_svc,
        ws_hub=ws_hub,
        sessions=session_mgr,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ws_hub.set_event_loop(asyncio.get_running_loop())
        logger.info("Servidor FastAPI iniciado | state_dir=%s", persistence.state_dir)
        try:
            yield
        finally:
            logger.info("Cerrando sesiones activas de detección...")
            session_mgr.shutdown_all()

    app = FastAPI(
        title="Monitor Inteligente de Parqueaderos — API",
        version="6.0.0",
        lifespan=lifespan,
    )
    app.state.services = services

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponseDTO, tags=["health"])
    def health_check(request: Request) -> HealthResponseDTO:
        svc: AppServices = request.app.state.services
        cuda_ok = False
        device_label = "CPU"
        try:
            import torch

            if torch.cuda.is_available():
                cuda_ok = True
                device_label = torch.cuda.get_device_name(0)
        except Exception:
            pass

        integrity_ok = False
        files_checked = 0
        spaces_count = 0
        zones_count = 0
        if _MANIFEST_PATH.is_file():
            try:
                res = verify_canonical_integrity(_MANIFEST_PATH)
                integrity_ok = res.is_intact
                files_checked = res.checked_files
                spaces_count = res.total_spaces
                zones_count = res.total_zones
            except Exception:
                integrity_ok = False

        return HealthResponseDTO(
            cuda_available=cuda_ok,
            device_label=device_label,
            yolo_model_present=_MODEL_PATH.is_file(),
            yolo_model_path="models/yolo11s.pt",
            canonical_integrity_ok=integrity_ok,
            canonical_files_checked=files_checked,
            canonical_spaces_count=spaces_count,
            canonical_zones_count=zones_count,
            active_sessions_count=svc.sessions.active_count(),
        )

    app.include_router(installations.router)
    app.include_router(sources.router)
    app.include_router(calibration.router)
    app.include_router(sessions.router)
    app.include_router(streams.router)
    app.include_router(ws.router)

    # Servir el build de producción del frontend React si existe.
    if _FRONTEND_DIST.is_dir():
        assets_dir = _FRONTEND_DIST / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Endpoint API no encontrado.")
            candidate = (_FRONTEND_DIST / full_path).resolve()
            if (
                full_path
                and str(candidate).startswith(str(_FRONTEND_DIST.resolve()))
                and candidate.is_file()
            ):
                return FileResponse(str(candidate))
            return FileResponse(str(_FRONTEND_DIST / "index.html"))

    return app


setup_logging("INFO")
app = create_app()
