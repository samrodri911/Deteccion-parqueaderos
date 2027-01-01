"""Persistencia local SQLite y gestión segura de directorios de estado (Fase 6).

Almacena instalaciones, fuentes registradas y rutas de geometría en
``data/app_state/`` (configurable vía ``PARKING_APP_STATE_DIR``) sin modificar
jamás los YAML canónicos de ``data/configurations/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any
import uuid

import yaml

from app.api.schemas import (
    CameraSourceDTO,
    DemoCatalogItemDTO,
    InstallationDTO,
)
from app.common.enums import SourceType
from app.common.exceptions import ParkingVisionError
from app.config.logging_config import sanitize_source
from app.geometry.geometry_manager import load_camera_geometry

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"
DEFAULT_VIDEOS_DIR = PROJECT_ROOT / "videos parking" / "videos parking"
DRAFTS_DIR_HINT = PROJECT_ROOT / "outputs" / "stage4_ux_redesign" / "drafts"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_default_state_dir() -> Path:
    env_dir = os.environ.get("PARKING_APP_STATE_DIR")
    if env_dir and env_dir.strip():
        return Path(env_dir).expanduser().resolve()
    return (PROJECT_ROOT / "data" / "app_state").resolve()


def resolve_runtime_source(raw_source: str, source_type: SourceType) -> str | int:
    """Resuelve referencias ``env:VAR_NAME`` e índices de webcam justo al abrir."""
    if source_type == SourceType.WEBCAM:
        if raw_source.strip().isdigit():
            return int(raw_source.strip())
        return raw_source.strip()

    if raw_source.startswith("env:"):
        var_name = raw_source[4:].strip()
        val = os.environ.get(var_name)
        if not val:
            raise ParkingVisionError(
                f"La variable de entorno '{var_name}' no está definida para abrir la cámara."
            )
        return val
    return raw_source


def has_embedded_credentials(raw_source: str) -> bool:
    if raw_source.startswith("env:"):
        return True
    lower = raw_source.lower()
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return "@" in raw_source.split("/", 3)[2] if len(raw_source.split("/", 3)) > 2 else False
    return False


def safe_display_source(raw_source: str, source_type: SourceType) -> str:
    if raw_source.startswith("env:"):
        return f"Variable segura ({raw_source})"
    if source_type == SourceType.WEBCAM and raw_source.strip().isdigit():
        return f"Webcam #{raw_source.strip()}"
    if source_type == SourceType.VIDEO_FILE:
        try:
            p = Path(raw_source).resolve()
            if str(p).startswith(str(PROJECT_ROOT.resolve())):
                return str(p.relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
            return p.name
        except OSError:
            return Path(raw_source).name
    return sanitize_source(raw_source)


@dataclass(frozen=True)
class CameraRecord:
    camera_id: str
    installation_id: str
    name: str
    source_type: SourceType
    raw_source: str
    geometry_yaml_path: str | None
    preview_path: str | None
    width: int | None
    height: int | None
    fps: float | None
    frame_count: int | None
    duration_seconds: float | None
    status_hint: str
    last_error: str | None
    created_at: str
    updated_at: str

    def resolved_source(self) -> str | int:
        return resolve_runtime_source(self.raw_source, self.source_type)


class AppPersistence:
    """Repositorio SQLite thread-safe para la aplicación web."""

    def __init__(self, state_dir: Path | None = None) -> None:
        self.state_dir = (state_dir or get_default_state_dir()).resolve()
        self.geometries_dir = self.state_dir / "geometries"
        self.previews_dir = self.state_dir / "previews"
        self.uploads_dir = self.state_dir / "uploads"
        self.db_path = self.state_dir / "parking_app.db"
        self._lock = threading.RLock()

        for d in (self.state_dir, self.geometries_dir, self.previews_dir, self.uploads_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS installations (
                    installation_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS camera_sources (
                    camera_id TEXT PRIMARY KEY,
                    installation_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    raw_source TEXT NOT NULL,
                    geometry_yaml_path TEXT,
                    preview_path TEXT,
                    width INTEGER,
                    height INTEGER,
                    fps REAL,
                    frame_count INTEGER,
                    duration_seconds REAL,
                    status_hint TEXT NOT NULL DEFAULT 'available',
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (installation_id) REFERENCES installations(installation_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS session_runs (
                    run_id TEXT PRIMARY KEY,
                    installation_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    frame_step INTEGER NOT NULL DEFAULT 5,
                    loop_video INTEGER NOT NULL DEFAULT 1,
                    started_at TEXT NOT NULL,
                    stopped_at TEXT,
                    FOREIGN KEY (installation_id) REFERENCES installations(installation_id) ON DELETE CASCADE
                );
                """
            )

    # ------------------------------------------------------------------
    # Instalaciones
    # ------------------------------------------------------------------
    def _inspect_geometry_summary(self, yaml_path: str | None) -> tuple[bool, int]:
        if not yaml_path:
            return False, 0
        p = Path(yaml_path)
        if not p.is_file():
            return False, 0
        try:
            geom = load_camera_geometry(p)
            has_cal = geom.calibration is not None and geom.calibration.is_valid
            return has_cal, len(geom.spaces)
        except Exception:
            return False, 0

    def _row_to_camera_record(self, row: sqlite3.Row) -> CameraRecord:
        return CameraRecord(
            camera_id=str(row["camera_id"]),
            installation_id=str(row["installation_id"]),
            name=str(row["name"]),
            source_type=SourceType(str(row["source_type"])),
            raw_source=str(row["raw_source"]),
            geometry_yaml_path=str(row["geometry_yaml_path"]) if row["geometry_yaml_path"] else None,
            preview_path=str(row["preview_path"]) if row["preview_path"] else None,
            width=int(row["width"]) if row["width"] is not None else None,
            height=int(row["height"]) if row["height"] is not None else None,
            fps=float(row["fps"]) if row["fps"] is not None else None,
            frame_count=int(row["frame_count"]) if row["frame_count"] is not None else None,
            duration_seconds=float(row["duration_seconds"]) if row["duration_seconds"] is not None else None,
            status_hint=str(row["status_hint"]),
            last_error=str(row["last_error"]) if row["last_error"] else None,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def to_camera_dto(
        self,
        rec: CameraRecord,
        *,
        is_running: bool = False,
        runtime_error: str | None = None,
    ) -> CameraSourceDTO:
        has_cal, sp_count = self._inspect_geometry_summary(rec.geometry_yaml_path)
        err = runtime_error or rec.last_error
        if is_running:
            op_status = "running"
        elif err and rec.status_hint in ("error", "disconnected"):
            op_status = rec.status_hint  # type: ignore[assignment]
        elif rec.status_hint == "disconnected":
            op_status = "disconnected"
        elif rec.geometry_yaml_path and not has_cal:
            op_status = "calibration_invalid"
        elif has_cal and sp_count > 0:
            op_status = "configured"
        elif rec.width is not None:
            op_status = "calibration_pending"
        else:
            op_status = "unconfigured"

        return CameraSourceDTO(
            camera_id=rec.camera_id,
            installation_id=rec.installation_id,
            name=rec.name,
            source_type=rec.source_type.value,  # type: ignore[arg-type]
            display_source=safe_display_source(rec.raw_source, rec.source_type),
            has_credentials=has_embedded_credentials(rec.raw_source),
            operational_status=op_status,  # type: ignore[arg-type]
            width=rec.width,
            height=rec.height,
            fps=round(rec.fps, 2) if rec.fps is not None else None,
            frame_count=rec.frame_count,
            duration_seconds=round(rec.duration_seconds, 2) if rec.duration_seconds is not None else None,
            has_valid_calibration=has_cal,
            configured_spaces_count=sp_count,
            geometry_yaml_path=rec.geometry_yaml_path,
            preview_url=f"/api/sources/{rec.camera_id}/preview.jpg",
            last_error=err,
            created_at=rec.created_at,
            updated_at=rec.updated_at,
        )

    def create_installation(self, name: str, description: str = "") -> InstallationDTO:
        inst_id = f"inst_{uuid.uuid4().hex[:8]}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO installations (installation_id, name, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (inst_id, name.strip(), description.strip(), now, now),
            )
        return self.get_installation(inst_id, session_status="stopped")

    def list_installations(self, session_status_map: dict[str, str] | None = None) -> list[InstallationDTO]:
        status_map = session_status_map or {}
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM installations ORDER BY updated_at DESC, created_at DESC"
            ).fetchall()
        result: list[InstallationDTO] = []
        for r in rows:
            iid = str(r["installation_id"])
            cams = self.list_cameras(iid)
            configured_cams = 0
            total_spaces = 0
            for c in cams:
                has_cal, sp_count = self._inspect_geometry_summary(c.geometry_yaml_path)
                if has_cal and sp_count > 0:
                    configured_cams += 1
                    total_spaces += sp_count
            result.append(
                InstallationDTO(
                    installation_id=iid,
                    name=str(r["name"]),
                    description=str(r["description"]),
                    camera_count=len(cams),
                    configured_camera_count=configured_cams,
                    configured_space_count=total_spaces,
                    session_status=status_map.get(iid, "stopped"),
                    created_at=str(r["created_at"]),
                    updated_at=str(r["updated_at"]),
                )
            )
        return result

    def get_installation(self, installation_id: str, session_status: str = "stopped") -> InstallationDTO:
        with self._lock, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM installations WHERE installation_id = ?",
                (installation_id,),
            ).fetchone()
        if r is None:
            raise ParkingVisionError(f"Parqueadero no encontrado: '{installation_id}'.")
        cams = self.list_cameras(installation_id)
        configured_cams = 0
        total_spaces = 0
        for c in cams:
            has_cal, sp_count = self._inspect_geometry_summary(c.geometry_yaml_path)
            if has_cal and sp_count > 0:
                configured_cams += 1
                total_spaces += sp_count
        return InstallationDTO(
            installation_id=str(r["installation_id"]),
            name=str(r["name"]),
            description=str(r["description"]),
            camera_count=len(cams),
            configured_camera_count=configured_cams,
            configured_space_count=total_spaces,
            session_status=session_status,
            created_at=str(r["created_at"]),
            updated_at=str(r["updated_at"]),
        )

    def update_installation(
        self,
        installation_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        session_status: str = "stopped",
    ) -> InstallationDTO:
        current = self.get_installation(installation_id, session_status=session_status)
        new_name = name.strip() if name is not None else current.name
        new_desc = description.strip() if description is not None else current.description
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE installations SET name = ?, description = ?, updated_at = ?
                WHERE installation_id = ?
                """,
                (new_name, new_desc, now, installation_id),
            )
        return self.get_installation(installation_id, session_status=session_status)

    def delete_installation(self, installation_id: str) -> None:
        cams = self.list_cameras(installation_id)
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM installations WHERE installation_id = ?",
                (installation_id,),
            )
            if cur.rowcount == 0:
                raise ParkingVisionError(f"Parqueadero no encontrado: '{installation_id}'.")
        # Limpiar copias locales de trabajo (nunca toca videos originales ni canónicos).
        for c in cams:
            if c.geometry_yaml_path:
                gp = Path(c.geometry_yaml_path).resolve()
                if str(gp).startswith(str(self.geometries_dir.resolve())) and gp.is_file():
                    gp.unlink(missing_ok=True)
            if c.preview_path:
                pp = Path(c.preview_path).resolve()
                if str(pp).startswith(str(self.previews_dir.resolve())) and pp.is_file():
                    pp.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Cámaras / fuentes
    # ------------------------------------------------------------------
    def create_camera(
        self,
        *,
        installation_id: str,
        name: str,
        source_type: SourceType,
        raw_source: str,
        camera_id: str | None = None,
        geometry_yaml_path: str | None = None,
        preview_path: str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        frame_count: int | None = None,
        duration_seconds: float | None = None,
        status_hint: str = "available",
        last_error: str | None = None,
    ) -> CameraRecord:
        self.get_installation(installation_id)
        cid = camera_id or f"cam_{uuid.uuid4().hex[:8]}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO camera_sources (
                    camera_id, installation_id, name, source_type, raw_source,
                    geometry_yaml_path, preview_path, width, height, fps,
                    frame_count, duration_seconds, status_hint, last_error,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    installation_id,
                    name.strip(),
                    source_type.value,
                    raw_source,
                    geometry_yaml_path,
                    preview_path,
                    width,
                    height,
                    fps,
                    frame_count,
                    duration_seconds,
                    status_hint,
                    last_error,
                    now,
                    now,
                ),
            )
            conn.execute(
                "UPDATE installations SET updated_at = ? WHERE installation_id = ?",
                (now, installation_id),
            )
        return self.get_camera(cid)

    def list_cameras(self, installation_id: str) -> list[CameraRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM camera_sources WHERE installation_id = ? ORDER BY created_at ASC",
                (installation_id,),
            ).fetchall()
        return [self._row_to_camera_record(r) for r in rows]

    def get_camera(self, camera_id: str) -> CameraRecord:
        with self._lock, self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM camera_sources WHERE camera_id = ?",
                (camera_id,),
            ).fetchone()
        if r is None:
            raise ParkingVisionError(f"Cámara no encontrada: '{camera_id}'.")
        return self._row_to_camera_record(r)

    def update_camera(self, camera_id: str, **fields: Any) -> CameraRecord:
        allowed = {
            "name",
            "geometry_yaml_path",
            "preview_path",
            "width",
            "height",
            "fps",
            "frame_count",
            "duration_seconds",
            "status_hint",
            "last_error",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if not updates:
            return self.get_camera(camera_id)
        now = utc_now_iso()
        updates["updated_at"] = now
        cols = ", ".join(f"{k} = ?" for k in updates)
        vals = list(updates.values()) + [camera_id]
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                f"UPDATE camera_sources SET {cols} WHERE camera_id = ?",
                vals,
            )
            if cur.rowcount == 0:
                raise ParkingVisionError(f"Cámara no encontrada: '{camera_id}'.")
        return self.get_camera(camera_id)

    def delete_camera(self, camera_id: str) -> None:
        rec = self.get_camera(camera_id)
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM camera_sources WHERE camera_id = ?", (camera_id,))
        if rec.geometry_yaml_path:
            gp = Path(rec.geometry_yaml_path).resolve()
            if str(gp).startswith(str(self.geometries_dir.resolve())) and gp.is_file():
                gp.unlink(missing_ok=True)
        if rec.preview_path:
            pp = Path(rec.preview_path).resolve()
            if str(pp).startswith(str(self.previews_dir.resolve())) and pp.is_file():
                pp.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Historial ligero de ejecuciones
    # ------------------------------------------------------------------
    def record_session_start(self, installation_id: str, frame_step: int, loop_video: bool) -> str:
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_runs (run_id, installation_id, status, frame_step, loop_video, started_at)
                VALUES (?, ?, 'running', ?, ?, ?)
                """,
                (run_id, installation_id, int(frame_step), 1 if loop_video else 0, now),
            )
        return run_id

    def record_session_stop(self, run_id: str, status: str = "stopped") -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE session_runs SET status = ?, stopped_at = ? WHERE run_id = ?",
                (status, now, run_id),
            )

    # ------------------------------------------------------------------
    # Catálogo de demos del proyecto (clonación segura, jamás sobrescribe canónicos)
    # ------------------------------------------------------------------
    def list_project_demos(self) -> list[DemoCatalogItemDTO]:
        demos_meta = [
            (
                "parking_006",
                "Parqueadero Diagonal (parking_006)",
                "Video exterior con vehículos entrando y saliendo; incluye calibración y espacios clonables en borrador.",
                CANONICAL_CONFIG_DIR / "parking_006_geometry.yaml",
                "Copia de configuración base (solo lectura)",
            ),
            (
                "parking_022",
                "Parqueadero Amplio (parking_022)",
                "Video panorámico con 49 plazas delimitadas manualmente desde el asistente.",
                DRAFTS_DIR_HINT / "parking_022_draft.yaml",
                "Copia de borrador de usuario",
            ),
            (
                "parking_005",
                "Parqueadero Superior (parking_005)",
                "Múltiples filas paralelas con perspectiva media y geometría clonable en borrador.",
                CANONICAL_CONFIG_DIR / "parking_005_geometry.yaml",
                "Copia de configuración base (solo lectura)",
            ),
            (
                "parking_009",
                "Parqueadero Asfalto Húmedo (parking_009)",
                "Escena desafiante con reflejos en pavimento y geometría clonable en borrador.",
                CANONICAL_CONFIG_DIR / "parking_009_geometry.yaml",
                "Copia de configuración base (solo lectura)",
            ),
            (
                "parking_008",
                "Parqueadero Con Oclusiones (parking_008)",
                "Filas parcialmente ocluidas y vehículos en movimiento.",
                CANONICAL_CONFIG_DIR / "parking_008_geometry.yaml",
                "Copia de configuración base (solo lectura)",
            ),
            (
                "parking_010",
                "Parqueadero Nocturno/Distante (parking_010)",
                "Plazas pequeñas en imagen para validar manejo de estados desconocidos.",
                CANONICAL_CONFIG_DIR / "parking_010_geometry.yaml",
                "Copia de configuración base (solo lectura)",
            ),
        ]
        out: list[DemoCatalogItemDTO] = []
        if not DEFAULT_VIDEOS_DIR.is_dir():
            return out
        for demo_id, title, desc, yaml_path, source_label in demos_meta:
            video_file = None
            for ext in VIDEO_EXTENSIONS:
                cand = DEFAULT_VIDEOS_DIR / f"{demo_id}{ext}"
                if cand.is_file():
                    video_file = cand
                    break
            if video_file is None:
                continue
            has_geom = yaml_path.is_file()
            sp_count = 0
            if has_geom:
                _, sp_count = self._inspect_geometry_summary(str(yaml_path))
            out.append(
                DemoCatalogItemDTO(
                    demo_id=demo_id,
                    title=title,
                    description=desc,
                    video_path=str(video_file.resolve()),
                    has_preconfigured_geometry=has_geom,
                    geometry_source_label=source_label if has_geom else "Sin geometría previa",
                    spaces_count=sp_count,
                )
            )
        return out

    def clone_geometry_to_app_state(self, source_yaml_path: Path, new_camera_id: str) -> Path:
        """Clona un YAML de geometría hacia ``state_dir/geometries/`` sin tocar el original."""
        if not source_yaml_path.is_file():
            raise ParkingVisionError(f"Geometría fuente no encontrada: '{source_yaml_path}'.")
        dest_path = self.geometries_dir / f"{new_camera_id}_geometry.yaml"
        with source_yaml_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if not isinstance(raw, dict):
            shutil.copy2(source_yaml_path, dest_path)
            return dest_path
        raw["camera_id"] = new_camera_id
        for sp in raw.get("spaces", []):
            if isinstance(sp, dict):
                sp["camera_id"] = new_camera_id
        for z in raw.get("zones", []):
            if isinstance(z, dict):
                z["camera_id"] = new_camera_id
        with dest_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(raw, fh, sort_keys=False, allow_unicode=True)
        logger.info("Geometría clonada de forma segura | origen=%s | copia=%s", source_yaml_path, dest_path)
        return dest_path
