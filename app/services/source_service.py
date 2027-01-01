"""Validación, sondeo real, subida y extracción de vistas previas de fuentes (Fase 6)."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import uuid

import cv2
import numpy as np

from app.api.schemas import LocalVideoCatalogItemDTO
from app.camera.camera_source import OpenCVCameraSource
from app.common.enums import SourceType
from app.common.exceptions import ParkingVisionError
from app.common.models.camera import CameraConfig
from app.config.logging_config import sanitize_source
from app.services.persistence import (
    DEFAULT_VIDEOS_DIR,
    PROJECT_ROOT,
    VIDEO_EXTENSIONS,
    resolve_runtime_source,
)

logger = logging.getLogger(__name__)

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
_CHUNK_BYTES = 1024 * 1024  # 1 MB


@dataclass(frozen=True)
class SourceProbeResult:
    ok: bool
    width: int | None
    height: int | None
    fps: float | None
    frame_count: int | None
    duration_seconds: float | None
    preview_jpeg: bytes | None
    message_es: str


def encode_jpeg(image: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ParkingVisionError("No se pudo codificar el fotograma en formato JPEG.")
    return bytes(buf.tobytes())


def list_available_local_videos(uploads_dir: Path) -> list[LocalVideoCatalogItemDTO]:
    items: list[LocalVideoCatalogItemDTO] = []
    folders: list[tuple[str, Path]] = [
        ("Videos del proyecto", DEFAULT_VIDEOS_DIR),
        ("Videos subidos", uploads_dir),
    ]
    seen: set[Path] = set()
    for label, folder in folders:
        if not folder.is_dir():
            continue
        for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file() or entry.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            resolved = entry.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                rel = str(resolved.relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
            except ValueError:
                rel = entry.name
            size_mb = round(entry.stat().st_size / (1024.0 * 1024.0), 2)
            items.append(
                LocalVideoCatalogItemDTO(
                    file_name=entry.name,
                    relative_path=rel,
                    absolute_path=str(resolved),
                    size_mb=size_mb,
                    source_folder=label,
                )
            )
    return items


def validate_local_video_path(raw_path: str) -> Path:
    text = raw_path.strip().strip('"').strip("'")
    if not text:
        raise ParkingVisionError("Debes indicar la ruta de un archivo de video.")
    p = Path(text)
    if not p.is_absolute():
        p = (PROJECT_ROOT / p).resolve()
    else:
        p = p.resolve()
    if p.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ParkingVisionError(
            f"Formato no compatible ({p.suffix or 'sin extensión'}). "
            f"Formatos admitidos: {', '.join(VIDEO_EXTENSIONS)}."
        )
    if not p.is_file():
        raise ParkingVisionError(f"El archivo de video no existe: '{p.name}'.")
    return p


def save_uploaded_video_stream(filename: str, stream_obj, uploads_dir: Path) -> Path:
    """Guarda un archivo de video subido por bloques sin cargarlo completo en RAM."""
    orig = Path(filename or "video.mp4")
    ext = orig.suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        raise ParkingVisionError(
            f"Formato no compatible ({ext or 'sin extensión'}). "
            f"Usa uno de: {', '.join(VIDEO_EXTENSIONS)}."
        )
    safe_stem = _SAFE_NAME_RE.sub("_", orig.stem).strip("_") or "video"
    dest = (uploads_dir / f"{safe_stem}_{uuid.uuid4().hex[:6]}{ext}").resolve()
    uploads_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = stream_obj.read(_CHUNK_BYTES)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise ParkingVisionError("El video supera el tamaño máximo permitido (2 GB).")
                out.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    if written == 0:
        dest.unlink(missing_ok=True)
        raise ParkingVisionError("El archivo de video está vacío.")
    return dest


def validate_and_probe_source(
    raw_source: str,
    source_type: SourceType,
    camera_id: str,
    *,
    save_preview_path: Path | None = None,
    max_attempts: int = 1,
) -> SourceProbeResult:
    """Abre realmente la fuente vía ``OpenCVCameraSource``, lee 1 frame y la cierra."""
    if source_type == SourceType.VIDEO_FILE:
        resolved_path = validate_local_video_path(raw_source)
        runtime_src: str | int = str(resolved_path)
    else:
        runtime_src = resolve_runtime_source(raw_source, source_type)

    safe_label = sanitize_source(runtime_src)
    cfg = CameraConfig(
        camera_id=camera_id,
        name=camera_id,
        source=runtime_src,
        source_type=source_type,
        frame_step=1,
        max_reconnect_attempts=max(0, max_attempts),
        reconnect_delay_seconds=0.3,
    )
    src = OpenCVCameraSource(cfg)
    try:
        src.open()
        frame = src.read_frame()
        if frame is None:
            return SourceProbeResult(
                ok=False,
                width=None,
                height=None,
                fps=None,
                frame_count=None,
                duration_seconds=None,
                preview_jpeg=None,
                message_es=(
                    f"La fuente '{safe_label}' se abrió pero no entregó ningún fotograma válido."
                ),
            )
        meta = src.get_metadata()
        h, w = frame.image.shape[:2]
        width = meta.measured_width or meta.declared_width or int(w)
        height = meta.measured_height or meta.declared_height or int(h)
        fps = meta.declared_fps if (meta.declared_fps and meta.declared_fps > 0) else None
        frame_count = meta.declared_frame_count if source_type == SourceType.VIDEO_FILE else None
        duration = meta.declared_duration_seconds if source_type == SourceType.VIDEO_FILE else None

        preview_bytes = encode_jpeg(frame.image, quality=82)
        if save_preview_path is not None:
            save_preview_path.parent.mkdir(parents=True, exist_ok=True)
            save_preview_path.write_bytes(preview_bytes)

        return SourceProbeResult(
            ok=True,
            width=int(width),
            height=int(height),
            fps=float(fps) if fps is not None else None,
            frame_count=int(frame_count) if frame_count is not None else None,
            duration_seconds=float(duration) if duration is not None else None,
            preview_jpeg=preview_bytes,
            message_es=f"Conexión correcta ({width}×{height}"
            + (f" · {fps:.1f} FPS" if fps else "")
            + ").",
        )
    except ParkingVisionError as exc:
        logger.warning("Fallo al validar fuente | camera_id=%s | origen=%s | error=%s", camera_id, safe_label, exc)
        return SourceProbeResult(
            ok=False,
            width=None,
            height=None,
            fps=None,
            frame_count=None,
            duration_seconds=None,
            preview_jpeg=None,
            message_es=f"No se pudo conectar con la fuente '{safe_label}': {exc}",
        )
    except Exception as exc:
        logger.exception("Error inesperado sondeando fuente | camera_id=%s | origen=%s", camera_id, safe_label)
        return SourceProbeResult(
            ok=False,
            width=None,
            height=None,
            fps=None,
            frame_count=None,
            duration_seconds=None,
            preview_jpeg=None,
            message_es=f"Error al leer la fuente '{safe_label}': {exc}",
        )
    finally:
        src.close()


def extract_reference_frame(
    raw_source: str,
    source_type: SourceType,
    *,
    timestamp_sec: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Extrae un único fotograma de referencia sin cargar el video completo en memoria."""
    runtime_src = resolve_runtime_source(raw_source, source_type)
    if source_type == SourceType.VIDEO_FILE:
        video_path = str(validate_local_video_path(str(runtime_src)))
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise ParkingVisionError(f"No se pudo abrir el video '{Path(video_path).name}'.")
        try:
            actual_ts = max(0.0, float(timestamp_sec))
            if actual_ts > 0.0:
                cap.set(cv2.CAP_PROP_POS_MSEC, actual_ts * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                # Reintentar desde el principio si el segundo pedido superó el final.
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
                actual_ts = 0.0
            if not ok or frame is None or frame.size == 0:
                raise ParkingVisionError("El video no contiene fotogramas legibles.")
            return frame.copy(), actual_ts
        finally:
            cap.release()

    # Webcam o RTSP: usar OpenCVCameraSource.
    cfg = CameraConfig(
        camera_id="ref_probe",
        name="ref_probe",
        source=runtime_src,
        source_type=source_type,
        frame_step=1,
        max_reconnect_attempts=1,
        reconnect_delay_seconds=0.3,
    )
    src = OpenCVCameraSource(cfg)
    try:
        src.open()
        raw = src.read_frame()
        if raw is None:
            raise ParkingVisionError("La cámara no entregó un fotograma de referencia.")
        return raw.image.copy(), 0.0
    finally:
        src.close()


def bytes_to_base64_jpeg(data: bytes | None) -> str | None:
    if not data:
        return None
    return base64.b64encode(data).decode("ascii")
