"""Visualizador desacoplado para detecciones y seguimiento de vehículos (Fase 2)."""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from app.common.models.frame import ProcessedFrame
from app.detection.detection_models import VehicleDetection
from app.tracking.tracking_models import TrackedVehicle

_CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    2: (60, 190, 75),    # car -> verde
    3: (255, 165, 0),    # motorcycle -> azul/naranja BGR
    5: (220, 90, 220),   # bus -> magenta
    7: (0, 200, 255),    # truck -> amarillo
}

_TRACK_PALETTE: tuple[tuple[int, int, int], ...] = (
    (60, 190, 75),
    (255, 144, 30),
    (0, 200, 255),
    (220, 90, 220),
    (80, 80, 255),
    (255, 220, 0),
    (180, 130, 255),
    (0, 140, 255),
)


@dataclass(frozen=True)
class ViewerConfig:
    """Opciones visuales configurables para ``DetectionViewer``."""

    show_boxes: bool = True
    show_labels: bool = True
    show_confidence: bool = True
    show_track_id: bool = True
    show_center: bool = True
    show_bottom_center: bool = True
    show_hud: bool = True
    color_by: str = "track_id"  # "track_id" | "class"

    def __post_init__(self) -> None:
        if self.color_by not in ("track_id", "class"):
            raise ValueError(
                f"color_by inválido '{self.color_by}'. Valores válidos: 'track_id', 'class'."
            )


def _pick_color(
    item: VehicleDetection | TrackedVehicle,
    color_by: str,
) -> tuple[int, int, int]:
    if color_by == "track_id" and isinstance(item, TrackedVehicle):
        return _TRACK_PALETTE[(item.track_id - 1) % len(_TRACK_PALETTE)]
    return _CLASS_COLORS.get(item.class_id, (200, 200, 200))


class DetectionViewer:
    """Renderiza detecciones y trayectorias sobre una copia del fotograma original.

    Controles de teclado:
        - ``Space`` o ``p``: pausar / reanudar.
        - ``l``: mostrar / ocultar etiquetas de texto.
        - ``q`` o ``ESC``: salir limpiamente.
    """

    def __init__(
        self,
        window_name: str = "Parking Vision - Fase 2",
        config: ViewerConfig | None = None,
    ) -> None:
        self.window_name = window_name
        self.config = config if config is not None else ViewerConfig()
        self.paused = False
        self._show_labels = self.config.show_labels
        self._window_created = False

    def _build_label(self, item: VehicleDetection | TrackedVehicle) -> str:
        parts: list[str] = []
        if self.config.show_track_id and isinstance(item, TrackedVehicle):
            parts.append(f"#{item.track_id}")
        parts.append(item.class_name)
        if self.config.show_confidence:
            parts.append(f"{item.confidence:.2f}")
        return " ".join(parts)

    def render(
        self,
        frame: ProcessedFrame,
        items: Sequence[VehicleDetection | TrackedVehicle],
        fps_info: dict[str, float] | None = None,
    ) -> np.ndarray:
        """Dibuja anotaciones sobre una copia de ``frame.original_image`` sin mutarlo."""
        canvas = frame.original_image.copy()

        for item in items:
            color = _pick_color(item, self.config.color_by)
            x1, y1, x2, y2 = (int(round(v)) for v in item.bbox)

            if self.config.show_boxes:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            if self.config.show_center:
                cx, cy = (int(round(v)) for v in item.center)
                cv2.circle(canvas, (cx, cy), 4, color, -1)

            if self.config.show_bottom_center:
                bx, by = (int(round(v)) for v in item.bottom_center)
                cv2.circle(canvas, (bx, by), 5, (0, 0, 255), -1)
                cv2.circle(canvas, (bx, by), 5, (255, 255, 255), 1)

            if self._show_labels:
                label = self._build_label(item)
                text_y = max(18, y1 - 6)
                cv2.putText(
                    canvas,
                    label,
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    label,
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        if self.config.show_hud:
            status = "PAUSADO" if self.paused else "EN EJECUCION"
            lines = [
                f"{frame.camera_id} | frame={frame.frame_id} | vehiculos={len(items)} | {status}",
            ]
            if fps_info:
                cap_fps = fps_info.get("capture_fps", 0.0)
                inf_fps = fps_info.get("inference_fps", 0.0)
                trk_fps = fps_info.get("tracking_fps", 0.0)
                tot_fps = fps_info.get("pipeline_fps", 0.0)
                lines.append(
                    f"FPS cap={cap_fps:.1f} | inf={inf_fps:.1f} | trk={trk_fps:.1f} | total={tot_fps:.1f}"
                )
            lines.append("Controles: [Space/p] Pausa | [l] Etiquetas | [q/ESC] Salir")

            y = 24
            for text in lines:
                cv2.putText(
                    canvas,
                    text,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    text,
                    (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                y += 22

        return canvas

    def show(
        self,
        frame: ProcessedFrame,
        items: Sequence[VehicleDetection | TrackedVehicle],
        fps_info: dict[str, float] | None = None,
    ) -> bool:
        """Muestra el fotograma anotado. Retorna ``False`` si se solicitó salir."""
        if not self._window_created:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            self._window_created = True

        while True:
            canvas = self.render(frame, items, fps_info=fps_info)
            cv2.imshow(self.window_name, canvas)

            delay = 30 if self.paused else 1
            key = cv2.waitKey(delay) & 0xFF
            if key in (ord("q"), 27):
                return False
            if key in (ord(" "), ord("p")):
                self.paused = not self.paused
            elif key == ord("l"):
                self._show_labels = not self._show_labels

            if not self.paused:
                return True

    def close(self) -> None:
        """Cierra la ventana de visualización de forma segura."""
        if self._window_created:
            cv2.destroyWindow(self.window_name)
            self._window_created = False

    def __enter__(self) -> "DetectionViewer":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
