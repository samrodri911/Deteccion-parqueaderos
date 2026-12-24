"""Visualizador sencillo de depuración para comparar fotogramas originales y procesados."""

import cv2
import numpy as np

from app.common.enums import ColorSpace
from app.common.models.frame import ProcessedFrame

VALID_VIEW_MODES = ("side_by_side", "original", "processed")


def _to_bgr_for_display(image: np.ndarray, color_space: ColorSpace) -> np.ndarray:
    """Convierte a BGR únicamente para renderizar con OpenCV sin mutar el original."""
    if color_space == ColorSpace.GRAY:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if color_space == ColorSpace.RGB:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image.copy()


def _fit_height(image: np.ndarray, target_height: int) -> np.ndarray:
    """Escala proporcionalmente para igualar altura en modo lado a lado."""
    height, width = image.shape[:2]
    if height == target_height:
        return image
    scale = target_height / height
    new_width = max(1, int(round(width * scale)))
    return cv2.resize(image, (new_width, target_height), interpolation=cv2.INTER_AREA)


class DebugViewer:
    """Ventana de depuración desacoplada de la captura y el procesamiento.

    Controles de teclado:
        - ``Space`` o ``p``: pausar / reanudar.
        - ``m``: alternar modo (``side_by_side`` -> ``original`` -> ``processed``).
        - ``q`` o ``ESC``: salir limpiamente.
    """

    def __init__(
        self,
        window_name: str = "Parking Vision - Fase 1",
        mode: str = "side_by_side",
    ) -> None:
        if mode not in VALID_VIEW_MODES:
            raise ValueError(
                f"Modo de visualización inválido '{mode}'. Válidos: {VALID_VIEW_MODES}."
            )
        self.window_name = window_name
        self.mode = mode
        self.paused = False
        self._window_created = False

    def _compose_canvas(self, frame: ProcessedFrame) -> np.ndarray:
        if self.mode == "original":
            return frame.original_image.copy()

        processed_bgr = _to_bgr_for_display(frame.processed_image, frame.color_space)
        if self.mode == "processed":
            return processed_bgr

        left = frame.original_image.copy()
        right = _fit_height(processed_bgr, left.shape[0])
        return np.hstack((left, right))

    def _draw_hud(
        self,
        canvas: np.ndarray,
        frame: ProcessedFrame,
        effective_fps: float,
    ) -> np.ndarray:
        status = "PAUSADO" if self.paused else "EN EJECUCION"
        lines = [
            f"{frame.camera_id} ({frame.source_type.value}) | frame={frame.frame_id} | {status}",
            f"orig={frame.original_resolution[0]}x{frame.original_resolution[1]} | "
            f"proc={frame.processed_resolution[0]}x{frame.processed_resolution[1]} "
            f"({frame.color_space.value.upper()})",
            f"FPS={effective_fps:.1f} | cap={frame.timing.capture_ms:.1f}ms | "
            f"proc={frame.timing.processing_ms:.1f}ms | modo={self.mode}",
        ]
        if self.mode == "side_by_side":
            lines.append("Controles: [Space/p] Pausa | [m] Modo | [q/ESC] Salir")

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

    def _cycle_mode(self) -> None:
        idx = VALID_VIEW_MODES.index(self.mode)
        self.mode = VALID_VIEW_MODES[(idx + 1) % len(VALID_VIEW_MODES)]

    def show(self, frame: ProcessedFrame, effective_fps: float = 0.0) -> bool:
        """Muestra el fotograma y procesa controles. Retorna ``False`` si se solicitó salir."""
        if not self._window_created:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            self._window_created = True

        while True:
            canvas = self._compose_canvas(frame)
            canvas = self._draw_hud(canvas, frame, effective_fps)
            cv2.imshow(self.window_name, canvas)

            delay = 30 if self.paused else 1
            key = cv2.waitKey(delay) & 0xFF

            if key in (ord("q"), 27):  # q o ESC
                return False
            if key in (ord(" "), ord("p")):
                self.paused = not self.paused
            elif key == ord("m"):
                self._cycle_mode()

            if not self.paused:
                return True

    def close(self) -> None:
        """Cierra la ventana de depuración de forma segura."""
        if self._window_created:
            cv2.destroyWindow(self.window_name)
            self._window_created = False

    def __enter__(self) -> "DebugViewer":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
