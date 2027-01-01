"""Viewport 2D con zoom centrado en cursor y pan exacto sobre imágenes de alta resolución."""

import cv2
import numpy as np


class Viewport2D:
    """Mantiene una transformación biyectiva exacta entre pantalla e imagen original.

    Cuando ``zoom == 1.0`` y ``offset == (0.0, 0.0)``, ``screen_to_image`` y
    ``image_to_screen`` son exactamente la identidad ``(x, y) -> (x, y)``.
    """

    def __init__(
        self,
        image_width: int,
        image_height: int,
        min_zoom: float = 1.0,
        max_zoom: float = 8.0,
    ) -> None:
        self.image_width = max(1, int(image_width))
        self.image_height = max(1, int(image_height))
        self.min_zoom = max(0.5, float(min_zoom))
        self.max_zoom = max(self.min_zoom, float(max_zoom))
        self.zoom: float = 1.0
        self.offset_x: float = 0.0
        self.offset_y: float = 0.0

    def _clamp_offset(self) -> None:
        vis_w = self.image_width / self.zoom
        vis_h = self.image_height / self.zoom
        max_ox = max(0.0, self.image_width - vis_w)
        max_oy = max(0.0, self.image_height - vis_h)
        self.offset_x = max(0.0, min(max_ox, self.offset_x))
        self.offset_y = max(0.0, min(max_oy, self.offset_y))

    def screen_to_image(self, sx: float, sy: float) -> tuple[float, float]:
        """Convierte coordenadas de pantalla/canvas a píxeles de imagen original."""
        ix = self.offset_x + float(sx) / self.zoom
        iy = self.offset_y + float(sy) / self.zoom
        ix = max(0.0, min(float(self.image_width), ix))
        iy = max(0.0, min(float(self.image_height), iy))
        return (ix, iy)

    def image_to_screen(self, ix: float, iy: float) -> tuple[float, float]:
        """Convierte píxeles de imagen original a coordenadas de pantalla/canvas."""
        sx = (float(ix) - self.offset_x) * self.zoom
        sy = (float(iy) - self.offset_y) * self.zoom
        return (sx, sy)

    def zoom_at(self, screen_x: float, screen_y: float, factor: float) -> None:
        """Aplica zoom manteniendo fijo bajo ``(screen_x, screen_y)`` el mismo píxel de imagen."""
        anchor_ix, anchor_iy = self.screen_to_image(screen_x, screen_y)
        new_zoom = max(self.min_zoom, min(self.max_zoom, self.zoom * float(factor)))
        self.zoom = new_zoom
        self.offset_x = anchor_ix - float(screen_x) / self.zoom
        self.offset_y = anchor_iy - float(screen_y) / self.zoom
        self._clamp_offset()

    def pan_by_screen_delta(self, dx_screen: float, dy_screen: float) -> None:
        """Desplaza el viewport siguiendo un arrastre en píxeles de pantalla."""
        if self.zoom <= 1.0001:
            self.offset_x = 0.0
            self.offset_y = 0.0
            return
        self.offset_x -= float(dx_screen) / self.zoom
        self.offset_y -= float(dy_screen) / self.zoom
        self._clamp_offset()

    def reset(self) -> None:
        """Restablece la vista completa sin zoom ni desplazamiento."""
        self.zoom = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0

    def render_view(self, full_canvas: np.ndarray) -> np.ndarray:
        """Recorta y escala la región visible de ``full_canvas`` al tamaño nativo."""
        if self.zoom <= 1.0001 and self.offset_x == 0.0 and self.offset_y == 0.0:
            return full_canvas

        x0 = int(round(self.offset_x))
        y0 = int(round(self.offset_y))
        vis_w = max(1, int(round(self.image_width / self.zoom)))
        vis_h = max(1, int(round(self.image_height / self.zoom)))
        x1 = min(self.image_width, x0 + vis_w)
        y1 = min(self.image_height, y0 + vis_h)
        x0 = max(0, x1 - vis_w)
        y0 = max(0, y1 - vis_h)
        crop = full_canvas[y0:y1, x0:x1]
        if crop.size == 0:
            return full_canvas
        interp = cv2.INTER_NEAREST if self.zoom >= 4.0 else cv2.INTER_LINEAR
        return cv2.resize(crop, (self.image_width, self.image_height), interpolation=interp)
