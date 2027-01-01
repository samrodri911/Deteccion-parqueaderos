"""Widgets visuales modernos con tipografía UTF-8 cacheada sobre OpenCV + Pillow.

Mantiene alto rendimiento en arrastres (60 FPS):
- Nunca convierte el fotograma completo de video a Pillow.
- Solo renderiza parches de texto pequeños en RGBA y los cachea con ``lru_cache``.
- Conserva siempre la relación de aspecto nativa del video mediante letterboxing.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.visualization.viewport import Viewport2D

# Paleta sobria y consistente (valores BGR para OpenCV).
BG_APP = (22, 26, 32)
BG_BAR = (30, 35, 43)
BG_PANEL = (33, 38, 47)
BG_CARD = (42, 48, 60)
BG_CANVAS_LETTERBOX = (18, 21, 26)
BORDER_SUBTLE = (66, 74, 88)
TEXT_PRIMARY = (242, 245, 249)
TEXT_SECONDARY = (194, 204, 216)
TEXT_MUTED = (142, 154, 170)

# Colores semánticos (BGR) — siempre acompañados de icono y etiqueta.
COLOR_OK = (104, 204, 82)       # Verde
COLOR_WARN = (64, 192, 248)     # Amarillo/Ámbar
COLOR_ERR = (86, 86, 236)       # Rojo
COLOR_ACCENT = (232, 168, 56)   # Azul cian/vivo para selección y primario
COLOR_ZONE_EXCL = (72, 136, 224)


@dataclass(frozen=True)
class UIButton:
    """Botón rectangular clicable con soporte de tooltip y énfasis."""

    button_id: str
    label: str
    rect: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    active: bool = False
    enabled: bool = True
    accent_bgr: tuple[int, int, int] = COLOR_ACCENT
    tooltip: str = ""
    primary: bool = False


@dataclass(frozen=True)
class ConfirmationPrompt:
    """Modal compacto de confirmación no destructiva en pantalla."""

    prompt_id: str
    title: str
    body_lines: tuple[str, ...]
    confirm_label: str = "Confirmar"
    cancel_label: str = "Cancelar"
    confirm_id: str = "modal:confirm"
    cancel_id: str = "modal:cancel"
    accent_bgr: tuple[int, int, int] = COLOR_ACCENT
    extra_button_label: str | None = None
    extra_button_id: str | None = None


class HitBoxRegistry:
    """Mapea coordenadas de clic/hover de pantalla a ``UIButton``."""

    def __init__(self) -> None:
        self._buttons: list[UIButton] = []

    def clear(self) -> None:
        self._buttons.clear()

    def register(self, button: UIButton) -> None:
        self._buttons.append(button)

    def hit_test(self, sx: float, sy: float) -> str | None:
        for btn in reversed(self._buttons):
            if not btn.enabled:
                continue
            x1, y1, x2, y2 = btn.rect
            if x1 <= sx <= x2 and y1 <= sy <= y2:
                return btn.button_id
        return None

    def hit_test_hover(self, sx: float, sy: float) -> UIButton | None:
        for btn in reversed(self._buttons):
            x1, y1, x2, y2 = btn.rect
            if x1 <= sx <= x2 and y1 <= sy <= y2:
                return btn
        return None


# ------------------------------------------------------------------
# Tipografía UTF-8 cacheada con Pillow
# ------------------------------------------------------------------
_FONT_CANDIDATES_REGULAR = (
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_FONT_CANDIDATES_BOLD = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


@lru_cache(maxsize=32)
def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path_str in candidates:
        if Path(path_str).is_file():
            try:
                return ImageFont.truetype(path_str, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


_GLYPH_FALLBACKS: dict[str, str] = {
    "✓": "●",
    "✕": "x",
    "⊘": "Ø",
    "↶": "<",
    "↷": ">",
    "↺": "↻",
    "⇄": "↔",
    "⇉": "»",
    "↖": "•",
    "▸": "›",
    "▾": "v",
    "→": "»",
    "←": "«",
}


def _safe_ui_text(text: str) -> str:
    """Reemplaza únicamente pictogramas sin glifo en Segoe UI preservando tildes y ñ."""
    for src, dst in _GLYPH_FALLBACKS.items():
        if src in text:
            text = text.replace(src, dst)
    # Quitar '↻' también si no está en fuente regular.
    return text.replace("↻", "o")


@lru_cache(maxsize=1024)
def _render_text_patch_rgba(
    text: str,
    size: int,
    bold: bool,
    rgb: tuple[int, int, int],
) -> np.ndarray:
    """Renderiza una cadena UTF-8 a un pequeño array BGRA premultiplicable (cacheado)."""
    text = _safe_ui_text(text)
    font = _load_font(size, bold=bold)
    dummy = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    pad = 2
    w = max(1, (bbox[2] - bbox[0]) + pad * 2)
    h = max(1, (bbox[3] - bbox[1]) + pad * 2)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text((pad - bbox[0], pad - bbox[1]), text, font=font, fill=(rgb[0], rgb[1], rgb[2], 255))
    arr_rgba = np.asarray(img, dtype=np.uint8)
    # Convertir RGB->BGR manteniendo alpha en canal 3.
    return arr_rgba[:, :, [2, 1, 0, 3]].copy()


def _blend_bgra(canvas: np.ndarray, patch_bgra: np.ndarray, x: int, y: int) -> None:
    ch, cw = canvas.shape[:2]
    ph, pw = patch_bgra.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(cw, x + pw)
    y1 = min(ch, y + ph)
    if x1 <= x0 or y1 <= y0:
        return
    sx0 = x0 - x
    sy0 = y0 - y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    src = patch_bgra[sy0:sy1, sx0:sx1]
    alpha = src[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    dst = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = np.clip(
        src[:, :, :3].astype(np.float32) * alpha + dst * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)


def measure_text_utf8(text: str, size: int = 14, bold: bool = False) -> tuple[int, int]:
    """Devuelve ``(ancho_px, alto_px)`` exactos de una cadena UTF-8."""
    if not text:
        return (0, 0)
    patch = _render_text_patch_rgba(text, size, bold, (255, 255, 255))
    return (int(patch.shape[1]), int(patch.shape[0]))


def wrap_text_px(text: str, max_width_px: int, size: int = 13, bold: bool = False) -> list[str]:
    """Divide ``text`` en líneas completas respetando ``max_width_px`` sin truncar palabras."""
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        w, _ = measure_text_utf8(candidate, size=size, bold=bold)
        if w <= max_width_px:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def draw_text_utf8(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    *,
    size: int = 14,
    bold: bool = False,
    color_bgr: tuple[int, int, int] = TEXT_PRIMARY,
    align: str = "left",
) -> tuple[int, int]:
    """Dibuja texto UTF-8 nítido cacheado sobre ``canvas`` BGR. Devuelve ``(w, h)``."""
    if not text:
        return (0, 0)
    rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
    patch = _render_text_patch_rgba(text, int(size), bool(bold), rgb)
    pw, ph = patch.shape[1], patch.shape[0]
    if align == "center":
        x = x - pw // 2
    elif align == "right":
        x = x - pw
    _blend_bgra(canvas, patch, int(x), int(y))
    return (pw, ph)


def draw_wrapped_text(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    max_width_px: int,
    *,
    size: int = 13,
    bold: bool = False,
    color_bgr: tuple[int, int, int] = TEXT_SECONDARY,
    line_gap: int = 5,
) -> int:
    """Dibuja texto UTF-8 ajustado al ancho indicado y devuelve la ``y`` final."""
    cur_y = int(y)
    for line in wrap_text_px(text, max_width_px, size=size, bold=bold):
        _, lh = draw_text_utf8(canvas, line, x, cur_y, size=size, bold=bold, color_bgr=color_bgr)
        cur_y += max(size + 3, lh) + line_gap
    return cur_y


def draw_panel_text_lines(
    canvas: np.ndarray,
    lines: Sequence[tuple[str, tuple[int, int, int]]],
    *,
    x: int,
    y_start: int,
    line_height: int = 20,
    font_scale: float = 0.42,
) -> int:
    """Compatibilidad con llamadas existentes renderizando con Pillow UTF-8."""
    size = max(11, int(round(font_scale * 31)))
    y = y_start
    for text, color in lines:
        draw_text_utf8(canvas, text, x, y - size + 3, size=size, color_bgr=color)
        y += line_height
    return y


def draw_rounded_rect(
    canvas: np.ndarray,
    rect: tuple[int, int, int, int],
    fill_bgr: tuple[int, int, int],
    border_bgr: tuple[int, int, int] | None = None,
    *,
    thickness: int = 1,
    alpha: float = 1.0,
) -> None:
    x1, y1, x2, y2 = rect
    if alpha >= 0.999:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), fill_bgr, -1)
    else:
        ch, cw = canvas.shape[:2]
        cx1, cy1 = max(0, x1), max(0, y1)
        cx2, cy2 = min(cw, x2), min(ch, y2)
        if cx2 > cx1 and cy2 > cy1:
            roi = canvas[cy1:cy2, cx1:cx2].astype(np.float32)
            fill = np.asarray(fill_bgr, dtype=np.float32)
            canvas[cy1:cy2, cx1:cx2] = np.clip(
                fill * alpha + roi * (1.0 - alpha), 0, 255
            ).astype(np.uint8)
    if border_bgr is not None and thickness > 0:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), border_bgr, thickness, cv2.LINE_AA)


def draw_button(
    canvas: np.ndarray,
    registry: HitBoxRegistry,
    button: UIButton,
    *,
    font_size: int = 13,
    bold: bool = False,
    hovered: bool = False,
) -> None:
    """Dibuja un botón limpio con texto UTF-8 centrado y lo registra en ``registry``."""
    x1, y1, x2, y2 = button.rect
    if not button.enabled:
        bg = (38, 42, 50)
        border = (58, 64, 74)
        fg = (118, 126, 138)
    elif button.primary:
        bg = (
            min(255, button.accent_bgr[0] + (18 if hovered else 0)),
            min(255, button.accent_bgr[1] + (18 if hovered else 0)),
            min(255, button.accent_bgr[2] + (18 if hovered else 0)),
        )
        border = (255, 255, 255) if hovered else button.accent_bgr
        fg = (16, 22, 28)
        bold = True
    elif button.active:
        bg = (
            min(255, int(button.accent_bgr[0] * 0.28 + 30)),
            min(255, int(button.accent_bgr[1] * 0.28 + 30)),
            min(255, int(button.accent_bgr[2] * 0.28 + 30)),
        )
        border = button.accent_bgr
        fg = TEXT_PRIMARY
        bold = True
    else:
        bg = (60, 68, 82) if hovered else (46, 52, 64)
        border = (128, 142, 164) if hovered else (78, 88, 104)
        fg = TEXT_PRIMARY

    draw_rounded_rect(canvas, (x1, y1, x2, y2), bg, border, thickness=1)
    _, th = measure_text_utf8(button.label, size=font_size, bold=bold)
    tx = (x1 + x2) // 2
    ty = y1 + max(2, (y2 - y1 - th) // 2)
    draw_text_utf8(
        canvas,
        button.label,
        tx,
        ty,
        size=font_size,
        bold=bold,
        color_bgr=fg,
        align="center",
    )
    registry.register(button)


def draw_tooltip(
    canvas: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    *,
    max_width_px: int = 290,
) -> None:
    """Dibuja un tooltip flotante legible sin salirse del borde de la ventana."""
    if not text:
        return
    lines = wrap_text_px(text, max_width_px - 16, size=12)
    line_w = max((measure_text_utf8(ln, size=12)[0] for ln in lines), default=80)
    bw = line_w + 18
    bh = len(lines) * 18 + 12
    ch, cw = canvas.shape[:2]
    x1 = max(6, min(cw - bw - 6, anchor_x + 12))
    y1 = max(6, min(ch - bh - 6, anchor_y - bh - 8))
    draw_rounded_rect(canvas, (x1, y1, x1 + bw, y1 + bh), (18, 22, 28), COLOR_ACCENT, thickness=1, alpha=0.94)
    cy = y1 + 6
    for ln in lines:
        draw_text_utf8(canvas, ln, x1 + 9, cy, size=12, color_bgr=TEXT_PRIMARY)
        cy += 18


def draw_confirmation_modal(
    canvas: np.ndarray,
    registry: HitBoxRegistry,
    prompt: ConfirmationPrompt,
) -> None:
    """Dibuja una tarjeta modal centrada sobre un velo oscuro."""
    ch, cw = canvas.shape[:2]
    canvas[:] = (canvas.astype(np.float32) * 0.42).astype(np.uint8)
    mw = min(520, cw - 80)
    mh = 188 + len(prompt.body_lines) * 24
    x1 = (cw - mw) // 2
    y1 = (ch - mh) // 2
    x2, y2 = x1 + mw, y1 + mh
    draw_rounded_rect(canvas, (x1, y1, x2, y2), BG_PANEL, prompt.accent_bgr, thickness=2)
    draw_text_utf8(canvas, prompt.title, x1 + 24, y1 + 22, size=18, bold=True, color_bgr=TEXT_PRIMARY)
    cy = y1 + 60
    for line in prompt.body_lines:
        cy = draw_wrapped_text(canvas, line, x1 + 24, cy, mw - 48, size=13, color_bgr=TEXT_SECONDARY) + 4

    by = y2 - 56
    btn_cancel = UIButton(prompt.cancel_id, prompt.cancel_label, (x1 + 24, by, x1 + 150, by + 36))
    draw_button(canvas, registry, btn_cancel, font_size=13)
    if prompt.extra_button_id and prompt.extra_button_label:
        btn_extra = UIButton(prompt.extra_button_id, prompt.extra_button_label, (x1 + 162, by, x2 - 196, by + 36))
        draw_button(canvas, registry, btn_extra, font_size=12)
    btn_confirm = UIButton(
        prompt.confirm_id,
        prompt.confirm_label,
        (x2 - 184, by, x2 - 24, by + 36),
        primary=True,
        accent_bgr=prompt.accent_bgr,
    )
    draw_button(canvas, registry, btn_confirm, font_size=13)


# ------------------------------------------------------------------
# Geometría de layout con preservación de aspecto (letterboxing)
# ------------------------------------------------------------------
@dataclass(frozen=True)
class CanvasViewportLayout:
    """Layout determinista de las 4 zonas manteniendo la proporción nativa del video."""

    top_bar_h: int
    bottom_bar_h: int
    panel_w: int
    main_box: tuple[int, int, int, int]    # (x, y, w, h)
    split_box: tuple[int, int, int, int] | None
    panel_box: tuple[int, int, int, int]   # (x, y, w, h)
    window_size: tuple[int, int]           # (total_w, total_h)
    fitted_rect: tuple[int, int, int, int] # rectángulo real del video dentro de main_box

    @property
    def main_area_ratio(self) -> float:
        total = max(1, self.window_size[0] * self.window_size[1])
        return float((self.main_box[2] * self.main_box[3]) / total)

    def screen_to_image(
        self,
        sx: float,
        sy: float,
        viewport: Viewport2D,
    ) -> tuple[float, float] | None:
        fx, fy, fw, fh = self.fitted_rect
        if not (fx <= sx < fx + fw and fy <= sy < fy + fh):
            return None
        local_x = (sx - fx) * (viewport.image_width / max(1, fw))
        local_y = (sy - fy) * (viewport.image_height / max(1, fh))
        return viewport.screen_to_image(local_x, local_y)

    def image_to_screen(
        self,
        ix: float,
        iy: float,
        viewport: Viewport2D,
    ) -> tuple[float, float]:
        fx, fy, fw, fh = self.fitted_rect
        lx, ly = viewport.image_to_screen(ix, iy)
        sx = fx + lx * (fw / max(1, viewport.image_width))
        sy = fy + ly * (fh / max(1, viewport.image_height))
        return (sx, sy)


def compute_canvas_layout(
    image_width: int,
    image_height: int,
    *,
    split_view_enabled: bool = False,
) -> CanvasViewportLayout:
    """Calcula el layout garantizando ≥ 72 % del área para el lienzo en pasos 1, 3, 4 y 5."""
    top_h = 48
    bot_h = 48
    panel_w = 284
    main_h = 720
    if split_view_enabled:
        main_w = 980
        split_w = 420
        split_box: tuple[int, int, int, int] | None = (main_w, top_h, split_w, main_h)
        total_w = main_w + split_w + panel_w  # 1684
    else:
        main_w = 1280
        split_box = None
        total_w = main_w + panel_w  # 1564

    total_h = top_h + main_h + bot_h  # 816 -> 1280*720 / (1564*816) = 72.21%
    main_box = (0, top_h, main_w, main_h)
    panel_box = (total_w - panel_w, top_h, panel_w, main_h)

    # Letterboxing exacto conservando relación de aspecto original.
    scale = min(main_w / max(1, image_width), main_h / max(1, image_height))
    fw = max(1, int(round(image_width * scale)))
    fh = max(1, int(round(image_height * scale)))
    fx = main_box[0] + (main_w - fw) // 2
    fy = main_box[1] + (main_h - fh) // 2
    return CanvasViewportLayout(
        top_bar_h=top_h,
        bottom_bar_h=bot_h,
        panel_w=panel_w,
        main_box=main_box,
        split_box=split_box,
        panel_box=panel_box,
        window_size=(total_w, total_h),
        fitted_rect=(fx, fy, fw, fh),
    )
