"""Herramientas geométricas proyectivas: divisores compartidos, quads y propagación +N (R4 + R5).

Módulo de dominio puro (sin ``cv2.imshow``):
1. ``EditableRowModel``: representa una fila como 2 rieles + ``N+1`` divisores
   compartidos exactos. Mover un divisor ajusta simultáneamente ambas plazas
   vecinas sin crear huecos ni solapamientos.
2. ``SmartProjectiveQuad``: crea un cuadrilátero alineado a la perspectiva local
   mediante un único arrastre de 2 esquinas, declarando explícitamente la
   restricción proyectiva activa (``active_constraint_label_es``).
3. ``propagate_quad_in_perspective``: propaga ``+N`` plazas en el **plano de
   referencia** (vía ``CoordinateMapper``) y las reproyecta a la imagen con
   acortamiento perspectivo real. Nunca duplica desplazamientos constantes en píxeles.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from shapely.geometry import Polygon

from app.calibration.calibration_models import CameraCalibration
from app.calibration.coordinate_mapper import CoordinateMapper, pixels_to_normalized
from app.common.exceptions import CalibrationError
from app.geometry.line_detector import DetectedLineSegment
from app.geometry.line_filtering import ConfidenceTier
from app.geometry.parking_space import ParkingSpace, SpaceOrigin, ValidationSeverity
from app.geometry.row_detector import DetectedRowCandidate
from app.geometry.row_generator import ProposalStatus, SpaceProposal
from app.geometry.snapping import EdgeSnapResult, SnapConfig, compute_edge_snap


def _lerp_pt(
    a: tuple[float, float],
    b: tuple[float, float],
    t: float,
) -> tuple[float, float]:
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def _project_param_on_segment(
    pt: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    lsq = dx * dx + dy * dy
    if lsq < 1e-9:
        return 0.0
    t = ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / lsq
    return max(0.0, min(1.0, float(t)))


def _dist_point_to_segment(
    pt: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> float:
    t = _project_param_on_segment(pt, a, b)
    proj = _lerp_pt(a, b, t)
    return math.hypot(pt[0] - proj[0], pt[1] - proj[1])


def _ensure_unswapped_rail_pair(
    front_pts: tuple[tuple[float, float], ...],
    back_pts: tuple[tuple[float, float], ...],
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    """Invierte ``back_pts`` si apunta en dirección opuesta a ``front_pts`` (evita bow-tie)."""
    if len(front_pts) < 2 or len(back_pts) < 2:
        return front_pts, back_pts
    fdx = front_pts[-1][0] - front_pts[0][0]
    fdy = front_pts[-1][1] - front_pts[0][1]
    bdx = back_pts[-1][0] - back_pts[0][0]
    bdy = back_pts[-1][1] - back_pts[0][1]
    if (fdx * bdx + fdy * bdy) < 0.0:
        return front_pts, tuple(reversed(back_pts))
    return front_pts, back_pts


def _polyline_point_at(pts: Sequence[tuple[float, float]], t: float) -> tuple[float, float]:
    """Evalúa un parámetro ``t in [0, 1]`` sobre una polilínea de 2 o 3 puntos."""
    tc = max(0.0, min(1.0, float(t)))
    if len(pts) <= 1:
        return pts[0] if pts else (0.0, 0.0)
    if len(pts) == 2:
        return _lerp_pt(pts[0], pts[1], tc)
    cum = [0.0]
    for i in range(len(pts) - 1):
        cum.append(cum[-1] + math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
    total = cum[-1]
    if total < 1e-9:
        return pts[0]
    target = tc * total
    for i in range(len(pts) - 1):
        if target <= cum[i + 1] or i == len(pts) - 2:
            seg = max(1e-9, cum[i + 1] - cum[i])
            return _lerp_pt(pts[i], pts[i + 1], max(0.0, min(1.0, (target - cum[i]) / seg)))
    return pts[-1]


def _polyline_project_param(pts: Sequence[tuple[float, float]], pt: tuple[float, float]) -> float:
    """Proyecta ``pt`` sobre una polilínea y devuelve el parámetro normalizado ``[0, 1]``."""
    if len(pts) < 2:
        return 0.0
    if len(pts) == 2:
        return _project_param_on_segment(pt, pts[0], pts[1])
    cum = [0.0]
    for i in range(len(pts) - 1):
        cum.append(cum[-1] + math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]))
    total = max(1e-9, cum[-1])
    best_d = float("inf")
    best_t = 0.0
    for i in range(len(pts) - 1):
        seg_t = _project_param_on_segment(pt, pts[i], pts[i + 1])
        proj = _lerp_pt(pts[i], pts[i + 1], seg_t)
        d = math.hypot(pt[0] - proj[0], pt[1] - proj[1])
        if d < best_d:
            best_d = d
            best_t = (cum[i] + seg_t * (cum[i + 1] - cum[i])) / total
    return max(0.0, min(1.0, best_t))


@dataclass
class SharedDividerCut:
    """Corte divisor compartido bit a bit entre dos plazas adyacentes."""

    t_front: float  # [0, 1] sobre front_rail_px
    t_back: float  # [0, 1] sobre back_rail_px
    observed: bool = True
    confidence_tier: ConfidenceTier = ConfidenceTier.HIGH


@dataclass(frozen=True)
class DividerEditOutcome:
    """Resultado de mover, insertar o eliminar un divisor compartido."""

    changed: bool
    divider_index: int | None
    snap_result: EdgeSnapResult | None
    message_es: str


class EditableRowModel:
    """Fila paramétrica con 2 rieles longitudinales y ``N+1`` divisores compartidos.

    Al exportar a ``SpaceProposal`` / ``ParkingSpace``, las plazas vecinas ``k-1``
    y ``k`` comparten exactamente los mismos vértices ``(pt_front_k, pt_back_k)``,
    eliminando micro-huecos y solapamientos.
    """

    def __init__(
        self,
        *,
        row_id: str,
        camera_id: str,
        reference_resolution: tuple[int, int],
        front_rail_px: tuple[tuple[float, float], tuple[float, float]],
        back_rail_px: tuple[tuple[float, float], tuple[float, float]],
        divider_cuts: Sequence[SharedDividerCut],
        id_prefix: str | None = None,
        min_stall_param_gap: float = 0.025,
    ) -> None:
        self.row_id = row_id
        self.id_prefix = id_prefix if id_prefix is not None else f"{row_id}_"
        self.camera_id = camera_id
        self.reference_resolution = reference_resolution
        f_pair = (
            (float(front_rail_px[0][0]), float(front_rail_px[0][1])),
            (float(front_rail_px[1][0]), float(front_rail_px[1][1])),
        )
        b_pair = (
            (float(back_rail_px[0][0]), float(back_rail_px[0][1])),
            (float(back_rail_px[1][0]), float(back_rail_px[1][1])),
        )
        f_pts, b_pts = _ensure_unswapped_rail_pair(f_pair, b_pair)
        self.front_rail_points_px: tuple[tuple[float, float], ...] = f_pts
        self.back_rail_points_px: tuple[tuple[float, float], ...] = b_pts
        self.min_stall_param_gap = max(0.005, float(min_stall_param_gap))
        self.divider_cuts: list[SharedDividerCut] = sorted(
            [
                SharedDividerCut(
                    t_front=max(0.0, min(1.0, float(c.t_front))),
                    t_back=max(0.0, min(1.0, float(c.t_back))),
                    observed=bool(c.observed),
                    confidence_tier=c.confidence_tier,
                )
                for c in divider_cuts
            ],
            key=lambda c: c.t_front,
        )
        if len(self.divider_cuts) < 2:
            self.divider_cuts = [
                SharedDividerCut(0.0, 0.0, observed=False, confidence_tier=ConfidenceTier.LOW),
                SharedDividerCut(1.0, 1.0, observed=False, confidence_tier=ConfidenceTier.LOW),
            ]

    @property
    def front_rail_px(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return (self.front_rail_points_px[0], self.front_rail_points_px[-1])

    @front_rail_px.setter
    def front_rail_px(self, value: tuple[tuple[float, float], tuple[float, float]]) -> None:
        self.front_rail_points_px = (
            (float(value[0][0]), float(value[0][1])),
            (float(value[1][0]), float(value[1][1])),
        )

    @property
    def back_rail_px(self) -> tuple[tuple[float, float], tuple[float, float]]:
        return (self.back_rail_points_px[0], self.back_rail_points_px[-1])

    @back_rail_px.setter
    def back_rail_px(self, value: tuple[tuple[float, float], tuple[float, float]]) -> None:
        self.back_rail_points_px = (
            (float(value[0][0]), float(value[0][1])),
            (float(value[1][0]), float(value[1][1])),
        )

    def band_polygon_px(self) -> list[tuple[float, float]]:
        return [*self.front_rail_points_px, *reversed(self.back_rail_points_px)]

    def center_px(self) -> tuple[float, float]:
        pts = self.band_polygon_px()
        return (
            sum(p[0] for p in pts) / max(1, len(pts)),
            sum(p[1] for p in pts) / max(1, len(pts)),
        )

    @classmethod
    def from_row_candidate(cls, candidate: DetectedRowCandidate, camera_id: str, resolution: tuple[int, int]) -> "EditableRowModel":
        """Construye un ``EditableRowModel`` exacto desde un ``DetectedRowCandidate``."""
        f_rail = candidate.front_rail_px
        b_rail = candidate.back_rail_px
        cuts: list[SharedDividerCut] = []

        if candidate.row_generation is not None and candidate.row_generation.accepted_dividers_px:
            for idx, (pt_f, pt_b) in enumerate(candidate.row_generation.accepted_dividers_px):
                tf = _project_param_on_segment(pt_f, f_rail[0], f_rail[1])
                tb = _project_param_on_segment(pt_b, b_rail[0], b_rail[1])
                cuts.append(
                    SharedDividerCut(
                        t_front=tf,
                        t_back=tb,
                        observed=idx < candidate.observed_divider_count,
                        confidence_tier=candidate.confidence_tier,
                    )
                )
        elif candidate.proposals:
            n = len(candidate.proposals)
            for i in range(n + 1):
                t = i / max(1, n)
                cuts.append(
                    SharedDividerCut(
                        t_front=t,
                        t_back=t,
                        observed=candidate.observed_divider_count > 0,
                        confidence_tier=candidate.confidence_tier,
                    )
                )

        # Limpiar parámetros casi duplicados.
        cuts.sort(key=lambda c: c.t_front)
        dedup: list[SharedDividerCut] = []
        for c in cuts:
            if not dedup or (c.t_front - dedup[-1].t_front >= 0.02 and c.t_back - dedup[-1].t_back >= 0.01):
                dedup.append(c)

        return cls(
            row_id=candidate.row_id,
            camera_id=camera_id,
            reference_resolution=resolution,
            front_rail_px=f_rail,
            back_rail_px=b_rail,
            divider_cuts=dedup,
        )

    def divider_endpoints_px(self, idx: int) -> tuple[tuple[float, float], tuple[float, float]]:
        c = self.divider_cuts[idx]
        pf = _polyline_point_at(self.front_rail_points_px, c.t_front)
        pb = _polyline_point_at(self.back_rail_points_px, c.t_back)
        return (pf, pb)

    def hit_test_divider(self, cursor_px: tuple[float, float], tol_px: float = 12.0) -> int | None:
        best_idx: int | None = None
        best_d = tol_px
        for i in range(len(self.divider_cuts)):
            pf, pb = self.divider_endpoints_px(i)
            d = _dist_point_to_segment(cursor_px, pf, pb)
            if d <= best_d:
                best_d = d
                best_idx = i
        return best_idx

    def hit_test_rail_handle(
        self,
        cursor_px: tuple[float, float],
        tol_px: float = 14.0,
    ) -> tuple[str, str] | None:
        handles = [
            ("front", "start", self.front_rail_px[0]),
            ("front", "end", self.front_rail_px[1]),
            ("front", "mid", _lerp_pt(self.front_rail_px[0], self.front_rail_px[1], 0.5)),
            ("back", "start", self.back_rail_px[0]),
            ("back", "end", self.back_rail_px[1]),
            ("back", "mid", _lerp_pt(self.back_rail_px[0], self.back_rail_px[1], 0.5)),
        ]
        for rail, handle, pt in handles:
            if math.hypot(cursor_px[0] - pt[0], cursor_px[1] - pt[1]) <= tol_px:
                return (rail, handle)
        return None

    def move_divider(
        self,
        divider_idx: int,
        cursor_img_px: tuple[float, float],
        *,
        detected_segments: Sequence[DetectedLineSegment] = (),
        snap_config: SnapConfig | None = None,
        zoom_scale: float = 1.0,
    ) -> DividerEditOutcome:
        """Desplaza el divisor ``divider_idx`` actualizando a la vez ambas plazas vecinas."""
        if not (0 <= divider_idx < len(self.divider_cuts)):
            return DividerEditOutcome(False, None, None, "Índice de divisor inválido.")

        c = self.divider_cuts[divider_idx]
        t_min = (
            self.divider_cuts[divider_idx - 1].t_front + self.min_stall_param_gap
            if divider_idx > 0
            else 0.0
        )
        t_max = (
            self.divider_cuts[divider_idx + 1].t_front - self.min_stall_param_gap
            if divider_idx < len(self.divider_cuts) - 1
            else 1.0
        )
        tb_min = (
            self.divider_cuts[divider_idx - 1].t_back + self.min_stall_param_gap
            if divider_idx > 0
            else 0.0
        )
        tb_max = (
            self.divider_cuts[divider_idx + 1].t_back - self.min_stall_param_gap
            if divider_idx < len(self.divider_cuts) - 1
            else 1.0
        )

        # Desplazamiento relativo conservando la inclinación proyectiva actual del divisor.
        cur_f, cur_b = self.divider_endpoints_px(divider_idx)
        cur_mid = (0.5 * (cur_f[0] + cur_b[0]), 0.5 * (cur_f[1] + cur_b[1]))
        dx = cursor_img_px[0] - cur_mid[0]
        dy = cursor_img_px[1] - cur_mid[1]
        cand_f = (cur_f[0] + dx, cur_f[1] + dy)
        cand_b = (cur_b[0] + dx, cur_b[1] + dy)

        snap_res: EdgeSnapResult | None = None
        if detected_segments:
            snap_res = compute_edge_snap(
                cand_f,
                cand_b,
                detected_segments,
                zoom_scale=zoom_scale,
                config=snap_config,
            )
            if snap_res.snapped:
                cand_f, cand_b = snap_res.p1_px, snap_res.p2_px

        tf = max(t_min, min(t_max, _polyline_project_param(self.front_rail_points_px, cand_f)))
        tb = max(tb_min, min(tb_max, _polyline_project_param(self.back_rail_points_px, cand_b)))
        c.t_front = tf
        c.t_back = tb
        c.observed = True
        c.confidence_tier = ConfidenceTier.HIGH
        snap_txt = " (ajustado a línea)" if (snap_res is not None and snap_res.snapped) else ""
        return DividerEditOutcome(
            changed=True,
            divider_index=divider_idx,
            snap_result=snap_res,
            message_es=f"Divisor {self.row_id}[{divider_idx}] actualizado{snap_txt}.",
        )

    def move_divider_endpoint(
        self,
        divider_idx: int,
        endpoint: str,
        cursor_img_px: tuple[float, float],
    ) -> DividerEditOutcome:
        """Mueve un extremo (``front``/``back``) o el divisor completo (``whole``)."""
        if not (0 <= divider_idx < len(self.divider_cuts)):
            return DividerEditOutcome(False, None, None, "Índice de divisor inválido.")
        ep = endpoint.strip().lower()
        if ep == "whole":
            return self.move_divider(divider_idx, cursor_img_px)
        c = self.divider_cuts[divider_idx]
        t_min = (
            self.divider_cuts[divider_idx - 1].t_front + self.min_stall_param_gap
            if divider_idx > 0
            else 0.0
        )
        t_max = (
            self.divider_cuts[divider_idx + 1].t_front - self.min_stall_param_gap
            if divider_idx < len(self.divider_cuts) - 1
            else 1.0
        )
        tb_min = (
            self.divider_cuts[divider_idx - 1].t_back + self.min_stall_param_gap
            if divider_idx > 0
            else 0.0
        )
        tb_max = (
            self.divider_cuts[divider_idx + 1].t_back - self.min_stall_param_gap
            if divider_idx < len(self.divider_cuts) - 1
            else 1.0
        )
        if ep == "front":
            c.t_front = max(t_min, min(t_max, _polyline_project_param(self.front_rail_points_px, cursor_img_px)))
        elif ep == "back":
            c.t_back = max(tb_min, min(tb_max, _polyline_project_param(self.back_rail_points_px, cursor_img_px)))
        else:
            return DividerEditOutcome(False, None, None, f"Extremo desconocido: {endpoint}.")
        c.observed = True
        c.confidence_tier = ConfidenceTier.HIGH
        return DividerEditOutcome(True, divider_idx, None, f"Extremo {ep} del divisor {divider_idx} ajustado.")

    def insert_divider_at(self, cursor_img_px: tuple[float, float]) -> int | None:
        """Inserta un nuevo divisor compartido partiendo la plaza bajo el cursor."""
        tf = _polyline_project_param(self.front_rail_points_px, cursor_img_px)
        tb = _polyline_project_param(self.back_rail_points_px, cursor_img_px)
        for i in range(len(self.divider_cuts) - 1):
            c0, c1 = self.divider_cuts[i], self.divider_cuts[i + 1]
            if c0.t_front + self.min_stall_param_gap < tf < c1.t_front - self.min_stall_param_gap:
                tb_clamped = max(
                    c0.t_back + self.min_stall_param_gap,
                    min(c1.t_back - self.min_stall_param_gap, tb),
                )
                new_cut = SharedDividerCut(
                    t_front=tf,
                    t_back=tb_clamped,
                    observed=True,
                    confidence_tier=ConfidenceTier.MEDIUM,
                )
                self.divider_cuts.insert(i + 1, new_cut)
                return i + 1
        return None

    def remove_divider(self, divider_idx: int) -> bool:
        """Elimina un divisor interior fusionando las dos plazas contiguas."""
        if not (0 < divider_idx < len(self.divider_cuts) - 1):
            return False
        self.divider_cuts.pop(divider_idx)
        return True

    def detach_space(self, stall_idx: int) -> ParkingSpace | None:
        """Separa una plaza individual de la fila compartida sin deformar las demás."""
        props = self.to_space_proposals()
        if not (0 <= stall_idx < len(props)):
            return None
        detached = props[stall_idx].space
        if not hasattr(self, "_detached_indices"):
            self._detached_indices: set[int] = set()
        self._detached_indices.add(stall_idx)
        return detached

    def set_stall_count_uniform(self, new_count: int) -> bool:
        """Reajusta el número de plazas de la fila de forma uniforme (útil cuando falta pintura)."""
        count = max(1, min(40, int(new_count)))
        self.divider_cuts = [
            SharedDividerCut(
                t_front=i / count,
                t_back=i / count,
                observed=False,
                confidence_tier=ConfidenceTier.MEDIUM,
            )
            for i in range(count + 1)
        ]
        if hasattr(self, "_detached_indices"):
            self._detached_indices.clear()
        return True

    def move_rail_handle(
        self,
        rail: str,
        handle: str,
        new_pt_px: tuple[float, float],
    ) -> bool:
        """Ajusta un extremo o desplaza un riel completo manteniendo todos los divisores."""
        nx, ny = float(new_pt_px[0]), float(new_pt_px[1])
        w, h = self.reference_resolution
        nx = max(0.0, min(float(w), nx))
        ny = max(0.0, min(float(h), ny))
        if rail == "front":
            p0, p1 = self.front_rail_px
            if handle == "start":
                self.front_rail_px = ((nx, ny), p1)
            elif handle == "end":
                self.front_rail_px = (p0, (nx, ny))
            else:
                mid = _lerp_pt(p0, p1, 0.5)
                dx, dy = nx - mid[0], ny - mid[1]
                self.front_rail_px = ((p0[0] + dx, p0[1] + dy), (p1[0] + dx, p1[1] + dy))
            return True
        if rail == "back":
            p0, p1 = self.back_rail_px
            if handle == "start":
                self.back_rail_px = ((nx, ny), p1)
            elif handle == "end":
                self.back_rail_px = (p0, (nx, ny))
            else:
                mid = _lerp_pt(p0, p1, 0.5)
                dx, dy = nx - mid[0], ny - mid[1]
                self.back_rail_px = ((p0[0] + dx, p0[1] + dy), (p1[0] + dx, p1[1] + dy))
            return True
        return False

    def translate(self, dx: float, dy: float) -> bool:
        """Desplaza toda la fila (ambos rieles y curvaturas) dentro del frame."""
        w, h = self.reference_resolution
        all_pts = [*self.front_rail_points_px, *self.back_rail_points_px]
        min_x = min(p[0] for p in all_pts)
        max_x = max(p[0] for p in all_pts)
        min_y = min(p[1] for p in all_pts)
        max_y = max(p[1] for p in all_pts)
        cdx = max(-min_x, min(float(w) - max_x, float(dx)))
        cdy = max(-min_y, min(float(h) - max_y, float(dy)))
        if abs(cdx) < 1e-4 and abs(cdy) < 1e-4:
            return False
        self.front_rail_points_px = tuple((p[0] + cdx, p[1] + cdy) for p in self.front_rail_points_px)
        self.back_rail_points_px = tuple((p[0] + cdx, p[1] + cdy) for p in self.back_rail_points_px)
        return True

    def move_rail(self, rail: str, delta_px: tuple[float, float]) -> bool:
        """Desplaza un límite completo (``front`` o ``back``) sin deformar sus divisores."""
        w, h = self.reference_resolution
        dx, dy = float(delta_px[0]), float(delta_px[1])
        old_f = self.front_rail_points_px
        old_b = self.back_rail_points_px
        if rail == "front":
            cand = tuple((max(0.0, min(float(w), p[0] + dx)), max(0.0, min(float(h), p[1] + dy))) for p in old_f)
            poly = Polygon([*cand, *reversed(old_b)])
            if not poly.is_valid or poly.area < 200.0:
                return False
            self.front_rail_points_px = cand
            return True
        if rail == "back":
            cand = tuple((max(0.0, min(float(w), p[0] + dx)), max(0.0, min(float(h), p[1] + dy))) for p in old_b)
            poly = Polygon([*old_f, *reversed(cand)])
            if not poly.is_valid or poly.area < 200.0:
                return False
            self.back_rail_points_px = cand
            return True
        return False

    def move_corner(self, corner_key: str, new_pt_px: tuple[float, float]) -> bool:
        """Mueve un extremo o punto de curvatura (``f0, f1, b0, b1, f_bend, b_bend``)."""
        w, h = self.reference_resolution
        nx = max(0.0, min(float(w), float(new_pt_px[0])))
        ny = max(0.0, min(float(h), float(new_pt_px[1])))
        f_list = list(self.front_rail_points_px)
        b_list = list(self.back_rail_points_px)

        if corner_key == "f0":
            f_list[0] = (nx, ny)
        elif corner_key == "f1":
            f_list[-1] = (nx, ny)
        elif corner_key == "b0":
            b_list[0] = (nx, ny)
        elif corner_key == "b1":
            b_list[-1] = (nx, ny)
        elif corner_key == "f_bend":
            if len(f_list) == 2:
                f_list.insert(1, (nx, ny))
            else:
                f_list[1] = (nx, ny)
        elif corner_key == "b_bend":
            if len(b_list) == 2:
                b_list.insert(1, (nx, ny))
            else:
                b_list[1] = (nx, ny)
        else:
            return False

        poly = Polygon([*f_list, *reversed(b_list)])
        if not poly.is_valid or poly.area < 200.0:
            return False
        self.front_rail_points_px = tuple(f_list)
        self.back_rail_points_px = tuple(b_list)
        return True

    def slant_dividers(self, delta_t: float) -> bool:
        """Inclina los divisores internos ajustando el desfase ``t_back - t_front``."""
        if len(self.divider_cuts) < 2:
            return False
        dt = float(delta_t)
        new_cuts: list[SharedDividerCut] = []
        for idx, c in enumerate(self.divider_cuts):
            if idx == 0 or idx == len(self.divider_cuts) - 1:
                new_tb = max(0.0, min(1.0, c.t_back + dt))
            else:
                new_tb = max(0.02, min(0.98, c.t_back + dt))
            new_cuts.append(SharedDividerCut(c.t_front, new_tb, observed=False, confidence_tier=ConfidenceTier.MEDIUM))
        # Asegurar orden monótono en ambos rieles.
        for i in range(1, len(new_cuts)):
            if new_cuts[i].t_back <= new_cuts[i - 1].t_back + self.min_stall_param_gap:
                new_cuts[i].t_back = min(1.0, new_cuts[i - 1].t_back + self.min_stall_param_gap)
        self.divider_cuts = new_cuts
        return True

    def flip_orientation(self) -> bool:
        """Intercambia frente y fondo manteniendo los divisores consistentes."""
        self.front_rail_points_px, self.back_rail_points_px = (
            self.back_rail_points_px,
            self.front_rail_points_px,
        )
        self.divider_cuts = [
            SharedDividerCut(c.t_back, c.t_front, observed=c.observed, confidence_tier=c.confidence_tier)
            for c in self.divider_cuts
        ]
        return True

    def set_stall_count_perspective(
        self,
        new_count: int,
        calibration: CameraCalibration | None = None,
    ) -> bool:
        """Redistribuye ``new_count`` plazas usando homografía fiable o reparto uniforme."""
        count = max(1, min(40, int(new_count)))
        if calibration is not None and calibration.is_valid:
            try:
                mapper = CoordinateMapper(calibration)
                f0, f1 = self.front_rail_px
                b0, b1 = self.back_rail_px
                pf0, pf1 = mapper.image_to_plane([f0, f1], frame_resolution=self.reference_resolution)
                pb0, pb1 = mapper.image_to_plane([b0, b1], frame_resolution=self.reference_resolution)
                plane_fs = [(pf0[0] + (i / count) * (pf1[0] - pf0[0]), pf0[1] + (i / count) * (pf1[1] - pf0[1])) for i in range(count + 1)]
                plane_bs = [(pb0[0] + (i / count) * (pb1[0] - pb0[0]), pb0[1] + (i / count) * (pb1[1] - pb0[1])) for i in range(count + 1)]
                img_fs = mapper.plane_to_image(plane_fs, frame_resolution=self.reference_resolution)
                img_bs = mapper.plane_to_image(plane_bs, frame_resolution=self.reference_resolution)
                ts_f = [_polyline_project_param(self.front_rail_points_px, p) for p in img_fs]
                ts_b = [_polyline_project_param(self.back_rail_points_px, p) for p in img_bs]
                if (
                    ts_f[0] < ts_f[-1]
                    and ts_b[0] < ts_b[-1]
                    and all(ts_f[i + 1] > ts_f[i] + 0.008 for i in range(count))
                    and all(ts_b[i + 1] > ts_b[i] + 0.008 for i in range(count))
                ):
                    self.divider_cuts = [
                        SharedDividerCut(ts_f[i], ts_b[i], observed=False, confidence_tier=ConfidenceTier.MEDIUM)
                        for i in range(count + 1)
                    ]
                    if hasattr(self, "_detached_indices"):
                        self._detached_indices.clear()
                    return True
            except CalibrationError:
                pass
        return self.set_stall_count_uniform(count)

    def to_space_proposals(self) -> list[SpaceProposal]:
        """Emite propuestas de plazas con vértices adyacentes idénticos (0 huecos, 0 solapes)."""
        detached = getattr(self, "_detached_indices", set())
        proposals: list[SpaceProposal] = []
        for i in range(len(self.divider_cuts) - 1):
            if i in detached:
                continue
            c0, c1 = self.divider_cuts[i], self.divider_cuts[i + 1]
            f0, b0 = self.divider_endpoints_px(i)
            f1, b1 = self.divider_endpoints_px(i + 1)
            ring_px = [f0, f1, b1, b0]
            poly = Polygon(ring_px)
            sev = ValidationSeverity.VALID if (poly.is_valid and poly.area >= 40.0) else ValidationSeverity.ERROR
            norm_pts = tuple(
                (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))
                for x, y in pixels_to_normalized(ring_px, self.reference_resolution)
            )
            both_obs = c0.observed and c1.observed
            origin = SpaceOrigin.OBSERVED if both_obs else SpaceOrigin.RECONSTRUCTED
            tier = (
                ConfidenceTier.LOW
                if sev == ValidationSeverity.ERROR
                else (ConfidenceTier.HIGH if both_obs else ConfidenceTier.MEDIUM)
            )
            conf = 0.85 if tier == ConfidenceTier.HIGH else (0.58 if tier == ConfidenceTier.MEDIUM else 0.20)
            sp = ParkingSpace(
                space_id=f"{self.id_prefix}{i + 1:02d}",
                camera_id=self.camera_id,
                polygon_normalized=norm_pts,
                reference_resolution=self.reference_resolution,
                enabled=True,
                origin=origin,
                notes="Generado con EditableRowModel (divisores compartidos).",
            )
            proposals.append(
                SpaceProposal(
                    space=sp,
                    status=ProposalStatus.INVALID if sev == ValidationSeverity.ERROR else ProposalStatus.PROPOSED,
                    confidence=conf,
                    generation_method="editable_shared_dividers",
                    validation_severity=sev,
                    notes_es=sp.notes,
                    confidence_tier=tier,
                    confidence_explanation_es="Divisores compartidos sin huecos ni solapamientos.",
                )
            )
        return proposals

    def to_parking_spaces(self) -> list[ParkingSpace]:
        return [p.space for p in self.to_space_proposals() if p.validation_severity != ValidationSeverity.ERROR]


@dataclass(frozen=True)
class SmartQuadResult:
    """Cuadrilátero proyectivo construido desde 1 arrastre con su restricción explícita."""

    corners_px: tuple[tuple[float, float], ...]  # TL, TR, BR, BL horario
    constraint_mode: str  # "homography" | "vanishing_points" | "2d_fallback"
    active_constraint_label_es: str
    is_valid: bool
    oblique_angle_deg: float
    orientation_offset_deg: float


def _intersect_lines_homog(
    l1: np.ndarray,
    l2: np.ndarray,
) -> tuple[float, float] | None:
    pt = np.cross(l1, l2)
    if abs(float(pt[2])) < 1e-8 or not np.all(np.isfinite(pt)):
        return None
    return (float(pt[0] / pt[2]), float(pt[1] / pt[2]))


class SmartProjectiveQuad:
    """Genera cuadriláteros coherentes con la perspectiva local a partir de 2 puntos."""

    def __init__(
        self,
        *,
        calibration: CameraCalibration | None = None,
        vp1_homog: tuple[float, float, float] | None = None,
        vp2_homog: tuple[float, float, float] | None = None,
        oblique_angle_deg: float = 90.0,
        orientation_offset_deg: float = 0.0,
    ) -> None:
        self.calibration = calibration
        self.mapper: CoordinateMapper | None = None
        if calibration is not None and calibration.is_valid:
            try:
                self.mapper = CoordinateMapper(calibration)
            except CalibrationError:
                self.mapper = None
        self.vp1_homog = vp1_homog
        self.vp2_homog = vp2_homog
        self.oblique_angle_deg = max(35.0, min(145.0, float(oblique_angle_deg)))
        self.orientation_offset_deg = float(orientation_offset_deg)

    def build_from_drag(
        self,
        anchor_px: tuple[float, float],
        opposite_px: tuple[float, float],
        resolution: tuple[int, int],
    ) -> SmartQuadResult:
        """Construye un cuadrilátero desde dos esquinas opuestas explicando la restricción."""
        if self.mapper is not None:
            try:
                pts_plane = self.mapper.image_to_plane(
                    [anchor_px, opposite_px], frame_resolution=resolution
                )
                p1 = np.asarray(pts_plane[0], dtype=np.float64)
                p2 = np.asarray(pts_plane[1], dtype=np.float64)
                theta = math.radians(self.orientation_offset_deg)
                u_dir = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
                alpha_rad = math.radians(self.orientation_offset_deg + self.oblique_angle_deg)
                v_dir = np.array([math.cos(alpha_rad), math.sin(alpha_rad)], dtype=np.float64)
                basis = np.column_stack((u_dir, v_dir))
                if abs(float(np.linalg.det(basis))) > 0.2:
                    delta_uv = np.linalg.solve(basis, p2 - p1)
                    c1 = p1
                    c2 = p1 + delta_uv[0] * u_dir
                    c3 = p2
                    c4 = p1 + delta_uv[1] * v_dir
                    img_corners = self.mapper.plane_to_image(
                        [
                            (float(c1[0]), float(c1[1])),
                            (float(c2[0]), float(c2[1])),
                            (float(c3[0]), float(c3[1])),
                            (float(c4[0]), float(c4[1])),
                        ],
                        frame_resolution=resolution,
                    )
                    poly = Polygon(img_corners)
                    if poly.is_valid and poly.area >= 25.0:
                        return SmartQuadResult(
                            corners_px=tuple(img_corners),
                            constraint_mode="homography",
                            active_constraint_label_es=(
                                f"Perspectiva: Homografía terrestre "
                                f"(α={self.oblique_angle_deg:.0f}°, rot={self.orientation_offset_deg:+.0f}°)"
                            ),
                            is_valid=True,
                            oblique_angle_deg=self.oblique_angle_deg,
                            orientation_offset_deg=self.orientation_offset_deg,
                        )
            except (CalibrationError, np.linalg.LinAlgError):
                pass

        if self.vp1_homog is not None and self.vp2_homog is not None:
            p1_h = np.array([anchor_px[0], anchor_px[1], 1.0], dtype=np.float64)
            p2_h = np.array([opposite_px[0], opposite_px[1], 1.0], dtype=np.float64)
            v1_h = np.asarray(self.vp1_homog, dtype=np.float64)
            v2_h = np.asarray(self.vp2_homog, dtype=np.float64)
            c2 = _intersect_lines_homog(np.cross(p1_h, v1_h), np.cross(p2_h, v2_h))
            c4 = _intersect_lines_homog(np.cross(p1_h, v2_h), np.cross(p2_h, v1_h))
            if c2 is not None and c4 is not None:
                corners = (anchor_px, c2, opposite_px, c4)
                poly = Polygon(corners)
                if poly.is_valid and poly.area >= 25.0:
                    return SmartQuadResult(
                        corners_px=corners,
                        constraint_mode="vanishing_points",
                        active_constraint_label_es="Perspectiva: Puntos de fuga V1/V2 (sin calibrar)",
                        is_valid=True,
                        oblique_angle_deg=self.oblique_angle_deg,
                        orientation_offset_deg=self.orientation_offset_deg,
                    )

        # Fallback 2D explícitamente etiquetado.
        x1, y1 = anchor_px
        x2, y2 = opposite_px
        corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        poly = Polygon(corners)
        return SmartQuadResult(
            corners_px=corners,
            constraint_mode="2d_fallback",
            active_constraint_label_es="Modo 2D sin perspectiva (calibre Etapa 2 para fuga real)",
            is_valid=bool(poly.is_valid and poly.area >= 25.0),
            oblique_angle_deg=self.oblique_angle_deg,
            orientation_offset_deg=self.orientation_offset_deg,
        )

    def drag_side(
        self,
        corners_px: Sequence[tuple[float, float]],
        side_idx: int,
        cursor_px: tuple[float, float],
        *,
        detected_segments: Sequence[DetectedLineSegment] = (),
        snap_config: SnapConfig | None = None,
        zoom_scale: float = 1.0,
    ) -> tuple[tuple[tuple[float, float], ...], EdgeSnapResult | None]:
        """Desplaza una arista completa conservando su orientación (con snap opcional)."""
        pts = list(corners_px)
        i0 = side_idx % 4
        i1 = (side_idx + 1) % 4
        p0, p1 = pts[i0], pts[i1]
        mid = _lerp_pt(p0, p1, 0.5)
        dx, dy = cursor_px[0] - mid[0], cursor_px[1] - mid[1]
        np0 = (p0[0] + dx, p0[1] + dy)
        np1 = (p1[0] + dx, p1[1] + dy)

        snap_res: EdgeSnapResult | None = None
        if detected_segments:
            snap_res = compute_edge_snap(
                np0, np1, detected_segments, zoom_scale=zoom_scale, config=snap_config
            )
            if snap_res.snapped:
                np0, np1 = snap_res.p1_px, snap_res.p2_px

        pts[i0] = np0
        pts[i1] = np1
        if not Polygon(pts).is_valid:
            return tuple(corners_px), snap_res
        return tuple(pts), snap_res


@dataclass(frozen=True)
class PerspectivePropagationResult:
    """Resultado de propagar ``+N`` plazas en el plano de referencia."""

    proposals: tuple[SpaceProposal, ...]
    count: int
    abstained: bool
    message_es: str


def propagate_quad_in_perspective(
    seed_quad_px: Sequence[tuple[float, float]],
    drag_target_px: tuple[float, float],
    *,
    calibration: CameraCalibration | None,
    camera_id: str,
    resolution: tuple[int, int],
    id_prefix: str = "PROP_",
    start_index: int = 1,
    max_count: int = 30,
) -> PerspectivePropagationResult:
    """Replica una plaza semilla en el **plano de referencia** y reproyecta con ``H^{-1}``.

    Prohibido sumar desplazamientos constantes en píxeles: el paso constante se
    calcula en el plano terrestre para garantizar acortamiento perspectivo real.
    """
    if len(seed_quad_px) != 4:
        return PerspectivePropagationResult(
            proposals=(),
            count=0,
            abstained=True,
            message_es="La propagación +N requiere un cuadrilátero semilla de 4 vértices.",
        )
    if calibration is None or not calibration.is_valid:
        return PerspectivePropagationResult(
            proposals=(),
            count=0,
            abstained=True,
            message_es=(
                "Abstención: no existe una calibración válida para propagar con "
                "acortamiento perspectivo real (complete la Etapa 2)."
            ),
        )

    try:
        mapper = CoordinateMapper(calibration)
        seed_plane = mapper.image_to_plane(seed_quad_px, frame_resolution=resolution)
        target_plane = mapper.image_to_plane([drag_target_px], frame_resolution=resolution)[0]
    except CalibrationError as exc:
        return PerspectivePropagationResult(
            proposals=(),
            count=0,
            abstained=True,
            message_es=f"Abstención por proyección degenerada: {exc}",
        )

    tl, tr, br, bl = [np.asarray(p, dtype=np.float64) for p in seed_plane]
    step_top = tr - tl
    step_bot = br - bl
    step_vec = 0.5 * (step_top + step_bot)
    step_len = float(np.linalg.norm(step_vec))
    if step_len < 1e-4:
        return PerspectivePropagationResult(
            proposals=(),
            count=0,
            abstained=True,
            message_es="La plaza semilla proyectada es degenerada en el plano.",
        )
    step_unit = step_vec / step_len
    seed_center = 0.25 * (tl + tr + br + bl)
    proj_dist = float(np.dot(np.asarray(target_plane) - seed_center, step_unit))
    sign = 1.0 if proj_dist >= 0.0 else -1.0
    n_count = max(0, min(max_count, int(round(abs(proj_dist) / step_len))))
    if n_count == 0:
        return PerspectivePropagationResult(
            proposals=(),
            count=0,
            abstained=False,
            message_es="Arrastre más allá de la plaza semilla para propagar +N.",
        )

    out: list[SpaceProposal] = []
    for k in range(1, n_count + 1):
        shift = (sign * k) * step_vec
        q_plane = [
            (float((tl + shift)[0]), float((tl + shift)[1])),
            (float((tr + shift)[0]), float((tr + shift)[1])),
            (float((br + shift)[0]), float((br + shift)[1])),
            (float((bl + shift)[0]), float((bl + shift)[1])),
        ]
        try:
            q_img = mapper.plane_to_image(q_plane, frame_resolution=resolution)
        except CalibrationError:
            break
        poly = Polygon(q_img)
        if not poly.is_valid or poly.area < 25.0:
            break
        norm_pts = tuple(
            (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))
            for x, y in pixels_to_normalized(q_img, resolution)
        )
        sp = ParkingSpace(
            space_id=f"{id_prefix}{start_index + k - 1:02d}",
            camera_id=camera_id,
            polygon_normalized=norm_pts,
            reference_resolution=resolution,
            enabled=True,
            origin=SpaceOrigin.RECONSTRUCTED,
            notes=f"Propagada en perspectiva (+{k}) desde plaza semilla en plano de referencia.",
        )
        out.append(
            SpaceProposal(
                space=sp,
                status=ProposalStatus.PROPOSED,
                confidence=0.58,
                generation_method="perspective_propagation",
                validation_severity=ValidationSeverity.VALID,
                notes_es=sp.notes,
                confidence_tier=ConfidenceTier.MEDIUM,
                confidence_explanation_es="Reproyectada desde paso constante en el plano del suelo.",
            )
        )

    return PerspectivePropagationResult(
        proposals=tuple(out),
        count=len(out),
        abstained=False,
        message_es=f"Se propagaron {len(out)} plazas con acortamiento perspectivo real.",
    )
