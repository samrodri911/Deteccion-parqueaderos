"""Servicio de Vista Superior / Homografía por cámara (Fase 6).

Utiliza directamente ``PerspectiveTransformer`` y ``diagnose_camera_calibration``
sin mezclar homografías independientes de distintas cámaras en un plano falso.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.api.schemas import (
    HomographyViewDTO,
    ProjectedSpaceHomographyDTO,
    ProjectedVehicleHomographyDTO,
    ProjectedZoneHomographyDTO,
)
from app.calibration.calibration_advisor import diagnose_camera_calibration
from app.calibration.coordinate_mapper import CoordinateMapper
from app.calibration.perspective_transform import PerspectiveTransformer
from app.common.enums import PlaneUnit
from app.common.exceptions import ParkingVisionError
from app.geometry.geometry_manager import load_camera_geometry
from app.services.persistence import CameraRecord
from app.services.source_service import encode_jpeg, extract_reference_frame

_STATUS_LABELS_ES = {
    "FREE": "Libre",
    "OCCUPIED": "Ocupado",
    "UNKNOWN": "Sin evidencia suficiente",
}


def build_homography_view(
    camera: CameraRecord,
    *,
    live_frame_bgr: np.ndarray | None = None,
    live_space_states: dict[str, dict[str, Any]] | None = None,
    live_tracked_vehicles: list[Any] | None = None,
    is_live_session: bool = False,
) -> tuple[HomographyViewDTO, bytes | None]:
    """Construye el DTO de Vista Superior y la imagen rectificada real de la cámara."""
    image_url = f"/api/cameras/{camera.camera_id}/homography-image.jpg"
    if not camera.geometry_yaml_path or not Path(camera.geometry_yaml_path).is_file():
        return (
            HomographyViewDTO(
                camera_id=camera.camera_id,
                camera_name=camera.name,
                has_valid_calibration=False,
                invalid_reason_es=(
                    "Esta cámara aún no tiene una calibración de perspectiva guardada. "
                    "Ve a Calibración y Espacios (Paso 2) para configurarla."
                ),
                rectified_image_url=image_url,
                is_live_session=is_live_session,
            ),
            None,
        )

    geom = load_camera_geometry(camera.geometry_yaml_path)
    if geom.calibration is None or not geom.calibration.is_valid:
        return (
            HomographyViewDTO(
                camera_id=camera.camera_id,
                camera_name=camera.name,
                has_valid_calibration=False,
                invalid_reason_es=(
                    "La calibración actual no es geométricamente válida para proyectar la vista superior. "
                    "Ábrela en Calibración y Espacios (Paso 2) para ajustarla."
                ),
                rectified_image_url=image_url,
                is_live_session=is_live_session,
            ),
            None,
        )

    cal = geom.calibration
    transformer = PerspectiveTransformer(cal)
    mapper = CoordinateMapper(cal)
    canvas_w, canvas_h = cal.plane_spec.canvas_size
    # Acotar tamaño máximo del canvas JPEG para mantener fluidez de red.
    max_dim = 1100
    if max(canvas_w, canvas_h) > max_dim:
        scale = max_dim / float(max(canvas_w, canvas_h))
        canvas_w = max(320, int(round(canvas_w * scale)))
        canvas_h = max(240, int(round(canvas_h * scale)))
    out_size = (canvas_w, canvas_h)

    frame_bgr = live_frame_bgr
    if frame_bgr is None:
        try:
            frame_bgr, _ = extract_reference_frame(camera.raw_source, camera.source_type, timestamp_sec=0.0)
        except ParkingVisionError:
            frame_bgr = None

    warped_jpeg: bytes | None = None
    if frame_bgr is not None:
        warped = transformer.warp_image(frame_bgr, output_size=out_size)
        warped_jpeg = encode_jpeg(warped, quality=84)

    diag = diagnose_camera_calibration(geom)
    diag_by_id = {sd.space_id: sd for sd in diag.space_diagnoses}

    quad_canvas = [
        (round(float(x), 2), round(float(y), 2))
        for x, y in (
            transformer.plane_point_to_canvas(pt, output_size=out_size)
            for pt in cal.plane_points
        )
    ]

    projected_spaces: list[ProjectedSpaceHomographyDTO] = []
    states_map = live_space_states or {}
    for sp in geom.spaces:
        try:
            canvas_poly = [
                (round(float(x), 2), round(float(y), 2))
                for x, y in transformer.project_polygon_to_canvas(
                    sp.polygon_normalized,
                    output_size=out_size,
                    camera_id=geom.camera_id,
                )
            ]
        except Exception:
            continue
        sd = diag_by_id.get(sp.space_id)
        gid = f"{camera.camera_id}:{sp.space_id}"
        st_info = states_map.get(gid) or states_map.get(sp.space_id)
        status = str(st_info["status"]) if st_info else "UNKNOWN"
        if status not in ("FREE", "OCCUPIED", "UNKNOWN"):
            status = "UNKNOWN"
        solidity = float(st_info["evidence_solidity_score"]) if st_info else None
        projected_spaces.append(
            ProjectedSpaceHomographyDTO(
                space_id=sp.space_id,
                global_space_id=gid,
                canvas_polygon_px=canvas_poly,
                status=status,  # type: ignore[arg-type]
                status_label_es=_STATUS_LABELS_ES[status],
                evidence_solidity_score=round(solidity, 3) if solidity is not None else None,
                projection_reliable=bool(sd.projection_reliable) if sd else True,
                outside_hull_ratio=round(float(sd.outside_hull_ratio), 3) if sd else 0.0,
                diagnosis_flags=[f.value for f in sd.flags] if sd else [],
                diagnosis_summary_es=sd.summary_es if sd else "Sin diagnóstico adicional.",
            )
        )

    projected_zones: list[ProjectedZoneHomographyDTO] = []
    for z in geom.zones:
        try:
            z_canvas = [
                (round(float(x), 2), round(float(y), 2))
                for x, y in transformer.project_polygon_to_canvas(
                    z.polygon_normalized,
                    output_size=out_size,
                    camera_id=geom.camera_id,
                )
            ]
        except Exception:
            continue
        projected_zones.append(
            ProjectedZoneHomographyDTO(
                zone_id=z.zone_id,
                zone_type=z.zone_type.value,
                label=z.label,
                canvas_polygon_px=z_canvas,
            )
        )

    projected_vehicles: list[ProjectedVehicleHomographyDTO] = []
    if live_tracked_vehicles:
        for tv in live_tracked_vehicles:
            try:
                bx1, by1, bx2, by2 = tv.bbox
                bc = (0.5 * (bx1 + bx2), by2)
                plane_pt = mapper.image_to_plane([bc], frame_resolution=tv.frame_resolution)[0]
                cx, cy = transformer.plane_point_to_canvas(plane_pt, output_size=out_size)
                if -50 <= cx <= canvas_w + 50 and -50 <= cy <= canvas_h + 50:
                    projected_vehicles.append(
                        ProjectedVehicleHomographyDTO(
                            track_id=int(tv.track_id),
                            vehicle_class=str(tv.class_name),
                            canvas_contact_px=(round(float(cx), 1), round(float(cy), 1)),
                        )
                    )
            except Exception:
                continue

    is_metric = cal.plane_spec.unit == PlaneUnit.METERS
    unit_label = "Escala en metros (verificada)" if is_metric else "Escala visual arbitraria (sin medidas físicas)"

    return (
        HomographyViewDTO(
            camera_id=camera.camera_id,
            camera_name=camera.name,
            has_valid_calibration=True,
            canvas_width=canvas_w,
            canvas_height=canvas_h,
            plane_unit=cal.plane_spec.unit.value,
            unit_label_es=unit_label,
            parallax_disclaimer_es=(
                "Representación rectificada del nivel del suelo. "
                "Los vehículos y objetos altos pueden verse estirados por perspectiva; "
                "las oclusiones físicas no se eliminan."
            ),
            rectified_image_url=image_url,
            calibration_quad_canvas_px=quad_canvas,
            spaces=projected_spaces,
            zones=projected_zones,
            projected_vehicles=projected_vehicles,
            recommendations_es=list(diag.recommendations_es),
            is_live_session=is_live_session,
        ),
        warped_jpeg,
    )
