"""Persistencia YAML legible para calibración y espacios por cámara."""

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any

import yaml

from app.calibration.calibration_models import CameraCalibration, ReferencePlaneSpec
from app.calibration.camera_calibrator import calibrate_camera
from app.common.enums import CoordinateSystem, PlaneUnit
from app.common.exceptions import CalibrationError, GeometryError
from app.geometry.parking_space import (
    GeometryValidationReport,
    GroundZone,
    ParkingSpace,
    SpaceOrigin,
    ZoneType,
)
from app.geometry.spatial_analyzer import validate_spaces

logger = logging.getLogger(__name__)


@dataclass
class CameraGeometryConfig:
    """Agrupa calibración opcional, espacios normalizados y zonas contextuales."""

    camera_id: str
    reference_resolution: tuple[int, int]
    calibration: CameraCalibration | None = None
    spaces: list[ParkingSpace] = field(default_factory=list)
    zones: list[GroundZone] = field(default_factory=list)


def save_camera_geometry(
    config: CameraGeometryConfig,
    yaml_path: str | Path,
    allow_warnings: bool = True,
    min_area_normalized: float = 1e-4,
) -> GeometryValidationReport:
    """Valida y guarda calibración y polígonos normalizados en YAML.

    Los polígonos proyectados al plano de referencia **no se guardan** porque
    son datos derivados que se recalculan automáticamente a partir de la
    calibración vigente.
    """
    report = validate_spaces(config.spaces, min_area_normalized=min_area_normalized)
    if not report.is_valid:
        details = "; ".join(issue.message for issue in report.errors)
        raise GeometryError(
            f"[{config.camera_id}] No se puede guardar geometría con errores: {details}"
        )
    if report.warnings:
        for warn in report.warnings:
            logger.warning("[%s] %s", config.camera_id, warn.message)
        if not allow_warnings:
            details = "; ".join(issue.message for issue in report.warnings)
            raise GeometryError(
                f"[{config.camera_id}] Guardado cancelado por advertencias: {details}"
            )

    payload: dict[str, Any] = {
        "camera_id": config.camera_id,
        "reference_resolution": [
            int(config.reference_resolution[0]),
            int(config.reference_resolution[1]),
        ],
        "coordinate_convention": (
            "Los polígonos y puntos de imagen se almacenan en coordenadas normalizadas "
            "[0, 1] respecto a reference_resolution. El plano de referencia proyectado "
            "se deriva al cargar a partir de la calibración."
        ),
    }

    if config.calibration is not None and config.calibration.is_valid:
        cal = config.calibration
        payload["calibration"] = {
            "reference_resolution": [
                int(cal.reference_resolution[0]),
                int(cal.reference_resolution[1]),
            ],
            "image_points_normalized": [
                [round(float(x), 6), round(float(y), 6)]
                for x, y in cal.image_points_normalized
            ],
            "plane_points": [
                [round(float(x), 4), round(float(y), 4)]
                for x, y in cal.plane_points
            ],
            "plane_spec": {
                "output_width": int(cal.plane_spec.output_width),
                "output_height": int(cal.plane_spec.output_height),
                "unit": cal.plane_spec.unit.value,
                "origin": cal.plane_spec.origin,
                "pixels_per_unit": float(cal.plane_spec.pixels_per_unit),
            },
            "notes": cal.notes,
        }
        if cal.validation_image_points_normalized and cal.validation_plane_points:
            payload["calibration"]["validation_image_points_normalized"] = [
                [round(float(x), 6), round(float(y), 6)]
                for x, y in cal.validation_image_points_normalized
            ]
            payload["calibration"]["validation_plane_points"] = [
                [round(float(x), 4), round(float(y), 4)]
                for x, y in cal.validation_plane_points
            ]

    payload["spaces"] = []
    for sp in config.spaces:
        sp_entry: dict[str, Any] = {
            "space_id": sp.space_id,
            "camera_id": sp.camera_id,
            "enabled": bool(sp.enabled),
            "origin": sp.origin.value,
            "reference_resolution": [
                int(sp.reference_resolution[0]),
                int(sp.reference_resolution[1]),
            ],
            "polygon_normalized": [
                [round(float(x), 6), round(float(y), 6)]
                for x, y in sp.polygon_normalized
            ],
        }
        if sp.notes:
            sp_entry["notes"] = sp.notes
        payload["spaces"].append(sp_entry)

    if config.zones:
        payload["zones"] = [
            {
                "zone_id": z.zone_id,
                "camera_id": z.camera_id,
                "zone_type": z.zone_type.value,
                "label": z.label,
                "reference_resolution": [
                    int(z.reference_resolution[0]),
                    int(z.reference_resolution[1]),
                ],
                "polygon_normalized": [
                    [round(float(x), 6), round(float(y), 6)]
                    for x, y in z.polygon_normalized
                ],
            }
            for z in config.zones
        ]

    path = Path(yaml_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)

    logger.info(
        "Geometría guardada | camera_id=%s | archivo=%s | espacios=%d | calibrada=%s | advertencias=%d",
        config.camera_id,
        path,
        len(config.spaces),
        config.calibration is not None and config.calibration.is_valid,
        len(report.warnings),
    )
    return report


def load_camera_geometry(yaml_path: str | Path) -> CameraGeometryConfig:
    """Carga espacios normalizados y recalcula la calibración desde YAML."""
    path = Path(yaml_path)
    if not path.is_file():
        raise GeometryError(f"Archivo de geometría no encontrado: '{path}'.")

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise GeometryError(f"Error al parsear YAML de geometría '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise GeometryError(f"El archivo '{path}' debe contener un diccionario raíz.")

    camera_id = raw.get("camera_id")
    res_raw = raw.get("reference_resolution")
    if not camera_id or not isinstance(res_raw, list) or len(res_raw) != 2:
        raise GeometryError(
            f"'{path}' requiere 'camera_id' y 'reference_resolution: [width, height]'."
        )
    ref_res = (int(res_raw[0]), int(res_raw[1]))

    calibration: CameraCalibration | None = None
    cal_raw = raw.get("calibration")
    if cal_raw is not None:
        if not isinstance(cal_raw, dict):
            raise CalibrationError(f"Sección 'calibration' inválida en '{path}'.")
        spec_raw = cal_raw.get("plane_spec", {})
        cal_res_raw = cal_raw.get("reference_resolution", list(ref_res))
        cal_res = (int(cal_res_raw[0]), int(cal_res_raw[1]))
        plane_spec = ReferencePlaneSpec(
            output_width=int(spec_raw["output_width"]),
            output_height=int(spec_raw["output_height"]),
            unit=PlaneUnit(str(spec_raw.get("unit", PlaneUnit.ARBITRARY.value)).lower()),
            origin=str(spec_raw.get("origin", "top_left")),
            pixels_per_unit=float(spec_raw.get("pixels_per_unit", 1.0)),
        )
        img_pts = [(float(p[0]), float(p[1])) for p in cal_raw["image_points_normalized"]]
        plane_pts = [(float(p[0]), float(p[1])) for p in cal_raw["plane_points"]]
        val_img_raw = cal_raw.get("validation_image_points_normalized")
        val_plane_raw = cal_raw.get("validation_plane_points")
        val_img_pts = (
            [(float(p[0]), float(p[1])) for p in val_img_raw] if val_img_raw else None
        )
        val_plane_pts = (
            [(float(p[0]), float(p[1])) for p in val_plane_raw] if val_plane_raw else None
        )
        calibration = calibrate_camera(
            camera_id=str(camera_id),
            reference_resolution=cal_res,
            image_points=img_pts,
            plane_points=plane_pts,
            plane_spec=plane_spec,
            input_coordinate_system=CoordinateSystem.IMAGE_NORMALIZED,
            notes=str(cal_raw.get("notes", "")),
            validation_image_points=val_img_pts,
            validation_plane_points=val_plane_pts,
        )

    spaces: list[ParkingSpace] = []
    for sp_raw in raw.get("spaces", []):
        sp_res_raw = sp_raw.get("reference_resolution", list(ref_res))
        origin_raw = str(sp_raw.get("origin", SpaceOrigin.OBSERVED.value)).lower()
        try:
            origin = SpaceOrigin(origin_raw)
        except ValueError as exc:
            raise GeometryError(
                f"Origen de espacio inválido '{origin_raw}' en '{sp_raw.get('space_id')}'."
            ) from exc
        spaces.append(
            ParkingSpace(
                space_id=str(sp_raw["space_id"]),
                camera_id=str(sp_raw.get("camera_id", camera_id)),
                polygon_normalized=tuple(
                    (float(p[0]), float(p[1])) for p in sp_raw["polygon_normalized"]
                ),
                reference_resolution=(int(sp_res_raw[0]), int(sp_res_raw[1])),
                enabled=bool(sp_raw.get("enabled", True)),
                origin=origin,
                notes=str(sp_raw.get("notes", "")),
            )
        )

    zones: list[GroundZone] = []
    for z_raw in raw.get("zones", []):
        z_res_raw = z_raw.get("reference_resolution", list(ref_res))
        z_type_raw = str(z_raw["zone_type"]).lower()
        try:
            z_type = ZoneType(z_type_raw)
        except ValueError as exc:
            raise GeometryError(
                f"zone_type inválido '{z_type_raw}' en zona '{z_raw.get('zone_id')}'."
            ) from exc
        z_poly = tuple((float(p[0]), float(p[1])) for p in z_raw["polygon_normalized"])
        if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in z_poly):
            raise GeometryError(
                f"Zona '{z_raw.get('zone_id')}' tiene vértices fuera de [0, 1]."
            )
        zones.append(
            GroundZone(
                zone_id=str(z_raw["zone_id"]),
                camera_id=str(z_raw.get("camera_id", camera_id)),
                zone_type=z_type,
                polygon_normalized=z_poly,
                reference_resolution=(int(z_res_raw[0]), int(z_res_raw[1])),
                label=str(z_raw.get("label", "")),
            )
        )

    return CameraGeometryConfig(
        camera_id=str(camera_id),
        reference_resolution=ref_res,
        calibration=calibration,
        spaces=spaces,
        zones=zones,
    )
