"""Respaldos verificables, manifiestos SHA-256, protección canónica y comparación de geometrías.

Este módulo garantiza que las configuraciones canónicas aprobadas
(``data/configurations/parking_005..010_geometry.yaml``) permanezcan intactas
durante la anotación semiautomática y las evaluaciones experimentales.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
from typing import Any

from shapely.geometry import Polygon

from app.calibration.calibration_models import CameraCalibration
from app.common.exceptions import GeometryError
from app.geometry.geometry_manager import (
    CameraGeometryConfig,
    load_camera_geometry,
    save_camera_geometry,
)
from app.geometry.parking_space import (
    GeometryValidationReport,
    GroundZone,
    ParkingSpace,
)

logger = logging.getLogger(__name__)

CANONICAL_CONFIG_DIR = Path("data/configurations")
CANONICAL_CONFIG_NAMES: frozenset[str] = frozenset(
    {
        "parking_005_geometry.yaml",
        "parking_006_geometry.yaml",
        "parking_007_geometry.yaml",
        "parking_008_geometry.yaml",
        "parking_009_geometry.yaml",
        "parking_010_geometry.yaml",
    }
)
DEFAULT_BACKUP_DIR = Path("outputs/stage2_semiauto_geometry/backups")
DEFAULT_MANIFEST_NAME = "baseline_157_manifest.json"


@dataclass(frozen=True)
class IntegrityVerificationResult:
    """Resultado de verificar los archivos canónicos contra un manifiesto SHA-256."""

    manifest_path: str
    is_intact: bool
    checked_files: int
    total_spaces: int
    total_zones: int
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModifiedSpaceDiff:
    """Detalle cuantitativo de un espacio modificado entre dos versiones."""

    space_id: str
    iou: float
    max_vertex_displacement_px: float
    area_delta_pct: float
    metadata_changed: bool


@dataclass(frozen=True)
class GeometryDiffReport:
    """Comparación estructurada entre la geometría original y una candidata."""

    camera_id: str
    original_count: int
    candidate_count: int
    intact_space_ids: tuple[str, ...]
    modified_spaces: tuple[ModifiedSpaceDiff, ...]
    added_space_ids: tuple[str, ...]
    removed_space_ids: tuple[str, ...]
    zones_intact: bool
    added_zone_ids: tuple[str, ...]
    removed_zone_ids: tuple[str, ...]
    modified_zone_ids: tuple[str, ...]
    calibration_intact: bool

    @property
    def preserves_all_original_spaces(self) -> bool:
        """``True`` solo si ningún espacio original fue eliminado ni modificado."""
        return len(self.removed_space_ids) == 0 and len(self.modified_spaces) == 0


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return _sha256_bytes(raw.encode("utf-8"))


def _space_hash_payload(space: ParkingSpace) -> dict[str, Any]:
    return {
        "space_id": space.space_id,
        "camera_id": space.camera_id,
        "enabled": bool(space.enabled),
        "origin": space.origin.value,
        "reference_resolution": [
            int(space.reference_resolution[0]),
            int(space.reference_resolution[1]),
        ],
        "polygon_normalized": [
            [round(float(x), 6), round(float(y), 6)]
            for x, y in space.polygon_normalized
        ],
    }


def _zone_hash_payload(zone: GroundZone) -> dict[str, Any]:
    return {
        "zone_id": zone.zone_id,
        "camera_id": zone.camera_id,
        "zone_type": zone.zone_type.value,
        "reference_resolution": [
            int(zone.reference_resolution[0]),
            int(zone.reference_resolution[1]),
        ],
        "polygon_normalized": [
            [round(float(x), 6), round(float(y), 6)]
            for x, y in zone.polygon_normalized
        ],
    }


def _calibration_hash_payload(cal: CameraCalibration | None) -> dict[str, Any] | None:
    if cal is None:
        return None
    return {
        "camera_id": cal.camera_id,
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
        "validation_image_points_normalized": [
            [round(float(x), 6), round(float(y), 6)]
            for x, y in cal.validation_image_points_normalized
        ],
        "validation_plane_points": [
            [round(float(x), 4), round(float(y), 4)]
            for x, y in cal.validation_plane_points
        ],
        "plane_spec": {
            "output_width": int(cal.plane_spec.output_width),
            "output_height": int(cal.plane_spec.output_height),
            "unit": cal.plane_spec.unit.value,
            "origin": cal.plane_spec.origin,
            "pixels_per_unit": round(float(cal.plane_spec.pixels_per_unit), 6),
        },
    }


def create_geometry_backup_manifest(
    config_paths: Sequence[str | Path],
    backup_dir: str | Path = DEFAULT_BACKUP_DIR,
    manifest_path: str | Path | None = None,
) -> Path:
    """Crea respaldos byte a byte y un manifiesto SHA-256 de archivos, espacios y zonas."""
    if not config_paths:
        raise GeometryError("Se requiere al menos un archivo YAML para generar el respaldo.")

    bdir = Path(backup_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    mpath = Path(manifest_path) if manifest_path is not None else bdir / DEFAULT_MANIFEST_NAME
    mpath.parent.mkdir(parents=True, exist_ok=True)

    files_meta: list[dict[str, Any]] = []
    total_spaces = 0
    total_zones = 0

    for raw_path in sorted((Path(p) for p in config_paths), key=lambda p: p.name):
        src = raw_path.resolve()
        if not src.is_file():
            raise GeometryError(f"Archivo de configuración no encontrado para respaldo: '{src}'.")

        dst = (bdir / src.name).resolve()
        shutil.copy2(src, dst)

        cfg = load_camera_geometry(src)
        file_hash = _sha256_file(src)
        backup_hash = _sha256_file(dst)
        if file_hash != backup_hash:
            raise GeometryError(f"Verificación de copia falló para '{src.name}'.")

        space_entries: dict[str, dict[str, Any]] = {}
        for sp in cfg.spaces:
            sp_payload = _space_hash_payload(sp)
            space_entries[sp.space_id] = {
                "polygon_sha256": _canonical_json_hash(sp_payload),
                "enabled": sp_payload["enabled"],
                "origin": sp_payload["origin"],
                "vertex_count": len(sp.polygon_normalized),
                "polygon_normalized": sp_payload["polygon_normalized"],
            }

        zone_entries: dict[str, dict[str, Any]] = {}
        for zn in cfg.zones:
            zn_payload = _zone_hash_payload(zn)
            zone_entries[zn.zone_id] = {
                "zone_sha256": _canonical_json_hash(zn_payload),
                "zone_type": zn_payload["zone_type"],
                "vertex_count": len(zn.polygon_normalized),
                "polygon_normalized": zn_payload["polygon_normalized"],
            }

        cal_payload = _calibration_hash_payload(cfg.calibration)
        cal_sha = _canonical_json_hash(cal_payload) if cal_payload is not None else None

        total_spaces += len(cfg.spaces)
        total_zones += len(cfg.zones)

        files_meta.append(
            {
                "camera_id": cfg.camera_id,
                "filename": src.name,
                "source_path": str(src),
                "backup_path": str(dst),
                "file_size_bytes": src.stat().st_size,
                "file_sha256": file_hash,
                "reference_resolution": [
                    int(cfg.reference_resolution[0]),
                    int(cfg.reference_resolution[1]),
                ],
                "calibration_sha256": cal_sha,
                "space_count": len(cfg.spaces),
                "zone_count": len(cfg.zones),
                "spaces": space_entries,
                "zones": zone_entries,
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_files": len(files_meta),
        "total_spaces": total_spaces,
        "total_zones": total_zones,
        "files": files_meta,
    }
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Respaldo y manifiesto creados | archivos=%d | espacios=%d | zonas=%d | manifiesto=%s",
        len(files_meta),
        total_spaces,
        total_zones,
        mpath,
    )
    return mpath


def verify_canonical_integrity(manifest_path: str | Path) -> IntegrityVerificationResult:
    """Verifica integridad byte a byte y estructural contra un manifiesto SHA-256."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        return IntegrityVerificationResult(
            manifest_path=str(mpath),
            is_intact=False,
            checked_files=0,
            total_spaces=0,
            total_zones=0,
            violations=(f"Manifiesto no encontrado: '{mpath}'.",),
        )

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    violations: list[str] = []
    checked_files = 0
    total_spaces = 0
    total_zones = 0

    for entry in manifest.get("files", []):
        src = Path(entry["source_path"])
        label = entry.get("filename", src.name)
        if not src.is_file():
            violations.append(f"[{label}] Archivo canónico faltante: '{src}'.")
            continue

        checked_files += 1
        actual_hash = _sha256_file(src)
        if actual_hash != entry["file_sha256"]:
            violations.append(
                f"[{label}] SHA-256 alterado (esperado={entry['file_sha256'][:12]}..., "
                f"actual={actual_hash[:12]}...)."
            )

        try:
            cfg = load_camera_geometry(src)
        except Exception as exc:
            violations.append(f"[{label}] Error al cargar YAML canónico: {exc}")
            continue

        total_spaces += len(cfg.spaces)
        total_zones += len(cfg.zones)

        expected_cal = entry.get("calibration_sha256")
        actual_cal_payload = _calibration_hash_payload(cfg.calibration)
        actual_cal = _canonical_json_hash(actual_cal_payload) if actual_cal_payload else None
        if actual_cal != expected_cal:
            violations.append(f"[{label}] Calibración modificada respecto al manifiesto.")

        expected_spaces: dict[str, dict[str, Any]] = entry.get("spaces", {})
        actual_spaces = {sp.space_id: sp for sp in cfg.spaces}
        for sp_id in sorted(set(expected_spaces) - set(actual_spaces)):
            violations.append(f"[{label}] Espacio eliminado: {sp_id}.")
        for sp_id in sorted(set(actual_spaces) - set(expected_spaces)):
            violations.append(f"[{label}] Espacio añadido inesperadamente: {sp_id}.")
        for sp_id in sorted(set(expected_spaces) & set(actual_spaces)):
            sp_hash = _canonical_json_hash(_space_hash_payload(actual_spaces[sp_id]))
            if sp_hash != expected_spaces[sp_id]["polygon_sha256"]:
                violations.append(f"[{label}] Espacio modificado: {sp_id}.")

        expected_zones: dict[str, dict[str, Any]] = entry.get("zones", {})
        actual_zones = {zn.zone_id: zn for zn in cfg.zones}
        for z_id in sorted(set(expected_zones) - set(actual_zones)):
            violations.append(f"[{label}] Zona eliminada: {z_id}.")
        for z_id in sorted(set(actual_zones) - set(expected_zones)):
            violations.append(f"[{label}] Zona añadida inesperadamente: {z_id}.")
        for z_id in sorted(set(expected_zones) & set(actual_zones)):
            z_hash = _canonical_json_hash(_zone_hash_payload(actual_zones[z_id]))
            if z_hash != expected_zones[z_id]["zone_sha256"]:
                violations.append(f"[{label}] Zona modificada: {z_id}.")

    return IntegrityVerificationResult(
        manifest_path=str(mpath),
        is_intact=len(violations) == 0,
        checked_files=checked_files,
        total_spaces=total_spaces,
        total_zones=total_zones,
        violations=tuple(violations),
    )


def is_protected_canonical_path(
    path: str | Path,
    canonical_dir: str | Path = CANONICAL_CONFIG_DIR,
) -> bool:
    """Determina si una ruta corresponde a una configuración canónica protegida."""
    target = Path(path).resolve()
    canon_root = Path(canonical_dir).resolve()
    if target.parent == canon_root and target.name in CANONICAL_CONFIG_NAMES:
        return True
    if target.parent == canon_root and target.is_file() and target.suffix.lower() in {".yaml", ".yml"}:
        return True
    return False


def resolve_safe_output_path(
    target_path: str | Path,
    *,
    allow_canonical_overwrite: bool = False,
    draft_dir: str | Path | None = None,
    canonical_dir: str | Path = CANONICAL_CONFIG_DIR,
) -> Path:
    """Impide sobrescribir accidentalmente configuraciones canónicas protegidas."""
    target = Path(target_path)
    if allow_canonical_overwrite or not is_protected_canonical_path(target, canonical_dir):
        return target

    if draft_dir is not None:
        safe_dir = Path(draft_dir)
        safe_dir.mkdir(parents=True, exist_ok=True)
        safe_path = safe_dir / f"{target.stem}_draft.yaml"
        logger.warning(
            "Ruta canónica protegida '%s'; redirigiendo guardado a borrador '%s'.",
            target,
            safe_path,
        )
        return safe_path

    raise GeometryError(
        f"La configuración canónica '{target}' está protegida contra sobrescritura accidental. "
        "Guarda en un borrador independiente o pasa allow_canonical_overwrite=True de forma explícita."
    )


def save_geometry_draft(
    config: CameraGeometryConfig,
    target_path: str | Path,
    *,
    allow_canonical_overwrite: bool = False,
    draft_dir: str | Path | None = None,
    canonical_dir: str | Path = CANONICAL_CONFIG_DIR,
    allow_warnings: bool = True,
    min_area_normalized: float = 1e-4,
) -> tuple[Path, GeometryValidationReport]:
    """Guarda una configuración en una ruta segura y devuelve ``(ruta_final, reporte)``."""
    safe_path = resolve_safe_output_path(
        target_path,
        allow_canonical_overwrite=allow_canonical_overwrite,
        draft_dir=draft_dir,
        canonical_dir=canonical_dir,
    )
    report = save_camera_geometry(
        config,
        safe_path,
        allow_warnings=allow_warnings,
        min_area_normalized=min_area_normalized,
    )
    return safe_path, report


def _polygons_match_norm(
    poly_a: Sequence[tuple[float, float]],
    poly_b: Sequence[tuple[float, float]],
    tol: float = 1e-7,
) -> bool:
    if len(poly_a) != len(poly_b):
        return False
    return all(
        abs(ax - bx) <= tol and abs(ay - by) <= tol
        for (ax, ay), (bx, by) in zip(poly_a, poly_b)
    )


def _compute_space_diff(
    orig: ParkingSpace,
    cand: ParkingSpace,
    resolution: tuple[int, int],
) -> ModifiedSpaceDiff:
    px_a = orig.to_pixel_polygon(resolution)
    px_b = cand.to_pixel_polygon(resolution)
    poly_a = Polygon(px_a)
    poly_b = Polygon(px_b)
    if not poly_a.is_valid:
        poly_a = poly_a.buffer(0)
    if not poly_b.is_valid:
        poly_b = poly_b.buffer(0)
    inter_area = float(poly_a.intersection(poly_b).area)
    union_area = float(poly_a.union(poly_b).area)
    iou = inter_area / union_area if union_area > 1e-9 else 0.0
    area_a = float(poly_a.area)
    area_b = float(poly_b.area)
    area_delta_pct = ((area_b - area_a) / area_a * 100.0) if area_a > 1e-9 else 0.0

    if len(px_a) == len(px_b):
        max_disp = max(
            ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
            for (ax, ay), (bx, by) in zip(px_a, px_b)
        )
    else:
        max_disp = max(
            min(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 for bx, by in px_b)
            for ax, ay in px_a
        )

    meta_changed = (
        orig.enabled != cand.enabled
        or orig.origin != cand.origin
        or orig.reference_resolution != cand.reference_resolution
    )
    return ModifiedSpaceDiff(
        space_id=orig.space_id,
        iou=iou,
        max_vertex_displacement_px=float(max_disp),
        area_delta_pct=float(area_delta_pct),
        metadata_changed=meta_changed,
    )


def compare_geometry_versions(
    original: CameraGeometryConfig,
    candidate: CameraGeometryConfig,
    tol_norm: float = 1e-7,
) -> GeometryDiffReport:
    """Compara dos versiones de geometría preservando detalle por espacio, zona y calibración."""
    orig_spaces = {s.space_id: s for s in original.spaces}
    cand_spaces = {s.space_id: s for s in candidate.spaces}

    intact_ids: list[str] = []
    modified: list[ModifiedSpaceDiff] = []
    added_ids = sorted(set(cand_spaces) - set(orig_spaces))
    removed_ids = sorted(set(orig_spaces) - set(cand_spaces))

    for sp_id in sorted(set(orig_spaces) & set(cand_spaces)):
        s_orig = orig_spaces[sp_id]
        s_cand = cand_spaces[sp_id]
        geom_same = _polygons_match_norm(
            s_orig.polygon_normalized, s_cand.polygon_normalized, tol=tol_norm
        )
        meta_same = (
            s_orig.enabled == s_cand.enabled
            and s_orig.origin == s_cand.origin
            and s_orig.reference_resolution == s_cand.reference_resolution
        )
        if geom_same and meta_same:
            intact_ids.append(sp_id)
        else:
            modified.append(
                _compute_space_diff(s_orig, s_cand, original.reference_resolution)
            )

    orig_zones = {z.zone_id: z for z in original.zones}
    cand_zones = {z.zone_id: z for z in candidate.zones}
    added_zones = sorted(set(cand_zones) - set(orig_zones))
    removed_zones = sorted(set(orig_zones) - set(cand_zones))
    modified_zones: list[str] = []
    for z_id in sorted(set(orig_zones) & set(cand_zones)):
        z_o, z_c = orig_zones[z_id], cand_zones[z_id]
        if (
            z_o.zone_type != z_c.zone_type
            or not _polygons_match_norm(
                z_o.polygon_normalized, z_c.polygon_normalized, tol=tol_norm
            )
        ):
            modified_zones.append(z_id)

    zones_intact = not added_zones and not removed_zones and not modified_zones

    cal_o = _calibration_hash_payload(original.calibration)
    cal_c = _calibration_hash_payload(candidate.calibration)
    calibration_intact = (
        (cal_o is None and cal_c is None)
        or (
            cal_o is not None
            and cal_c is not None
            and _canonical_json_hash(cal_o) == _canonical_json_hash(cal_c)
        )
    )

    return GeometryDiffReport(
        camera_id=original.camera_id,
        original_count=len(original.spaces),
        candidate_count=len(candidate.spaces),
        intact_space_ids=tuple(intact_ids),
        modified_spaces=tuple(modified),
        added_space_ids=tuple(added_ids),
        removed_space_ids=tuple(removed_ids),
        zones_intact=zones_intact,
        added_zone_ids=tuple(added_zones),
        removed_zone_ids=tuple(removed_zones),
        modified_zone_ids=tuple(modified_zones),
        calibration_intact=calibration_intact,
    )
