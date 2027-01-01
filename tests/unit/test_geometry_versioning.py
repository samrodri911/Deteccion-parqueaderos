"""Pruebas unitarias para M0: respaldos verificables, SHA-256, protección canónica y diff."""

from pathlib import Path

import pytest

from app.common.exceptions import GeometryError
from app.geometry.geometry_manager import CameraGeometryConfig, save_camera_geometry
from app.geometry.parking_space import GroundZone, ParkingSpace, ZoneType
from app.geometry.versioning import (
    compare_geometry_versions,
    create_geometry_backup_manifest,
    is_protected_canonical_path,
    resolve_safe_output_path,
    save_geometry_draft,
    verify_canonical_integrity,
)


def _sample_config(camera_id: str = "cam_test") -> CameraGeometryConfig:
    return CameraGeometryConfig(
        camera_id=camera_id,
        reference_resolution=(1000, 500),
        spaces=[
            ParkingSpace(
                space_id="A01",
                camera_id=camera_id,
                polygon_normalized=((0.1, 0.2), (0.2, 0.2), (0.2, 0.4), (0.1, 0.4)),
                reference_resolution=(1000, 500),
            ),
            ParkingSpace(
                space_id="A02",
                camera_id=camera_id,
                polygon_normalized=((0.22, 0.2), (0.32, 0.2), (0.32, 0.4), (0.22, 0.4)),
                reference_resolution=(1000, 500),
            ),
        ],
        zones=[
            GroundZone(
                zone_id="LANE_1",
                camera_id=camera_id,
                zone_type=ZoneType.DRIVING_LANE,
                polygon_normalized=((0.05, 0.5), (0.95, 0.5), (0.95, 0.8), (0.05, 0.8)),
                reference_resolution=(1000, 500),
                label="Carril",
            )
        ],
    )


def test_backup_manifest_and_integrity_detection(tmp_path: Path) -> None:
    src = tmp_path / "parking_005_geometry.yaml"
    cfg = _sample_config("parking_005")
    save_camera_geometry(cfg, src)

    backup_dir = tmp_path / "backups"
    manifest_path = create_geometry_backup_manifest([src], backup_dir=backup_dir)
    assert manifest_path.is_file()
    assert (backup_dir / src.name).is_file()

    ok = verify_canonical_integrity(manifest_path)
    assert ok.is_intact is True
    assert ok.total_spaces == 2
    assert ok.total_zones == 1
    assert ok.violations == ()

    # Alterar un espacio debe ser detectado inmediatamente por SHA-256 y por estructura.
    modified = _sample_config("parking_005")
    modified.spaces[0] = ParkingSpace(
        space_id="A01",
        camera_id="parking_005",
        polygon_normalized=((0.11, 0.2), (0.21, 0.2), (0.21, 0.4), (0.11, 0.4)),
        reference_resolution=(1000, 500),
    )
    save_camera_geometry(modified, src)

    broken = verify_canonical_integrity(manifest_path)
    assert broken.is_intact is False
    assert any("SHA-256" in v for v in broken.violations)
    assert any("A01" in v for v in broken.violations)


def test_canonical_path_protection_and_draft_redirect(tmp_path: Path) -> None:
    canon_dir = tmp_path / "configurations"
    canon_dir.mkdir()
    canon_file = canon_dir / "parking_005_geometry.yaml"
    cfg = _sample_config("parking_005")
    save_camera_geometry(cfg, canon_file)

    assert is_protected_canonical_path(canon_file, canonical_dir=canon_dir) is True

    with pytest.raises(GeometryError):
        resolve_safe_output_path(canon_file, canonical_dir=canon_dir)

    draft_dir = tmp_path / "drafts"
    saved_path, _ = save_geometry_draft(
        cfg,
        canon_file,
        draft_dir=draft_dir,
        canonical_dir=canon_dir,
    )
    assert saved_path == draft_dir / "parking_005_geometry_draft.yaml"
    assert saved_path.is_file()

    # Una ruta no canónica se escribe directamente sin redirección.
    custom = tmp_path / "custom_out.yaml"
    assert resolve_safe_output_path(custom, canonical_dir=canon_dir) == custom


def test_compare_geometry_versions_reports_intact_added_modified_removed() -> None:
    orig = _sample_config("cam_diff")
    cand = CameraGeometryConfig(
        camera_id="cam_diff",
        reference_resolution=(1000, 500),
        spaces=[
            ParkingSpace(
                space_id="A01",
                camera_id="cam_diff",
                polygon_normalized=((0.105, 0.2), (0.205, 0.2), (0.205, 0.4), (0.105, 0.4)),
                reference_resolution=(1000, 500),
            ),
            ParkingSpace(
                space_id="A03",
                camera_id="cam_diff",
                polygon_normalized=((0.4, 0.2), (0.5, 0.2), (0.5, 0.4), (0.4, 0.4)),
                reference_resolution=(1000, 500),
            ),
        ],
        zones=list(orig.zones),
    )

    diff = compare_geometry_versions(orig, cand)
    assert diff.preserves_all_original_spaces is False
    assert diff.added_space_ids == ("A03",)
    assert diff.removed_space_ids == ("A02",)
    assert len(diff.modified_spaces) == 1
    assert diff.modified_spaces[0].space_id == "A01"
    assert diff.modified_spaces[0].max_vertex_displacement_px == pytest.approx(5.0, abs=0.05)
    assert diff.zones_intact is True
    assert diff.calibration_intact is True
