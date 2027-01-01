"""CLI para abrir un fotograma de referencia (video o imagen) y anotar calibración y espacios."""

import argparse
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.camera.camera_source import OpenCVCameraSource
from app.common.enums import SourceType
from app.common.models.camera import CameraConfig
from app.config.logging_config import setup_logging
from app.geometry.assistant_session import AssistantSession
from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.versioning import compare_geometry_versions, resolve_safe_output_path
from app.visualization.assistant_annotator import VisualAnnotationAssistant
from app.visualization.polygon_annotator import PolygonAnnotator

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _load_reference_image(source_path: str, camera_id: str, frame_index: int):
    path = Path(source_path)
    if path.suffix.lower() in _IMAGE_EXTENSIONS:
        image = cv2.imread(str(path))
        if image is None or image.size == 0:
            raise SystemExit(f"No se pudo leer la imagen de referencia: '{path}'.")
        return image

    cfg = CameraConfig(
        camera_id=camera_id,
        name=camera_id,
        source=source_path,
        source_type=SourceType.VIDEO_FILE,
    )
    with OpenCVCameraSource(cfg) as source:
        frame = None
        for _ in range(frame_index + 1):
            frame = source.read_frame()
            if frame is None:
                raise SystemExit(f"El video terminó antes del fotograma {frame_index}.")
        assert frame is not None
        return frame.image


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Herramienta interactiva OpenCV semiautomática para calibración y polígonos."
    )
    parser.add_argument("--source", required=True, help="Ruta de video local o imagen estática.")
    parser.add_argument("--camera-id", default="cam_01", help="ID de la cámara.")
    parser.add_argument("--output", required=True, type=Path, help="Ruta YAML de salida.")
    parser.add_argument("--load", type=Path, default=None, help="Cargar geometría existente para editar.")
    parser.add_argument("--frame-index", type=int, default=0, help="Índice del fotograma (solo videos).")
    parser.add_argument("--plane-width", type=int, default=900, help="Ancho de salida del plano de referencia.")
    parser.add_argument("--plane-height", type=int, default=600, help="Alto de salida del plano de referencia.")
    parser.add_argument(
        "--classic",
        action="store_true",
        help="Ejecuta el anotador clásico basado en atajos de teclado (PolygonAnnotator).",
    )
    parser.add_argument(
        "--draft-dir",
        type=Path,
        default=Path("outputs/stage3_assistant_redesign/drafts"),
        help="Directorio seguro de borradores si --output apunta a una configuración canónica.",
    )
    parser.add_argument(
        "--allow-overwrite-canonical",
        action="store_true",
        help="Permite explícitamente sobrescribir archivos canónicos en data/configurations/.",
    )
    args = parser.parse_args()

    setup_logging("INFO")
    ref_image = _load_reference_image(args.source, args.camera_id, args.frame_index)

    loaded = None
    initial_spaces = None
    initial_cal = None
    initial_zones = None
    if args.load is not None:
        loaded = load_camera_geometry(args.load)
        initial_spaces = loaded.spaces
        initial_cal = loaded.calibration
        initial_zones = loaded.zones  # Conserva GroundZones existentes.

    safe_output = resolve_safe_output_path(
        args.output,
        allow_canonical_overwrite=args.allow_overwrite_canonical,
        draft_dir=args.draft_dir,
    )

    if args.classic:
        annotator = PolygonAnnotator(
            reference_image=ref_image,
            camera_id=args.camera_id,
            output_yaml=safe_output,
            initial_spaces=initial_spaces,
            initial_calibration=initial_cal,
            initial_zones=initial_zones,
            plane_width=args.plane_width,
            plane_height=args.plane_height,
            allow_canonical_overwrite=args.allow_overwrite_canonical,
        )
        result = annotator.run()
    else:
        session = AssistantSession(
            reference_image=ref_image,
            camera_id=args.camera_id,
            output_yaml=safe_output,
            initial_spaces=initial_spaces or (),
            initial_calibration=initial_cal,
            initial_zones=initial_zones or (),
            plane_width=args.plane_width,
            plane_height=args.plane_height,
            allow_canonical_overwrite=args.allow_overwrite_canonical,
            draft_dir=args.draft_dir,
        )
        ui = VisualAnnotationAssistant(session)
        ui.run()
        result = session.build_geometry_config(include_pending=False)
    if loaded is not None:
        diff = compare_geometry_versions(loaded, result)
        print(
            f"[DIFF] cámara={diff.camera_id} | intactos={len(diff.intact_space_ids)} | "
            f"añadidos={len(diff.added_space_ids)} | modificados={len(diff.modified_spaces)} | "
            f"eliminados={len(diff.removed_space_ids)} | zonas_intactas={diff.zones_intact} | "
            f"cal_intacta={diff.calibration_intact}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
