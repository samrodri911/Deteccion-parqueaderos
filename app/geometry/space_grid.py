"""Asistente geométrico flexible para construir filas de espacios individuales.

No fuerza dimensiones idénticas: permite anchuras relativas diferentes,
divisiones frontales/traseras independientes (cajones diagonales o irregulares)
y origen explícito (``OBSERVED`` / ``RECONSTRUCTED`` / ``AMBIGUOUS``) por espacio.
"""

from collections.abc import Sequence

from app.calibration.coordinate_mapper import CoordinateMapper, pixels_to_normalized
from app.common.exceptions import GeometryError
from app.geometry.parking_space import ParkingSpace, SpaceOrigin

Point2D = tuple[float, float]
Segment2D = tuple[Point2D, Point2D]


def _lerp_point(p0: Point2D, p1: Point2D, t: float) -> Point2D:
    return (p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t)


def _normalize_splits(
    count: int | None,
    relative_widths: Sequence[float] | None,
    explicit_splits: Sequence[float] | None,
    label: str,
) -> list[float]:
    if explicit_splits is not None:
        if len(explicit_splits) < 2:
            raise GeometryError(f"{label} requiere al menos 2 valores (recibidos: {len(explicit_splits)}).")
        splits = [float(v) for v in explicit_splits]
        for i in range(len(splits) - 1):
            if splits[i + 1] <= splits[i]:
                raise GeometryError(f"{label} debe ser estrictamente creciente: {splits}.")
        return splits

    if relative_widths is not None:
        if not relative_widths or any(w <= 0 for w in relative_widths):
            raise GeometryError(f"relative_widths inválidos: {relative_widths}.")
        total = float(sum(relative_widths))
        acc = 0.0
        splits = [0.0]
        for w in relative_widths:
            acc += float(w) / total
            splits.append(acc)
        splits[-1] = 1.0
        return splits

    if count is None or count < 1:
        raise GeometryError("Debe especificar count >= 1, relative_widths o splits explícitos.")
    return [i / float(count) for i in range(count + 1)]


def _expand_per_space(
    value: Sequence | object,
    expected_len: int,
    label: str,
) -> list:
    if isinstance(value, (str, SpaceOrigin)):
        return [value] * expected_len
    if isinstance(value, Sequence):
        if len(value) != expected_len:
            raise GeometryError(
                f"{label} debe tener longitud {expected_len} (recibida: {len(value)})."
            )
        return list(value)
    return [value] * expected_len


def build_spaces_from_dividers(
    camera_id: str,
    reference_resolution: tuple[int, int],
    divider_segments_px: Sequence[Segment2D],
    space_ids: Sequence[str],
    origins: Sequence[SpaceOrigin] | SpaceOrigin = SpaceOrigin.OBSERVED,
    notes_list: Sequence[str] | str = "",
) -> list[ParkingSpace]:
    """Construye espacios individuales contiguos a partir de segmentos divisores reales.

    Cada espacio ``k`` usa el par consecutivo ``divider_segments_px[k]`` y
    ``divider_segments_px[k + 1]`` (cada segmento es ``(front_pt, back_pt)``),
    permitiendo anchuras y orientaciones individuales distintas sin superposiciones.
    """
    n_spaces = len(divider_segments_px) - 1
    if n_spaces < 1:
        raise GeometryError("Se requieren al menos 2 segmentos divisores para crear 1 espacio.")
    if len(space_ids) != n_spaces:
        raise GeometryError(
            f"space_ids ({len(space_ids)}) debe coincidir con el número de espacios ({n_spaces})."
        )

    origin_values = _expand_per_space(origins, n_spaces, "origins")
    note_values = _expand_per_space(notes_list, n_spaces, "notes_list")

    spaces: list[ParkingSpace] = []
    for idx in range(n_spaces):
        f0, b0 = divider_segments_px[idx]
        f1, b1 = divider_segments_px[idx + 1]
        quad_px = [b0, b1, f1, f0]
        quad_norm = tuple(pixels_to_normalized(quad_px, reference_resolution))
        spaces.append(
            ParkingSpace(
                space_id=space_ids[idx],
                camera_id=camera_id,
                polygon_normalized=quad_norm,
                reference_resolution=reference_resolution,
                enabled=True,
                origin=origin_values[idx],
                notes=str(note_values[idx]),
            )
        )
    return spaces


def generate_space_row(
    camera_id: str,
    reference_resolution: tuple[int, int],
    front_rail_px: Segment2D,
    back_rail_px: Segment2D,
    count: int | None = None,
    prefix: str = "S",
    start_index: int = 1,
    mapper: CoordinateMapper | None = None,
    relative_widths: Sequence[float] | None = None,
    front_splits: Sequence[float] | None = None,
    back_splits: Sequence[float] | None = None,
    origins: Sequence[SpaceOrigin] | SpaceOrigin = SpaceOrigin.OBSERVED,
    notes_list: Sequence[str] | str = "",
) -> list[ParkingSpace]:
    """Asistente para crear una fila de espacios entre dos rieles (frontal y trasero).

    - Si se proporciona ``mapper``, interpola en el **plano de referencia** y
      reproyecta a píxeles de imagen (respetando la perspectiva real).
    - Permite anchuras desiguales (``relative_widths``) y orientaciones diagonales
      o ajustes individuales (``front_splits`` y ``back_splits`` independientes).
    """
    f_splits = _normalize_splits(count, relative_widths, front_splits, "front_splits")
    b_splits = _normalize_splits(count, relative_widths, back_splits, "back_splits")
    if len(f_splits) != len(b_splits):
        raise GeometryError(
            f"front_splits ({len(f_splits)}) y back_splits ({len(b_splits)}) deben tener la misma longitud."
        )

    n_spaces = len(f_splits) - 1
    if mapper is not None:
        if mapper.calibration.camera_id != camera_id:
            raise GeometryError(
                f"camera_id incompatible entre fila ('{camera_id}') y calibración "
                f"('{mapper.calibration.camera_id}')."
            )
        f0, f1 = mapper.image_to_plane([front_rail_px[0], front_rail_px[1]], reference_resolution)
        b0, b1 = mapper.image_to_plane([back_rail_px[0], back_rail_px[1]], reference_resolution)
        div_plane = [
            (_lerp_point(f0, f1, ft), _lerp_point(b0, b1, bt))
            for ft, bt in zip(f_splits, b_splits)
        ]
        flat_plane = [pt for seg in div_plane for pt in seg]
        flat_px = mapper.plane_to_image(flat_plane, reference_resolution)
        div_px: list[Segment2D] = [
            (flat_px[2 * i], flat_px[2 * i + 1]) for i in range(len(div_plane))
        ]
    else:
        f0, f1 = front_rail_px
        b0, b1 = back_rail_px
        div_px = [
            (_lerp_point(f0, f1, ft), _lerp_point(b0, b1, bt))
            for ft, bt in zip(f_splits, b_splits)
        ]

    space_ids = [f"{prefix}{start_index + i:02d}" for i in range(n_spaces)]
    return build_spaces_from_dividers(
        camera_id=camera_id,
        reference_resolution=reference_resolution,
        divider_segments_px=div_px,
        space_ids=space_ids,
        origins=origins,
        notes_list=notes_list,
    )
