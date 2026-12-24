# Decisiones Arquitectónicas — Fase 3 (Calibración, Perspectiva y Geometría)

Este documento registra las decisiones técnicas, convenciones y limitaciones de la Fase 3, cumpliendo `AGENTS.md` §14.8.

---

## 1. Convenciones explícitas de coordenadas y plano de referencia

Se introdujeron `CoordinateSystem` y `PlaneUnit` en `app/common/enums.py`:
- **`IMAGE_PIXELS`:** `(x, y)` en píxeles del fotograma original.
- **`IMAGE_NORMALIZED`:** `(x / width, y / height)` en `[0, 1] × [0, 1]`, **formato canónico de persistencia** para polígonos y puntos de calibración.
- **`REFERENCE_PLANE`:** `(X, Y)` sobre el plano del suelo calibrado por homografía.

**Especificación del plano de referencia (`ReferencePlaneSpec`):**
- `origin = "top_left"`: `(0, 0)` en la esquina superior izquierda.
- Orientación: eje `+X` hacia la derecha, eje `+Y` hacia abajo.
- Dimensiones de salida explícitas: `(output_width, output_height)`.
- Unidad: **`PlaneUnit.ARBITRARY`** por defecto cuando no existen referencias físicas medidas. Solo debe establecerse `PlaneUnit.METERS` cuando el usuario provea distancias reales medidas del suelo.

Si la resolución de entrada cambia manteniendo la relación de aspecto, `CoordinateMapper` reescala mediante composición diagonal cacheada (`H @ S`). Si cambia la relación de aspecto más de `aspect_ratio_tolerance` (1% por defecto), emite una advertencia explícita en `logging`.

---

## 2. Validación integral de homografía (no solo determinante)

`calibrate_camera()` en `app/calibration/camera_calibrator.py` valida:
1. Al menos 4 correspondencias finitas, sin duplicados y no colineales / con área de casco convexo positiva.
2. Matriz `H` 3×3 finita y no singular (`|det(H)| > 1e-12`).
3. Estabilidad numérica mediante número de condición `cond(H)` (advertencia `> 1e6`, error `> 1e8` configurables).
4. Existencia, finitud e identidad de `H_inv` (`H @ H_inv ≈ I`, tolerancia `1e-4`).
5. Ausencia de coordenadas homogéneas degeneradas o inversión de profundidad (`w <= 0` en los puntos de calibración).
6. Error de reproyección medio y máximo tanto en el plano como en la imagen (advertencia `> 5px`, error `> 15px` configurables).

> **Limitación fundamental:** una homografía relaciona únicamente **dos planos** (suelo ↔ imagen). No reconstruye geometría 3D, no corrige paralaje de objetos elevados (vehículos, postes, paredes) y no elimina oclusiones físicas. Los puntos de calibración deben pertenecer siempre al plano del suelo.

---

## 3. Polígonos normalizados y derivación dinámica

- `ParkingSpace` almacena únicamente `polygon_normalized` y `reference_resolution` (junto con `space_id`, `camera_id`, `enabled`).
- El polígono proyectado al plano de referencia **no se persiste** en YAML: se deriva siempre mediante `space.to_plane_polygon(mapper)`. Si cambia la calibración, todos los polígonos proyectados se actualizan automáticamente sin redibujar espacios.

---

## 4. Detección exacta de superposiciones y bordes compartidos

Con **Shapely** (`shapely==2.2.0`), `classify_polygon_contact()` distingue estrictamente:
- `DISJOINT`: sin contacto.
- `SHARED_VERTEX`: intersección de dimensión 0 (`Point`/`MultiPoint`, área 0) → **no** genera advertencia de superposición.
- `SHARED_EDGE`: intersección de dimensión 1 (`LineString`/`MultiLineString`, área 0) → **no** genera advertencia de superposición.
- `OVERLAP`: intersección con área estrictamente positiva (`area > area_eps`) → genera `OverlapWarning` reportando área de intersección y **porcentajes separados** respecto a A (`overlap_pct_a`) y respecto a B (`overlap_pct_b`).

`save_camera_geometry()` diferencia entre:
- **Errores bloqueantes** (impiden guardar): `<3` vértices, vértices repetidos, coordenadas no finitas o fuera de `[0, 1]`, polígono autointersecado/inválido, área cero o menor al mínimo, `space_id` duplicado.
- **Advertencias revisables** (permiten guardar con `allow_warnings=True` sin modificar ni fusionar polígonos): superposiciones reales y cercanía excesiva opcional.

**Limitación en bordes compartidos:** pequeñas imprecisiones de anotación manual (p. ej. 1–2 píxeles) entre dos espacios contiguos pueden convertir un borde compartido ideal en un micro-`OVERLAP` con área mínima. Se mitiga ajustando `overlap_area_eps` si corresponde, pero siempre conviene revisar las advertencias visuales.

---

## 5. Proyección de `TrackedVehicle` y separación de contratos

- **`TrackedVehicle` (Fase 2) no se modifica.**
- `CoordinateMapper.transform_vehicle(vehicle)` verifica:
  1. `calibration.is_valid`.
  2. Coincidencia exacta de `vehicle.camera_id == calibration.camera_id`.
  3. Validez de `vehicle.frame_resolution`.
- Proyecta **`vehicle.bottom_center`** (no `center`) al plano de referencia y retorna un `ProjectedVehicle` independiente conservando `track_id`, `camera_id`, `frame_id`, `timestamp`, `class_id`, `class_name`, `confidence`, `original_bbox`, `original_bottom_center`, `plane_position`, `plane_unit` y `within_plane_bounds`.

---

## 6. Herramienta de anotación y visualización

- Se eligió **OpenCV (`cv2.setMouseCallback`)** para `PolygonAnnotator` (`scripts/annotate_parking.py`) evitando dependencias GUI adicionales (KISS/YAGNI).
- `GeometryViewer` mantiene funciones puras de render en memoria (`render_spaces_overlay`, `render_top_down_view`) desacopladas de la lógica geométrica y probables sin GUI.

---

## 7. Preparación para la Fase 4

`analyze_vehicle_relations()` entrega objetos `VehicleSpaceRelation` con evidencia geométrica pura:
- `point_inside`, `point_on_boundary` (sobre el plano de referencia usando `bottom_center` proyectado).
- `distance_to_space`, `distance_to_center`.
- `bbox_intersection_area`, `bbox_space_iou`, `bbox_overlap_ratio` (complementarios, en píxeles de imagen).

Esta fase **no** clasifica todavía espacios como `FREE`, `OCCUPIED` ni `UNKNOWN`.

---

## 8. Auditoría visual y validación geométrica (Subfase 3.1)

Tras la revisión visual inicial de `outputs/phase3_eval/`, se identificaron y corrigieron:
1. **Validación fuera de muestra:** `calibrate_camera()` acepta ahora `validation_image_points` y `validation_plane_points` (exigiendo independencia real respecto a los puntos usados para estimar `H`) y advierte explícitamente cuando una calibración de 4 puntos no tiene validación independiente.
2. **Orientación y línea de horizonte:** se rechazan cuadriláteros cruzados ("moño"), cóncavos o reflejados (`_validate_quad_orientation_and_convexity`), y `_apply_homography` exige `w > 1e-9` (rechazando `w <= 0`). Se añadió `CoordinateMapper.try_transform_vehicle()` para omitir de forma segura vehículos sobre/detrás del horizonte.
3. **Visualización honesta:** `render_spaces_overlay()` aplica `addWeighted` antes de trazar contornos y etiquetas nítidas; `render_top_down_view()` no clipea etiquetas de vehículos fuera de rango sobre el mapa (los contabiliza como `fuera_vista=K` en la banda superior).
4. **Geometría real medida sobre líneas blancas del asfalto (`outputs/phase3_1_audit/`):**
   - `parking_005.avi` (`1920×1080`): bloque real `u0..u4` (4 cajones `A01..A04` con bordes compartidos), **6 puntos de validación independientes** (`u1, u2, u3`): error medio **`1.36 px`**, máximo **`3.59 px`**, `0` superposiciones.
   - `parking_006.mp4` (`1214×640`): fila izquierda vacía `l2..l0` (sin aceras elevadas), **2 puntos de validación independientes** (`l1`): error medio **`6.98 px`**, máximo **`9.09 px`** (advertencia honesta por pendiente/curvatura real de la calzada). Se delimitan únicamente los 3 cajones completamente visibles (`L01`, `L02`, `R01`), sin forzar plazas ocultas bajo vehículos.
   - El caso de prueba de superposición se separó en `outputs/phase3_1_audit/synthetic_overlap_test/`.
5. **Anotador interactivo (`PolygonAnnotator`):** ahora carga puntos de calibración existentes desde YAML, soporta selección (`Tab`/`Shift+clic`), eliminación de vértices (`u`/`Backspace`), cancelación (`x`), borrado (`d`), deshacer (`z`), vista previa con margen (`w`) e imágenes estáticas en `scripts/annotate_parking.py`. Verificado interactivamente en Windows.

---

## 9. Cobertura completa, origen de espacios y vista esquemática del suelo (Subfase 3.2)

Tras revisar los resultados de `outputs/phase3_1_audit/`, se amplió la cobertura y se corrigió la representación de la vista superior sin modificar las Fases 1 ni 2 (`app/camera/`, `app/processing/`, `app/detection/`, `app/tracking/`):

1. **Origen explícito de cada espacio (`SpaceOrigin`):** `ParkingSpace` incluye ahora `origin` (`observed`, `reconstructed`, `ambiguous`) y `notes` opcionales, persistidos en YAML con compatibilidad retroactiva. Ninguna geometría reconstruida por paralelismo o bajo vehículos se presenta como medición directa.
2. **Separación de zonas del suelo (`GroundZone` / `ZoneType`):** se modelan explícitamente carriles de circulación (`driving_lane`), andenes/jardineras (`sidewalk_curb`), obstáculos (`obstacle`, como la base del poste de luz en `parking_005`) y áreas ambiguas (`ambiguous_area`).
3. **Asistente geométrico flexible (`app/geometry/space_grid.py`):** `build_spaces_from_dividers()` y `generate_space_row()` permiten anchuras variables (`relative_widths`), divisores frontales/traseros independientes, proyección opcional con `CoordinateMapper` y edición posterior individual.
4. **Vista superior esquemática (`render_schematic_top_down_view`):** muestra únicamente el plano del suelo (polígono FOV proyectado, rejilla, zonas, espacios con borde sólido `observed` o discontinuo `*` `reconstructed`) y marcadores 2D de `bottom_center`, eliminando la deformación 3D de vehículos/objetos elevados. La vista warped se conserva como diagnóstico de pintura (`06_top_down_warped_paint_check.png`), con conmutador `t` en `PolygonAnnotator`.
5. **Resultados finales (`outputs/phase3_2_audit/`):**
   - `parking_005.avi` (`1920×1080`, canvas `1140×1090` unidades arbitrarias): **25 espacios** (`20` observados, `5` reconstruidos) en 4 filas (`A01..A09`, `B01..B08`, `C01..C06`, `D01..D02`), **4 zonas** (`LANE_NORTH`, `LANE_SOUTH`, `OBS_POLE`, `CURB_EAST_ISLAND`), `0` superposiciones, `21` bordes compartidos. Validación independiente multi-fila (6 puntos en A/B/C/D): error medio `7.74 px`, máximo `32.29 px` (deriva en zonas extremas de la fila D documentada). Los 3 vehículos seguidos proyectan dentro de sus espacios únicos: `#1 → D02`, `#2 → C06`, `#3 → C02` (`within_plane_bounds=True`).
   - `parking_006.mp4` (`1214×640`, canvas `1140×700` unidades arbitrarias): **10 espacios** (`4` observados, `6` reconstruidos): costado izquierdo `L01..L03` (sin invadir andén) y costado derecho diagonal `R01..R07` medidos con pendiente paralela `dy/dx = -0.233` sobre crestas blancas del plano rectificado, **3 zonas** (`LANE_CENTER`, `AMB_LEFT_FAR`, `AMB_RIGHT_FG`), `0` superposiciones, `7` bordes compartidos. Validación independiente en `l1`: error medio `6.98 px`, máximo `9.09 px`. Los 5 vehículos seguidos proyectan cada uno en un espacio único: `#4 → R01`, `#1 → R02`, `#2 → R03`, `#5 → R04`, `#3 → R07` (`within_plane_bounds=True`).
6. **Diagnóstico Fase 2 vs Fase 3 de vehículos no seguidos (en frame 0):**
   - `parking_005`: auto azul parcial en borde derecho — detectado por YOLO (`conf=0.352`), filtrado por ByteTrack (`new_track_thresh=0.60`, **Fase 2**). El auto plateado `#1` sí era seguido pero antes quedaba recortado por `output_height=760` (**Fase 3**, corregido con `1090`).
   - `parking_006`: auto parcial inferior derecho (`conf=0.484` en f0) y camioneta lejana izquierda (`conf=0.332` en f0) — detectados por YOLO pero filtrados por ByteTrack (`new_track_thresh=0.60`, **Fase 2**); auto oscuro detrás de `#5` ocluido en f0 (**Fase 2**).
