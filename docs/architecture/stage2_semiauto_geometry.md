# Etapa 2 — Calibración y Geometría Semiautomática (`M0`–`M6`)

## 1. Arquitectura general

La Etapa 2 evoluciona el anotador manual de la Fase 3 a una herramienta **semiautomática supervisada por el usuario**, manteniendo **100 % desacoplados** los contratos de las Fases 1, 2, 4 y 5 y protegiendo las 6 configuraciones canónicas (`data/configurations/parking_005..010_geometry.yaml`, **157 polígonos manuales** y **10 `GroundZone`s**).

| Módulo | Archivo | Responsabilidad |
|---|---|---|
| `M0` Protección y versionado | `app/geometry/versioning.py` | Respaldos byte a byte, manifiesto SHA-256 (`baseline_157_manifest.json`), bloqueo de sobrescritura canónica, redirección a borradores y `compare_geometry_versions`. |
| `M1` Anotador interactivo y Viewport | `app/visualization/viewport.py`, `app/visualization/polygon_annotator.py`, `app/visualization/geometry_viewer.py`, `scripts/annotate_parking.py` | Zoom centrado en cursor / pan biyectivo (`Viewport2D`), arrastre de vértices y lados, inserción/borrado de vértices, Undo/Redo, copy/paste/duplicate, caché por `_geometry_revision` y corrección de `--load` para conservar `loaded.zones`. |
| `M2` Detección de líneas | `app/geometry/line_detector.py` | `LSD` (principal, con realce `CLAHE + Top-Hat` opcional) y `Canny + HoughLinesP` / `hybrid`, fusión colineal con tope previo `max(1200, max_segments*2)` e intersecciones transversales. |
| `M3` Generador semiautomático de filas | `app/geometry/row_generator.py` | Propuestas de filas por banda (`propose_row_from_band`) con profundidad local en perspectiva, poda de divisores internos espurios, relleno con homografía confiable o ley proyectiva 1D, abstención honesta y propagación desde semillas (`propose_neighbors_from_seeds`). Todas nacen en `ProposalStatus.PROPOSED`. |
| `M4` Snapping inteligente | `app/geometry/snapping.py` | Tolerancia dependiente del zoom (`tolerance_screen_px / zoom_scale`), prioridad a vértices/intersecciones/proyecciones/rieles y guarda antideformación (`micro_edge_prevented`, `self_intersection_prevented`). |
| `M5` Validador geométrico | `app/geometry/geometry_validator.py` | Validación configurable en 4 niveles (`ERROR`, `WARNING`, `INFO`, `VALID`) sin mutar jamás los polígonos. Diferencia vértices idénticos (`< 0.25 px`, `ERROR`) de microvértices por doble clic (`0.25..2.5 px`, `WARNING`). |
| `M6` Asesor de calibración | `app/calibration/calibration_advisor.py` | 7 diagnósticos ortogonales e independientes (`INSUFFICIENT_EFFECTIVE_RESOLUTION`, `OUTSIDE_CALIBRATION_HULL`, `HOMOGRAPHY_EXTRAPOLATION`, `INSUFFICIENT_OR_POORLY_DISTRIBUTED_CALIBRATION`, `HIGH_REPROJECTION_ERROR`, `COMPRESSED_PERSPECTIVE_OR_DISTORTION`, `VALID_GEOMETRY_NO_ISSUES`), vectores de reproyección y helper `is_region_projection_reliable`. |

## 2. Guía rápida de uso

```powershell
.\.venv\Scripts\python.exe scripts\annotate_parking.py `
  --source "videos parking/videos parking/parking_005.avi" `
  --camera-id parking_005 `
  --load "data/configurations/parking_005_geometry.yaml" `
  --output "data/configurations/parking_005_geometry.yaml"
```

Por defecto, si `--output` apunta a una configuración canónica protegida, el CLI redirige el guardado a `outputs/stage2_semiauto_geometry/drafts/<nombre>_draft.yaml` y muestra un resumen `compare_geometry_versions` al cerrar. Solo `--allow-overwrite-canonical` habilita explícitamente sobrescribir archivos canónicos.

### Controles interactivos

- **Rueda del ratón / `+` / `-` / `0`:** zoom centrado en cursor (`1.0x..8.0x`) y reinicio de vista.
- **Botón central (arrastrar):** pan fluido sobre la imagen ampliada.
- **`m`:** alternar submodo `DRAW` <-> `EDIT` (en `EDIT` puedes arrastrar vértices o lados y hacer `Ctrl+clic derecho` sobre un vértice para eliminarlo).
- **`i`:** insertar un vértice nuevo sobre la arista más cercana del polígono seleccionado.
- **`z` / `y`:** Undo / Redo completo.
- **`Ctrl+C` / `p` / `D`:** copiar espacio, pegar copia como `PROPOSED` o propagar un espacio vecino (`M3`).
- **`l` / `L`:** mostrar/ocultar líneas `M2` (cacheadas) / alternar `LSD` <-> `HoughLinesP`.
- **`g`:** activar/desactivar snapping inteligente `M4` con previsualización.
- **`r`:** modo asistente de fila `M3` (4 clics: 2 riel frontal, 2 riel trasero).
- **`a` / `A` / `x`:** aceptar propuesta seleccionada, aceptar en lote o cancelar/rechazar propuesta.
- **`v`:** overlay de validación `M5` y mediciones de longitudes/ángulos en HUD.
- **`h`:** overlay del asesor de calibración `M6` (convex hull y vectores de reproyección).
- **`k` / `t` / `w`:** modo calibración / alternar vista superior (`schematic`/`warped`) / previsualizar.
- **`s` / `q`:** guardar borrador YAML seguro / salir.

## 3. Nota técnica sobre OpenCV `5.1.0.95` (LSD)

En `opencv-python==5.1.0.95`, `cv2.createLineSegmentDetector(...).detect(gray)[0]` retorna un array 2D de forma **`(N, 4)`** (en lugar de la forma 3D `(N, 1, 4)` de OpenCV 4.x). El primer benchmark exploratorio de solo lectura lanzado durante el diagnóstico falló con código `1` (`IndexError: too many indices for array: array is 2-dimensional, but 3 were indexed`) al intentar indexar `arr[:, 0, :]`. No se modificó ningún archivo en aquel intento y `app/geometry/line_detector.py` lo resuelve de forma compatible con ambas versiones mediante `_normalize_lines_array()` (`arr.reshape(-1, 4)`).

## 4. Limitaciones conocidas

- **Textura de asfalto mojado y bordes de vehículos (`parking_009`, `parking_008`):** `LSD` y `HoughLinesP` no distinguen semánticamente líneas pintadas de parabrisas, capós o grietas húmedas, lo que puede generar sobre-subdivisión en filas muy ocluidas. Por ello todas las geometrías generadas nacen en `PROPOSED` para revisión humana.
- **Puntos de validación independientes (`M6`):** `parking_007`, `008`, `009` y `010` siguen teniendo 4 puntos de calibración sin puntos independientes de validación fuera de muestra.
- **Cobertura del convex hull:** `134/157` espacios quedan parcial o totalmente fuera del convex hull actual de calibración; esto **no** invalida el polígono 2D original, pero impide usar la homografía como interpolación exacta en esas regiones (`M3` recurre entonces a progresión proyectiva 1D).

## 5. Mejora de precisión del detector de líneas (Bloques 1 y 2)

El módulo [line_filtering.py](../../app/geometry/line_filtering.py) añade tres capas modulares, adaptativas y no destructivas:

1. **Filtrado espacial (`SearchROI` + `GroundZone`s erosionadas):**
   - Las `SearchROI` son independientes por cámara (`o` para crear desde el polígono abierto actual `>= 3` vértices, `O` para limpiar sin alterar `spaces` ni `zones`).
   - Las `GroundZone`s excluidas (`DRIVING_LANE`, `SIDEWALK_CURB`, `OBSTACLE`) se erosionan hacia adentro (`zone_boundary_erosion_ratio_of_diag=0.007`, piso `6.0 px`) para preservar los extremos de divisiones reales limítrofes.
2. **Perfil fotométrico transversal adaptativo (sobre luminancia cruda, sin CLAHE):**
   - El ruido local $\sigma$ se mide **por lado** para que la altura de un escalón no infle la varianza.
   - Solo se descartan grietas oscuras inequívocas (`DARK_CRACK_OR_JOINT`) y escalones unilaterales puros (`ASYMMETRIC_STEP_EDGE`). Las líneas desgastadas/sombreadas se conservan como `FAINT_OR_AMBIGUOUS`.
   - Reconstrucción conservadora de fragmentos interrumpidos (`max_bridge_gap_diag_ratio=0.042`, `max_bridge_gap_length_mult=1.6` usando la longitud original del segmento ancla para evitar encadenamiento bola de nieve).
3. **Familias proyectivas $\mathbb{P}^2$, Programación Dinámica 1D y confianza heurística:**
   - `extract_perspective_line_families` usa RANSAC + SVD ponderado con tolerancia angular adaptativa a la longitud del segmento, eliminando la regla global `ang ≈ 0° -> ROW_RAIL`.
   - `row_generator.py` combina `photometric_score`, `span_score`, `anchor_score` (suave, no obligatorio), `vp_score` y `continuity_score`, estima el paso fundamental robusto con razón perpendicular ancho/profundidad, limita la pendiente del modelo lineal de perspectiva y resuelve la cadena óptima de divisores con DP 1D (preservando plazas irregulares en `[0.68×, 1.55×]`).
   - Cada propuesta emite `ConfidenceTier` (`HIGH`/`MEDIUM`/`LOW`, **heurístico, no probabilístico**) con `confidence_breakdown` y `confidence_explanation_es`. Las geometrías inválidas siempre quedan limitadas a `INVALID` / `LOW` (`conf <= 0.20`).
   - `DetectedLineSegment.temporal_score: float | None = None` queda preparado para una futura integración temporal (actualmente **no implementada**).
