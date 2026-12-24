# Decisiones Arquitectónicas — Fase 4 (Evaluación y Selección Multicámara)

Este documento registra la arquitectura, métricas, pesos, limitaciones y criterios de diseño de la Fase 4, cumpliendo `AGENTS.md` §14.8.

---

## 1. Principios de diseño

1. **Evaluación individual cámara-espacio:** cada par `(camera_id, local_space_id)` se evalúa de manera independiente. Ninguna cámara se selecciona globalmente para todo el parqueadero.
2. **Separación entre calidad de cámara y calidad de espacio:** `CameraGeneralQuality` mide las propiedades generales de la fuente (resolución, FPS, validez/error de calibración, nitidez, brillo, contraste y ruido del fotograma completo). `CameraSpaceEvaluation` mide específicamente qué tan bien puede observarse un espacio concreto desde esa cámara.
3. **Visibilidad geométrica vs visibilidad efectiva:** `VisibilityMetrics` diferencia explícitamente:
   - `fov_visible_ratio`: cobertura geométrica del polígono dentro del FOV `[0, 1]^2`.
   - `effective_visible_ratio_static`: cobertura restante tras descontar obstáculos estáticos declarados (`GroundZone`).
   - `effective_visible_ratio_mean`: superficie media realmente visible tras descontar también oclusiones dinámicas externas confirmadas.
4. **Cero penalizaciones duplicadas:** cada una de las 5 sub-puntuaciones evalúa un aspecto ortogonal:
   - `score_visibility`: cobertura FOV, borde, origen del polígono (`observed`/`reconstructed`/`ambiguous`) y calibración.
   - `score_occlusion`: oclusiones estáticas, dinámicas confirmadas y penalización suave por solapamientos ambiguos.
   - `score_perspective`: área en píxeles, lado mínimo y compresión aparente por perspectiva (`foreshortening_ratio`).
   - `score_image_quality`: nitidez (varianza Laplaciana), brillo, contraste, sobre/subexposición y ruido dentro del ROI.
   - `score_temporal_stability`: consistencia de nitidez, brillo y oclusión entre los fotogramas muestreados.
5. **Reutilización sin tocar Fases 1, 2 ni 3:** los únicos cambios previos consistieron en añadir `EvaluationError` en `app/common/exceptions.py`.

---

## 2. Pesos iniciales configurables (hipótesis)

Los pesos por defecto definidos en `data/configurations/multicamera_evaluation.example.yaml` son **hipótesis iniciales configurables**, no constantes validadas científicamente con ground truth multicámara:

| Factor | Peso inicial | Justificación técnica |
|---|---:|---|
| `visibility` | `0.30` | Sin cobertura geométrica suficiente en el FOV no existe observación confiable. |
| `occlusion` | `0.25` | Principal causa de falsos negativos en cámaras oblicuas reales. |
| `perspective` | `0.20` | Un cajón demasiado pequeño o muy comprimido dificulta distinguir vehículos. |
| `image_quality` | `0.15` | Nitidez, iluminación, contraste, exposición y ruido condicionan la detección. |
| `temporal_stability` | `0.10` | Penaliza cámaras con fluctuaciones frecuentes de brillo u oclusión. |

Todos los pesos y umbrales (`min_visible_ratio`, `min_selection_score`, `num_temporal_samples`, `require_valid_calibration`, `dynamic_occlusion_min_overlap`) se modifican vía YAML sin tocar el código.

---

## 3. Oclusiones estáticas, dinámicas y ambigüedades

- **Estáticas (`evaluate_static_occlusion`):** intersección exacta (Shapely `unary_union`) con zonas declaradas `ZoneType.OBSTACLE` y `ZoneType.AMBIGUOUS_AREA`. Nunca se inventan obstáculos no presentes en la configuración.
- **Dinámicas (`evaluate_frame_dynamic_occlusion`):** usa detecciones YOLO existentes como evidencia auxiliar. No clasifica automáticamente un vehículo como oclusor externo solo porque su `bottom_center` caiga fuera del espacio:
  - **Vehículo propio del espacio** (`mapper` válido y `contact_inside_ratio >= 0.50`): se excluye como oclusor externo.
  - **Oclusor externo confirmado** (`contact_inside_ratio <= 0.15` y en primer plano, o `y2 > space_y_max + 0.15 * space_h`): se contabiliza en `dynamic_occluded_ratio`.
  - **Solapamiento ambiguo**: cualquier otro solapamiento `>= min_overlap` sin evidencia suficiente se registra por separado (`ambiguous_overlap_ratio`) y recibe solo una penalización suave (`0.25 × ratio`).

---

## 4. Correspondencias multicámara y requisitos para cámaras MEVA

- **Nunca** se fusionan ni comparan dos espacios únicamente por compartir el mismo `space_id` local (p. ej. `A01`).
- Sin mapeo explícito, cada espacio recibe `global_space_id = "{camera_id}:{space_id}"` (`CorrespondenceType.SINGLE_CAMERA`).
- Para habilitar selección real entre varias cámaras sobre un mismo espacio físico, deben declararse entradas `space_mappings` en YAML (`PhysicalSpaceMapping` → `CorrespondenceType.EXPLICIT_SHARED`).
- Los videos `parking_005.avi` y `parking_006.mp4` corresponden a **parqueaderos físicos distintos** con planos independientes (`PlaneUnit.ARBITRARY`). Los videos `parking_001.avi`..`parking_004.avi` (MEVA) sí cubren zonas compartidas de un mismo campus y podrán incorporarse en el futuro calibrando sus geometrías en Fase 3 y declarando sus `space_mappings`.

---

## 5. Resultados reales (`outputs/phase4_audit/`)

Muestreo temporal uniforme (`num_temporal_samples=10`, inferencia YOLO auxiliar solo sobre los fotogramas muestreados):

- **`parking_005.avi` (25 espacios, `1920×1080`, `10` muestras):**
  - Niveles: `24` `excellent`, `1` `good` (`B08`: `0.74`).
  - Puntuación: mín `0.74`, media `0.93`, máx `0.98`.
  - Ejemplos representativos: `A04` despejado (`0.98`, efectiva `100%`) vs `B05` junto al poste (`0.93`, efectiva `91%`, `OBS_POLE` `9%`, `reconstructed`). `B03` (`41%`), `B07` (`53%`) y `B08` (`60%`) reflejaron oclusión dinámica real.
  - Tiempo medido: inferencia auxiliar `710.4 ms`, evaluación y selección `727.8 ms`.
- **`parking_006.mp4` (11 espacios, `1214×640`, `9` muestras válidas decodificadas):**
  - Niveles: `11` `excellent`.
  - Puntuación: mín `0.82`, media `0.90`, máx `0.98`.
  - Ejemplos representativos: `R01` primer plano (`0.97`, perspectiva `0.99`) vs `R08` fondo (`0.89`, perspectiva `0.66`, `reconstructed`). `L02` (`57%`) reflejó oclusión dinámica temporal por circulación.
  - Tiempo medido: inferencia auxiliar `160.3 ms`, evaluación y selección `264.7 ms`.

---

## 6. Limitaciones conocidas y preparación para Fase 5

- **Escenario multicámara real pendiente de calibración MEVA:** la competencia entre 2 y 3 cámaras sobre los mismos espacios físicos está validada mediante pruebas unitarias controladas (`tests/unit/test_camera_fusion.py`), claramente separadas de las métricas reales de `parking_005` y `parking_006`.
- **Oclusión dinámica sin profundidad 3D ni segmentación:** las bounding boxes 2D en vistas oblicuas pueden generar solapamientos ambiguos cuando los vehículos están muy próximos.
- **Sin clasificación de ocupación:** la Fase 4 **no** decide `FREE`/`OCCUPIED`/`UNKNOWN`; esa decisión pertenece a la **Fase 5 (motor inteligente de ocupación)**, que deberá consumir `CameraSelectionResult` y `CameraSpaceEvaluation` respetando la abstención (`has_reliable_camera == False` → `UNKNOWN`).
