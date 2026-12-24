# AGENTS.md — Sistema Inteligente de Detección de Espacios en Parqueaderos

> **Documento rector del proyecto.**
>
> Este archivo establece el contexto, los objetivos, la arquitectura, las decisiones técnicas, las reglas de implementación y los estándares de calidad que deben respetar todos los agentes y desarrolladores que trabajen en este repositorio.
>
> Ninguna implementación debe contradecir estas directrices sin una justificación técnica y autorización explícita.

---

# 1. CONTEXTO GENERAL DEL PROYECTO

## 1.1. Descripción

El proyecto consiste en desarrollar un sistema inteligente de visión artificial capaz de detectar, analizar y determinar la disponibilidad de espacios de parqueo en parqueaderos reales.

El objetivo principal es facilitar el estacionamiento de vehículos, especialmente durante las horas pico, proporcionando información confiable y actualizada sobre los espacios disponibles.

El sistema utilizará cámaras de vigilancia convencionales instaladas en diferentes posiciones y alturas dentro del parqueadero.

**IMPORTANTE:** No se trata de un sistema diseñado exclusivamente para cámaras cenitales (ubicadas directamente encima de los vehículos). Debe funcionar con cámaras reales que presentan perspectivas diagonales, ángulos desfavorables, oclusiones, iluminación variable y visibilidad parcial de los espacios.

Esta condición debe tenerse presente durante todas las decisiones arquitectónicas y algorítmicas.

## 1.2. Problema que se busca resolver

Los sistemas tradicionales de detección de parqueaderos suelen depender de cámaras ubicadas en posiciones elevadas o de imágenes donde todos los espacios son claramente visibles.

En un parqueadero real existen situaciones mucho más complejas:

- Los vehículos pueden ocultar parcialmente otros vehículos.
- Un automóvil puede superponerse visualmente con varios espacios debido a la perspectiva.
- Las cámaras pueden tener diferentes ángulos y resoluciones.
- Un mismo espacio puede ser observado por varias cámaras.
- Una cámara puede tener una vista obstruida mientras otra tiene una vista clara.
- La perspectiva puede deformar considerablemente la geometría de los espacios.
- Las condiciones de iluminación pueden cambiar durante el día.
- Los vehículos pueden quedar parcialmente fuera del campo visual.
- Las detecciones de YOLO pueden ser incorrectas o inconsistentes entre fotogramas.

El sistema debe contemplar estas situaciones y evitar decisiones basadas únicamente en una detección individual.

## 1.3. Objetivo principal

Desarrollar una plataforma de visión artificial multicámara que permita:

1. Capturar videos de múltiples cámaras.
2. Procesar y mejorar imágenes mediante OpenCV.
3. Detectar y seguir vehículos mediante YOLO.
4. Calibrar las cámaras y corregir las perspectivas.
5. Representar geométricamente los espacios mediante polígonos.
6. Analizar superposiciones entre vehículos y espacios.
7. Evaluar la visibilidad de cada espacio desde diferentes cámaras.
8. Seleccionar o combinar las observaciones más confiables.
9. Determinar si cada espacio está libre, ocupado o indeterminado.
10. Mostrar la disponibilidad mediante una aplicación web.

## 1.4. Resultado esperado

Un sistema modular, eficiente, mantenible y preparado para funcionar con cámaras de vigilancia convencionales en un parqueadero real.

La solución debe priorizar la precisión de las decisiones, la estabilidad del procesamiento y la capacidad de trabajar con múltiples cámaras.

---

# 2. PLAN GENERAL DE DESARROLLO

El proyecto se desarrollará en seis fases principales.

Las fases deben respetar el siguiente orden:

| Fase | Nombre | Responsabilidad |
|---|---|---|
| 1 | Captura y procesamiento | OpenCV |
| 2 | Detección y seguimiento | YOLO + Tracking |
| 3 | Calibración y geometría | OpenCV + Shapely |
| 4 | Evaluación multicámara | Visibilidad + Fusión |
| 5 | Motor de ocupación | Decisión inteligente |
| 6 | Backend y frontend | API + Interfaz web |

Cada fase debe ser implementada, probada, documentada y validada antes de avanzar a la siguiente.

No se debe implementar todo el sistema de una sola vez.

## Fase 1. Captura y procesamiento de imágenes con OpenCV

**Objetivo:** desarrollar la infraestructura encargada de recibir, administrar y procesar los videos de las cámaras.

Responsabilidades:

- Captura de videos locales.
- Soporte para cámaras IP mediante RTSP.
- Administración de múltiples fuentes de video.
- Extracción de fotogramas.
- Redimensionamiento y normalización.
- Procesamiento básico de imágenes.
- Ajustes de brillo y contraste cuando sean necesarios.
- Reducción de ruido cuando aporte beneficios.
- Control de FPS y frecuencia de procesamiento.
- Manejo de errores y desconexiones.
- Reconexión de cámaras.
- Identificación independiente de cada fuente.
- Visualización de fotogramas para depuración.

**Resultado:** un sistema capaz de recibir y procesar imágenes de diferentes cámaras de manera independiente y organizada.

En esta fase no se debe implementar todavía el motor de detección de vehículos ni la clasificación de ocupación.

## Fase 2. Detección y seguimiento de vehículos con YOLO

**Objetivo:** identificar vehículos presentes en los fotogramas y realizar su seguimiento temporal.

Responsabilidades:

- Integración de YOLO.
- Detección de automóviles.
- Detección de motocicletas.
- Detección de buses y camiones.
- Obtención de bounding boxes.
- Obtención de confianza de detección.
- Identificación de clases.
- Evaluación de modelos preentrenados.
- Integración de ByteTrack.
- Asignación de identificadores de seguimiento.
- Seguimiento entre fotogramas.
- Evaluación de detecciones parciales.
- Manejo de vehículos temporalmente ocultos.
- Evaluación de YOLO Segmentation para obtener máscaras.

**Resultado:** cada cámara debe generar información estructurada de los vehículos detectados y sus respectivos identificadores.

No se debe asumir que detectar un vehículo significa que un espacio está ocupado. Esa decisión corresponde a una fase posterior.

## Fase 3. Calibración, perspectiva y geometría de espacios

**Objetivo:** establecer una representación geométrica confiable de los espacios y relacionar las detecciones con sus ubicaciones reales.

Responsabilidades:

- Selección de puntos de referencia.
- Definición manual de espacios.
- Representación mediante polígonos.
- Integración de Shapely.
- Calibración independiente por cámara.
- Transformaciones de perspectiva.
- Uso de homografías.
- Uso de `cv2.getPerspectiveTransform()` cuando corresponda.
- Uso de `cv2.warpPerspective()`.
- Definición de coordenadas normalizadas.
- Correspondencia entre cámaras y un sistema espacial común.
- Cálculo de intersecciones.
- Análisis de superposiciones.
- Estimación de puntos de contacto de vehículos con el suelo.
- Evaluación de máscaras de segmentación.

**Resultado:** representación geométrica del parqueadero y herramientas para determinar la relación espacial entre vehículos y espacios.

IMPORTANTE:

Una homografía representa una transformación entre planos. Debe calibrarse utilizando referencias del suelo y no debe asumirse que cualquier punto de un vehículo puede proyectarse correctamente sobre ese plano.

La transformación de perspectiva no elimina las oclusiones físicas.

## Fase 4. Evaluación y selección de la mejor visión

**Objetivo:** determinar qué cámara proporciona la observación más confiable de cada espacio.

Responsabilidades:

- Identificación de cámaras que observan cada espacio.
- Evaluación de visibilidad.
- Estimación de oclusiones.
- Evaluación de resolución.
- Evaluación de calidad de imagen.
- Evaluación de confianza de detecciones.
- Cálculo de puntuaciones de calidad.
- Comparación entre cámaras.
- Selección de la mejor observación.
- Fusión de observaciones cuando sea conveniente.
- Identificación de contradicciones.
- Manejo de observaciones insuficientes.

**Resultado:** observaciones clasificadas por calidad y una selección de las evidencias más confiables para cada espacio.

La selección debe realizarse individualmente por espacio, no globalmente por cámara.

## Fase 5. Motor inteligente de ocupación

**Objetivo:** determinar el estado real de cada espacio mediante el análisis conjunto de las observaciones disponibles.

Responsabilidades:

- Asociación entre vehículos y espacios.
- Análisis geométrico.
- Análisis de detecciones.
- Evaluación de visibilidad.
- Integración de resultados multicámara.
- Combinación de evidencias.
- Evaluación de confianza.
- Estabilización temporal.
- Prevención de falsos positivos.
- Prevención de falsos negativos.
- Registro de cambios de estado.

Los estados oficiales serán:

- `FREE`: espacio disponible.
- `OCCUPIED`: espacio ocupado.
- `UNKNOWN`: información insuficiente para decidir.

**Resultado:** motor independiente capaz de entregar el estado actualizado de cada espacio.

## Fase 6. Backend, API y frontend

**Objetivo:** construir la plataforma de consulta y monitoreo.

Backend:

- Integración con el motor de ocupación.
- API mediante FastAPI.
- Comunicación en tiempo real.
- WebSockets.
- Gestión de cámaras.
- Gestión de espacios.
- Consulta de disponibilidad.
- Almacenamiento de información.
- Históricos de ocupación.
- Manejo de errores.

Frontend:

- Dashboard de monitoreo.
- Visualización del parqueadero.
- Indicadores de espacios libres y ocupados.
- Estados individuales.
- Actualización en tiempo real.
- Visualización de cámaras.
- Visualización de imágenes procesadas.
- Indicadores de funcionamiento.
- Interfaz responsive.

**Resultado:** aplicación web que permita consultar la disponibilidad del parqueadero.

---

# 3. STACK TECNOLÓGICO

Las siguientes tecnologías constituyen el stack principal previsto.

No deben introducirse tecnologías adicionales sin una necesidad técnica justificada.

## 3.1. Lenguaje principal

**Python**

Será el lenguaje principal para todo el procesamiento de visión artificial, geometría, detección y backend.

Se deben utilizar:

- Type hints.
- Funciones pequeñas y especializadas.
- Clases cuando aporten una responsabilidad clara.
- Docstrings para componentes públicos.
- Manejo explícito de excepciones.
- Código legible y organizado.

## 3.2. Procesamiento de imágenes

**OpenCV (`cv2`)**

Responsabilidades:

- Captura de video.
- Lectura de fotogramas.
- Transformaciones de imágenes.
- Calibración.
- Homografías.
- Perspectiva.
- Visualización de resultados.
- Operaciones de procesamiento digital.

**NumPy**

Responsabilidades:

- Operaciones matriciales.
- Manipulación de imágenes.
- Transformaciones numéricas.
- Manejo de coordenadas.

## 3.3. Detección de vehículos

**Ultralytics YOLO**

Será el modelo principal para detectar vehículos.

Se comenzará evaluando modelos preentrenados.

No se debe entrenar un modelo propio sin demostrar primero que el modelo disponible presenta limitaciones relevantes para nuestro entorno.

**ByteTrack**

Se utilizará para realizar seguimiento temporal de vehículos y mantener identificadores entre fotogramas.

**YOLO Segmentation**

Se evaluará cuando las bounding boxes no proporcionen suficiente precisión para analizar las superposiciones.

No se debe asumir que la segmentación siempre será superior. Su conveniencia debe comprobarse experimentalmente.

## 3.4. Geometría

**Shapely**

Será responsable de las operaciones geométricas.

Se utilizará para:

- Crear polígonos.
- Comprobar intersecciones.
- Calcular áreas.
- Calcular porcentajes de superposición.
- Verificar pertenencia de puntos.
- Analizar relaciones espaciales.

Shapely no es un detector de vehículos ni reemplaza la calibración de cámaras.

## 3.5. Backend

**FastAPI**

Se utilizará para exponer los resultados del sistema mediante una API.

**WebSockets**

Se utilizarán para transmitir actualizaciones de disponibilidad en tiempo real.

## 3.6. Base de datos

**PostgreSQL**

Será la opción inicial para almacenar:

- Cámaras.
- Espacios.
- Configuraciones.
- Calibraciones.
- Estados.
- Históricos.
- Eventos.

No es obligatorio utilizar PostgreSQL desde la primera fase. Se incorporará cuando exista una necesidad real de persistencia.

## 3.7. Frontend

La tecnología del frontend podrá definirse al llegar a la fase 6.

Se priorizará:

- React o Next.js.
- TypeScript.
- Una biblioteca de componentes ligera.
- Diseño responsive.
- Comunicación mediante API y WebSockets.

No se debe desarrollar el frontend durante las primeras fases.

---

# 4. PRINCIPIOS ARQUITECTÓNICOS

Estos principios son obligatorios durante todo el desarrollo.

## 4.1. Modularidad

Cada módulo debe tener una responsabilidad específica.

No se deben mezclar en una misma clase responsabilidades de:

- Captura de cámaras.
- Procesamiento de imágenes.
- Detección de vehículos.
- Calibración.
- Geometría.
- Evaluación de visibilidad.
- Toma de decisiones.
- Comunicación con el frontend.

Los módulos deben comunicarse mediante interfaces y estructuras de datos bien definidas.

## 4.2. Bajo acoplamiento

Un componente no debe conocer detalles internos innecesarios de otro componente.

Ejemplos:

- El detector YOLO no debe conocer los polígonos de los espacios.
- OpenCV no debe depender del motor de ocupación.
- Shapely no debe administrar cámaras.
- El motor de ocupación no debe capturar videos directamente.
- El frontend no debe ejecutar algoritmos de visión artificial.

Cada módulo debe poder modificarse sin obligar a reescribir el resto del sistema.

## 4.3. Alta cohesión

Cada clase y módulo debe agrupar funcionalidades relacionadas.

Evitar clases gigantes que concentren toda la lógica del sistema.

## 4.4. Separación de responsabilidades

Se deben distinguir claramente:

1. Entrada de datos.
2. Procesamiento.
3. Detección.
4. Análisis geométrico.
5. Evaluación de calidad.
6. Decisión.
7. Presentación.

## 4.5. KISS

Keep It Simple, Stupid.

No introducir complejidad que no aporte un beneficio real.

Evitar:

- Abstracciones innecesarias.
- Jerarquías profundas.
- Patrones de diseño sin justificación.
- Sistemas de plugins prematuros.
- Microservicios innecesarios.
- Dependencias excesivas.
- Frameworks adicionales sin necesidad.

La solución debe ser suficientemente robusta, pero tan sencilla como sea posible.

## 4.6. SOLID cuando aporte valor

Aplicar los principios SOLID de manera práctica.

No sacrificar simplicidad para cumplirlos artificialmente.

## 4.7. Configuración externa

Los valores configurables deben mantenerse fuera de la lógica de negocio.

Ejemplos:

- Resolución.
- FPS.
- Confianza mínima de YOLO.
- Fuentes RTSP.
- Rutas de videos.
- Configuración de cámaras.
- Coordenadas de espacios.
- Parámetros de calibración.
- Pesos de calidad.
- Umbrales de ocupación.

Utilizar archivos de configuración apropiados, como YAML o JSON, y variables de entorno para secretos y configuraciones sensibles.

No introducir valores mágicos dispersos por el código.

---

# 5. REGLAS DE VISIÓN ARTIFICIAL Y GEOMETRÍA

Esta sección contiene decisiones fundamentales del proyecto.

## 5.1. Perspectiva real de las cámaras

No asumir cámaras cenitales.

El sistema debe considerar:

- Cámaras elevadas.
- Cámaras laterales.
- Cámaras diagonales.
- Perspectivas pronunciadas.
- Espacios parcialmente visibles.
- Oclusiones.

Las soluciones deben evaluarse con grabaciones representativas del entorno real.

## 5.2. Calibración independiente

Cada cámara debe disponer de su propia configuración de calibración.

No reutilizar una homografía entre cámaras diferentes.

Las transformaciones deben estar asociadas a la cámara correspondiente.

Cuando se necesite relacionar diferentes cámaras, se debe establecer una correspondencia con un sistema de coordenadas común.

## 5.3. Geometría de espacios

Cada espacio debe representarse mediante un polígono.

Se deben mantener claramente identificados:

- ID del espacio.
- Coordenadas.
- Cámara de referencia.
- Sistema de coordenadas.
- Configuración geométrica.
- Transformación asociada.

No mezclar coordenadas de imágenes diferentes sin realizar la transformación correspondiente.

## 5.4. Asociación de vehículos con espacios

No utilizar exclusivamente el centro de una bounding box para decidir qué espacio está ocupado.

Se deben evaluar diferentes evidencias:

- Centro inferior de la bounding box.
- Puntos de contacto estimados.
- Máscaras de segmentación.
- Intersección geométrica.
- Porcentaje de superposición.
- Relación con el plano del suelo.

El centro inferior de una bounding box es una aproximación y no debe tratarse como una posición física exacta.

Cuando las condiciones lo permitan, priorizar puntos de contacto más fiables.

## 5.5. Vehículos que se superponen con varios espacios

Un vehículo puede proyectarse visualmente sobre diferentes polígonos.

No marcar automáticamente todos los espacios intersectados como ocupados.

El sistema debe analizar qué espacio corresponde realmente a la ubicación del vehículo.

La intersección geométrica debe considerarse como una evidencia, no como una decisión definitiva.

## 5.6. Oclusiones

Se deben diferenciar:

- Oclusión por otros vehículos.
- Oclusión por columnas.
- Oclusión por paredes.
- Oclusión por objetos.
- Ausencia de información visual.

Una cámara que no muestra un vehículo no demuestra necesariamente que el espacio esté libre.

La ausencia de detección no debe interpretarse como evidencia de disponibilidad cuando el espacio está oculto.

## 5.7. Sistema de coordenadas

Se debe documentar qué sistema de coordenadas utiliza cada componente.

Diferenciar claramente:

- Coordenadas originales de imagen.
- Coordenadas transformadas.
- Coordenadas normalizadas.
- Coordenadas del plano del parqueadero.

No realizar operaciones geométricas entre coordenadas incompatibles.

---

# 6. FUSIÓN MULTICÁMARA

Esta funcionalidad es una de las características principales del proyecto.

## 6.1. Evaluación individual por espacio

La calidad de una cámara debe evaluarse para cada espacio.

No debe seleccionarse una única cámara ganadora para todo el parqueadero.

Una cámara puede ser excelente para determinados espacios y deficiente para otros.

## 6.2. Factores de calidad

Se deben considerar:

- Porcentaje visible del espacio.
- Porcentaje de oclusión.
- Resolución efectiva.
- Calidad de imagen.
- Ángulo de observación.
- Confianza de detección.
- Consistencia temporal.

Se podrá construir una puntuación ponderada de calidad.

Los pesos deben ser configurables y evaluarse con datos reales.

## 6.3. Selección de observaciones

Para cada espacio:

1. Recopilar las observaciones disponibles.
2. Evaluar su calidad.
3. Identificar observaciones insuficientes.
4. Seleccionar la mejor observación.
5. Combinar evidencias cuando resulte conveniente.
6. Resolver contradicciones.
7. Declarar el estado indeterminado cuando no exista evidencia suficiente.

## 6.4. Sincronización temporal

Las cámaras pueden capturar fotogramas en momentos diferentes.

Se debe registrar la marca temporal de cada observación.

No combinar indiscriminadamente observaciones tomadas en instantes muy separados.

La sincronización temporal debe tenerse en cuenta al desarrollar la fase multicámara.

---

# 7. EFICIENCIA Y RENDIMIENTO

El sistema debe poder procesar múltiples cámaras sin desperdiciar recursos computacionales.

La eficiencia debe considerarse desde el diseño inicial.

## 7.1. Procesamiento de video

- Evitar cargar videos completos en memoria.
- Procesar fotogramas de manera controlada.
- Evitar operaciones duplicadas.
- No realizar procesamiento innecesario sobre imágenes que no hayan cambiado.
- Mantener límites de memoria.
- Liberar correctamente los recursos de video.
- Evitar bloqueos entre cámaras.

## 7.2. YOLO

- Reutilizar el modelo cargado.
- No inicializar el modelo en cada fotograma.
- Evaluar resoluciones apropiadas.
- Medir latencia y FPS.
- Utilizar GPU cuando esté disponible.
- Considerar procesamiento por lotes cuando resulte conveniente.
- Evitar inferencias innecesarias.
- Evaluar precisión frente a velocidad.

No sacrificar precisión de manera injustificada para conseguir más FPS.

## 7.3. Concurrencia

El procesamiento de diferentes cámaras debe poder ejecutarse independientemente.

Se deben evaluar mecanismos como:

- Threads para operaciones de entrada/salida.
- Procesos independientes para tareas que requieran paralelismo real.
- Colas de tamaño limitado.
- Procesamiento asíncrono donde aporte beneficios.

No implementar concurrencia compleja prematuramente.

Evitar colas ilimitadas que acumulen fotogramas antiguos y provoquen latencia creciente.

Cuando el objetivo sea monitoreo en tiempo real, priorizar fotogramas recientes sobre el procesamiento de una cola histórica atrasada, siempre que no se comprometa la lógica de seguimiento.

## 7.4. Optimización

Antes de optimizar se debe medir.

Registrar cuando corresponda:

- FPS de captura.
- FPS de procesamiento.
- Tiempo de inferencia.
- Latencia.
- Uso de memoria.
- Uso de CPU.
- Uso de GPU.
- Fotogramas descartados.

No introducir optimizaciones especulativas sin evidencia.

---

# 8. ESTÁNDARES DE CALIDAD DEL CÓDIGO

## 8.1. Legibilidad

El código debe ser fácil de comprender.

Utilizar:

- Nombres descriptivos.
- Funciones pequeñas.
- Clases especializadas.
- Tipado estático.
- Docstrings.
- Comentarios explicativos cuando aporten contexto.

Evitar:

- Nombres ambiguos.
- Funciones excesivamente largas.
- Duplicación de código.
- Variables innecesarias.
- Condiciones excesivamente complejas.
- Comentarios que simplemente repiten el código.

## 8.2. Tipado

Utilizar type hints en funciones, métodos y estructuras de datos importantes.

Preferir modelos tipados para representar información que pasa entre módulos.

Se puede utilizar `dataclasses` o Pydantic cuando corresponda.

## 8.3. Manejo de errores

No ocultar excepciones.

Evitar:

```python
try:
    process()
except Exception:
    pass
```

Los errores deben:

- Identificarse.
- Registrarse.
- Manejarse apropiadamente.
- Comunicar su origen.
- Permitir recuperación cuando sea posible.

Diferenciar errores recuperables de errores críticos.

## 8.4. Logging

Utilizar el módulo estándar `logging`.

Evitar utilizar `print()` como mecanismo principal de registro.

Los mensajes deben incluir contexto suficiente:

- Cámara.
- Módulo.
- Operación.
- Error.
- Marca temporal cuando corresponda.

No registrar contraseñas, credenciales RTSP ni información sensible.

## 8.5. Dependencias

Mantener las dependencias justificadas.

Evitar instalar paquetes por conveniencia cuando Python o las bibliotecas existentes ya resuelven el problema.

Fijar versiones compatibles y mantener un mecanismo reproducible de instalación.

Documentar las dependencias importantes y su propósito.

---

# 9. ARQUITECTURA DE DATOS

La información intercambiada entre módulos debe tener estructuras claras y consistentes.

Se deben definir modelos para representar:

### Camera

- camera_id
- source
- name
- resolution
- fps
- calibration
- status

### Frame

- camera_id
- timestamp
- frame_id
- image

### VehicleDetection

- camera_id
- vehicle_id
- class_name
- confidence
- bounding_box
- segmentation_mask (opcional)
- timestamp

### ParkingSpace

- space_id
- polygon
- coordinate_system
- associated_cameras
- configuration

### CameraObservation

- camera_id
- space_id
- timestamp
- visibility_score
- occlusion_score
- quality_score
- vehicle_evidence
- observation_status

### ParkingSpaceState

- space_id
- status
- confidence
- timestamp
- evidence

Estos modelos son orientativos. Se deben adaptar durante el desarrollo sin añadir campos innecesarios.

Las estructuras deben ser independientes de la interfaz gráfica.

No transmitir imágenes completas por la API cuando únicamente se necesite enviar el estado de un espacio.

---

# 10. ESTRUCTURA DEL PROYECTO

Se propone la siguiente estructura inicial:

```text
parking_detection/
│
├── app/
│   │
│   ├── main.py
│   │
│   ├── camera/
│   │   ├── camera_manager.py
│   │   ├── camera_source.py
│   │   └── frame_reader.py
│   │
│   ├── processing/
│   │   ├── frame_processor.py
│   │   ├── image_processor.py
│   │   └── image_utils.py
│   │
│   ├── detection/
│   │   ├── yolo_detector.py
│   │   ├── vehicle_tracker.py
│   │   └── detection_models.py
│   │
│   ├── calibration/
│   │   ├── camera_calibrator.py
│   │   ├── perspective_transform.py
│   │   └── coordinate_mapper.py
│   │
│   ├── geometry/
│   │   ├── parking_space.py
│   │   ├── geometry_manager.py
│   │   └── spatial_analyzer.py
│   │
│   ├── visibility/
│   │   ├── visibility_analyzer.py
│   │   └── occlusion_analyzer.py
│   │
│   ├── fusion/
│   │   ├── observation_scorer.py
│   │   └── camera_fusion.py
│   │
│   ├── occupancy/
│   │   ├── occupancy_engine.py
│   │   ├── occupancy_rules.py
│   │   └── temporal_stabilizer.py
│   │
│   ├── api/
│   │   ├── routes/
│   │   ├── schemas/
│   │   └── websocket.py
│   │
│   ├── config/
│   │   ├── settings.py
│   │   └── logging_config.py
│   │
│   └── common/
│       ├── models/
│       ├── enums.py
│       └── exceptions.py
│
├── frontend/
│
├── models/
│
├── data/
│   ├── videos/
│   ├── configurations/
│   └── datasets/
│
├── tests/
│
├── scripts/
│
├── docs/
│
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── AGENTS.md
```

Esta estructura es una referencia, no una obligación de crear todos los archivos desde el primer momento.

Se deben crear únicamente los módulos necesarios para la fase actual.

No crear archivos vacíos ni capas artificiales.

---

# 11. PRUEBAS Y VALIDACIÓN

Las pruebas son obligatorias.

No se debe considerar terminada una funcionalidad únicamente porque el código se ejecuta.

## 11.1. Pruebas unitarias

Cada módulo importante debe tener pruebas independientes.

Ejemplos:

- Procesamiento de fotogramas.
- Conversión de coordenadas.
- Creación de polígonos.
- Intersecciones geométricas.
- Cálculo de visibilidad.
- Evaluación de calidad.
- Clasificación de ocupación.

## 11.2. Pruebas de integración

Validar la comunicación entre módulos.

Ejemplos:

- OpenCV → YOLO.
- YOLO → Tracking.
- Detecciones → Geometría.
- Geometría → Evaluación multicámara.
- Fusión → Motor de ocupación.
- Motor de ocupación → API.

## 11.3. Pruebas con videos reales

Utilizar grabaciones representativas.

No limitarse a videos de cámaras cenitales.

Incluir:

- Cámaras bajas.
- Perspectivas diagonales.
- Oclusiones.
- Vehículos parcialmente visibles.
- Diferentes condiciones de iluminación.
- Diferentes tipos de vehículos.
- Cámaras con zonas superpuestas.

## 11.4. Métricas

Evaluar cuando corresponda:

- Precision.
- Recall.
- F1-score.
- False Positive Rate.
- False Negative Rate.
- FPS.
- Latencia.
- Uso de memoria.

Para la clasificación de espacios, las métricas deben calcularse sobre espacios individuales y no solamente sobre detecciones de vehículos.

## 11.5. Datos de prueba

Los videos deben tener una procedencia documentada.

No utilizar material sin autorización cuando existan restricciones de uso.

No incluir videos privados ni credenciales dentro del repositorio público.

---

# 12. DISEÑO Y EXPERIENCIA DE USUARIO

Las decisiones de interfaz se implementarán principalmente durante la fase 6.

Sin embargo, deben respetarse desde el diseño arquitectónico.

## 12.1. Principios de diseño

La interfaz debe ser:

- Moderna.
- Minimalista.
- Profesional.
- Clara.
- Intuitiva.
- Responsive.
- Rápida.
- Accesible.

Evitar diseños recargados y elementos visuales innecesarios.

La interfaz debe transmitir información útil sin distraer al usuario.

## 12.2. Dashboard

Debe priorizar:

- Cantidad total de espacios.
- Espacios disponibles.
- Espacios ocupados.
- Espacios indeterminados.
- Porcentaje de ocupación.
- Estado de las cámaras.
- Última actualización.

## 12.3. Representación de espacios

Utilizar una representación visual clara:

- Verde: disponible.
- Rojo: ocupado.
- Amarillo: indeterminado.

No depender exclusivamente del color. Incluir etiquetas, iconos o indicadores complementarios.

## 12.4. Diseño responsive

La aplicación debe adaptarse a:

- Computadores.
- Tablets.
- Teléfonos móviles.

No introducir lógica de visión artificial en el frontend.

La interfaz únicamente debe mostrar y administrar información entregada por el backend.

---

# 13. SEGURIDAD Y CONFIGURACIÓN

- No subir archivos `.env` al repositorio.
- No incluir contraseñas de cámaras en el código.
- No publicar credenciales RTSP.
- Utilizar variables de entorno.
- Mantener un `.env.example` sin secretos reales.
- Validar los datos recibidos por la API.
- Evitar exposición innecesaria de imágenes.
- Restringir las operaciones administrativas cuando corresponda.
- No almacenar información personal de conductores innecesariamente.

La privacidad y el tratamiento responsable de las imágenes deben considerarse desde el inicio.

---

# 14. REGLAS OBLIGATORIAS PARA LOS AGENTES DE IA

Todos los agentes que trabajen en el repositorio deben cumplir estas reglas.

## 14.1. Leer primero AGENTS.md

Antes de realizar cualquier modificación:

1. Leer completamente este documento.
2. Revisar la estructura actual del proyecto.
3. Identificar la fase en desarrollo.
4. Comprender las decisiones arquitectónicas existentes.
5. Revisar los módulos relacionados con la tarea.

Nunca modificar archivos sin comprender primero su contexto.

## 14.2. No adelantarse a las fases

Cada tarea debe respetar la fase correspondiente.

No implementar funcionalidades de fases posteriores sin autorización explícita.

Por ejemplo:

- En la fase 1 no implementar YOLO.
- En la fase 2 no implementar el motor de ocupación.
- En la fase 3 no implementar todavía la fusión multicámara.
- En la fase 4 no desarrollar el dashboard.
- En la fase 5 no mezclar la lógica de ocupación con la API.
- En la fase 6 no duplicar los algoritmos de visión en el frontend.

Se permite preparar interfaces y estructuras mínimas necesarias para futuras integraciones, siempre que no se adelante la funcionalidad.

## 14.3. Plan antes de implementar

Antes de modificar código:

1. Analizar la tarea.
2. Revisar el estado actual.
3. Identificar archivos afectados.
4. Explicar los cambios propuestos.
5. Identificar posibles riesgos.
6. Presentar un plan de implementación.
7. Esperar aprobación del usuario cuando la tarea haya sido solicitada bajo un flujo de aprobación.

No comenzar a implementar una tarea importante sin presentar primero el plan correspondiente.

## 14.4. No modificar innecesariamente

- No reescribir módulos que ya funcionan.
- No eliminar funcionalidades existentes sin justificación.
- No cambiar contratos de datos sin revisar sus dependencias.
- No modificar configuraciones globales por conveniencia.
- No introducir refactorizaciones ajenas a la tarea.
- No reemplazar tecnologías sin una justificación técnica.

Priorizar cambios pequeños y coherentes con la arquitectura existente.

## 14.5. No inventar resultados

Los agentes deben diferenciar entre:

- Funcionalidad implementada.
- Funcionalidad parcialmente implementada.
- Funcionalidad simulada.
- Funcionalidad pendiente.
- Funcionalidad probada.

Nunca afirmar que una característica funciona correctamente si no se ha validado.

## 14.6. No utilizar datos simulados como resultados reales

Los datos simulados pueden utilizarse para pruebas unitarias y desarrollo de interfaces.

Sin embargo:

- Deben estar claramente identificados.
- No deben confundirse con resultados de cámaras reales.
- No deben presentarse como detecciones reales.
- No deben utilizarse para afirmar que el sistema funciona en producción.

## 14.7. No sobreingenierizar

No implementar anticipadamente:

- Microservicios.
- Arquitecturas distribuidas complejas.
- Sistemas de mensajería innecesarios.
- Entrenamiento automático.
- Infraestructura cloud compleja.
- Bases de datos adicionales.
- Abstracciones sin necesidad.

La arquitectura debe evolucionar según los requisitos comprobados.

## 14.8. Documentar decisiones importantes

Cuando se introduzca una decisión arquitectónica relevante, explicar:

- Qué problema resuelve.
- Por qué se eligió esa solución.
- Qué alternativas se consideraron.
- Qué limitaciones tiene.
- Cómo afecta a otras fases.

Las decisiones relevantes pueden registrarse en `docs/architecture/`.

---

# 15. FLUJO DE TRABAJO OBLIGATORIO

Cada fase o tarea importante debe seguir este procedimiento:

### Paso 1. Análisis

Leer AGENTS.md y revisar el estado actual del repositorio.

### Paso 2. Diagnóstico

Identificar qué existe, qué falta y qué debe modificarse.

### Paso 3. Planificación

Presentar un plan claro y ordenado.

No implementar antes de obtener aprobación cuando corresponda.

### Paso 4. Implementación

Desarrollar la funcionalidad respetando la arquitectura y los estándares.

### Paso 5. Pruebas

Ejecutar las pruebas correspondientes.

Corregir errores y verificar que las funcionalidades anteriores continúan funcionando.

### Paso 6. Documentación

Actualizar la documentación técnica cuando sea necesario.

### Paso 7. Informe final

Entregar un informe con:

- Resumen de lo implementado.
- Archivos creados.
- Archivos modificados.
- Decisiones técnicas.
- Pruebas ejecutadas.
- Resultados obtenidos.
- Problemas encontrados.
- Limitaciones conocidas.
- Pendientes.
- Recomendación del siguiente paso.

No pasar automáticamente a otra fase.

---

# 16. CRITERIOS GENERALES DE ACEPTACIÓN

Una fase solo se considerará terminada cuando:

1. Se haya implementado su alcance.
2. Se haya respetado la arquitectura.
3. Existan pruebas apropiadas.
4. Las pruebas hayan sido ejecutadas satisfactoriamente.
5. No existan errores críticos conocidos.
6. La documentación esté actualizada.
7. Se haya validado el resultado esperado.
8. Se hayan identificado las limitaciones existentes.
9. Se haya presentado un informe técnico.
10. El usuario haya validado el resultado.

La ausencia de errores de sintaxis no significa que una fase esté terminada.

La precisión del sistema debe demostrarse mediante pruebas representativas.

---

# 17. PRINCIPIOS FINALES DEL PROYECTO

Todas las decisiones de implementación deben respetar estas prioridades:

**1. Precisión antes que velocidad.**

Un sistema rápido que indica incorrectamente espacios disponibles no cumple el objetivo.

**2. Evidencia antes que suposiciones.**

La ausencia de una detección no significa necesariamente que un espacio esté libre.

**3. Modularidad antes que acoplamiento.**

Cada módulo debe tener responsabilidades claras.

**4. Simplicidad antes que complejidad innecesaria.**

No implementar soluciones sofisticadas cuando una alternativa sencilla resuelve correctamente el problema.

**5. Validación antes que expansión.**

No avanzar de fase sin comprobar los resultados de la anterior.

**6. Cámaras reales antes que escenarios ideales.**

Las soluciones deben diseñarse pensando en las limitaciones reales de las cámaras de vigilancia.

**7. Trazabilidad antes que decisiones opacas.**

El sistema debe poder explicar qué evidencias llevaron a clasificar un espacio.

**8. Mantenibilidad antes que velocidad de desarrollo.**

El código debe poder comprenderse, probarse y modificarse sin dificultad.

---

# OBJETIVO FINAL

Construir un sistema inteligente de detección de espacios disponibles en parqueaderos reales mediante visión artificial multicámara.

La solución debe integrar OpenCV, YOLO, Shapely y un motor de decisión capaz de analizar la geometría, las oclusiones, las perspectivas y la calidad de las observaciones.

El resultado final debe ser una plataforma funcional, confiable, eficiente y preparada para su implementación en un entorno real.

**Toda implementación debe contribuir a este objetivo y respetar las decisiones arquitectónicas establecidas en este documento.**