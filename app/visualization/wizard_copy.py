"""Textos humanos, preguntas guía, traductores de estado y tooltips del Asistente.

Centraliza la redacción en español cotidiano para que ninguna pantalla principal
muestre jerga interna (``SearchROI``, ``P1..P4``, ``ARBITRARIO``, ``M5``, ``YAML``).
"""

from dataclasses import dataclass

from app.geometry.assistant_session import AssistantStage
from app.geometry.parking_space import SpaceOrigin, ValidationSeverity
from app.geometry.row_detector import DetectedRowCandidate, RowReadinessStatus
from app.geometry.row_generator import SpaceProposal


@dataclass(frozen=True)
class StepCopy:
    """Contenido editorial y guía visual de un paso del asistente."""

    step_number: int
    short_tab_label: str
    title: str
    guiding_question: str
    instruction_lines: tuple[str, ...]
    canvas_banner_hint: str
    next_button_label: str
    prev_button_label: str | None


STEP_COPY: dict[AssistantStage, StepCopy] = {
    AssistantStage.STAGE_1_PARKING_AREA: StepCopy(
        step_number=1,
        short_tab_label="Zona",
        title="Delimitar el parqueadero",
        guiding_question="¿Esta es la zona donde están los parqueaderos?",
        instruction_lines=(
            "La parte iluminada se analizará y la zona oscura quedará fuera.",
            "Arrastra las esquinas o los bordes para dejar fuera cielo, árboles o edificios.",
            "Si hay un carril o muro dentro, márcalo como zona sin parqueo.",
        ),
        canvas_banner_hint="Arrastra una esquina o un borde para ajustar la zona iluminada",
        next_button_label="Continuar →",
        prev_button_label=None,
    ),
    AssistantStage.STAGE_2_CALIBRATION: StepCopy(
        step_number=2,
        short_tab_label="Perspectiva",
        title="Corregir la perspectiva",
        guiding_question="¿La vista desde arriba se ve recta y coherente?",
        instruction_lines=(
            "Arrastra los bordes Fondo, Frente, Izquierda y Derecha hasta alinearlos con las líneas del suelo.",
            "Comprueba en la vista derecha que las filas se vean paralelas y sin deformación extrema.",
            "Esta vista es una proporción visual aproximada (no son medidas en metros).",
        ),
        canvas_banner_hint="Alinea los bordes de la rejilla con las líneas pintadas del suelo",
        next_button_label="Continuar →",
        prev_button_label="← Anterior",
    ),
    AssistantStage.STAGE_3_ROW_DETECTION: StepCopy(
        step_number=3,
        short_tab_label="Filas",
        title="Detectar las filas",
        guiding_question="¿Están identificadas correctamente las filas?",
        instruction_lines=(
            "Haz clic en una fila para seleccionarla, corregir sus bordes o decidir si la usas.",
            "Solo se activan inicialmente las filas principales que no se cruzan entre sí.",
            "Si falta una fila, pulsa «+ Añadir fila manual» y marca el frente y el fondo.",
        ),
        canvas_banner_hint="Haz clic en una fila para revisarla, ajustarla o descartarla",
        next_button_label="Crear plazas →",
        prev_button_label="← Anterior",
    ),
    AssistantStage.STAGE_4_SPACE_EDITING: StepCopy(
        step_number=4,
        short_tab_label="Plazas",
        title="Crear y corregir plazas",
        guiding_question="¿Cada espacio individual está bien delimitado?",
        instruction_lines=(
            "Haz clic en una plaza para mover sus 4 esquinas o sus lados completos.",
            "Arrastra la línea entre dos plazas para mover su división sin crear huecos.",
            "Usa «+ Añadir una plaza» para dibujar una esquina a esquina.",
        ),
        canvas_banner_hint="Haz clic en una plaza para ajustarla o arrastra una división compartida",
        next_button_label="Revisar todo →",
        prev_button_label="← Anterior",
    ),
    AssistantStage.STAGE_5_REVIEW_AND_SAVE: StepCopy(
        step_number=5,
        short_tab_label="Guardar",
        title="Revisar y guardar",
        guiding_question="¿La configuración está lista para utilizarse?",
        instruction_lines=(
            "Las plazas verdes están listas para guardarse.",
            "Las plazas amarillas necesitan tu confirmación antes de incluirse.",
            "Las plazas rojas con conflicto nunca se guardan como válidas.",
        ),
        canvas_banner_hint="Haz clic en cualquier plaza para revisarla o pulsa «Guardar configuración»",
        next_button_label="Guardar configuración",
        prev_button_label="← Volver a plazas",
    ),
}

# Etiquetas espaciales comprensibles para la rejilla de perspectiva (Paso 2).
CALIBRATION_EDGE_LABELS: tuple[str, str, str, str] = (
    "Fondo",
    "Derecha",
    "Frente",
    "Izquierda",
)

TOOLTIPS: dict[str, str] = {
    "action:undo": "Deshacer el último cambio realizado",
    "action:redo": "Rehacer el cambio deshecho",
    "action:split": "Mostrar u ocultar la vista desde arriba",
    "action:save": "Guardar las plazas válidas en un archivo de borrador seguro",
    "s1:auto_roi": "Volver a la zona detectada automáticamente",
    "s1:add_lane": "Dibuja un área por donde circulan autos o hay un obstáculo",
    "s1:add_area": "Añade otra zona de parqueo separada de la principal",
    "s1:move_zone": "Permite arrastrar toda la zona desde su interior",
    "s2:straight": "Usar referencia de plazas perpendiculares (rectas)",
    "s2:diagonal": "Usar referencia de plazas inclinadas (en diagonal)",
    "s2:compare": "Alternar entre el ajuste automático inicial y tu ajuste actual",
    "s2:auto_cal": "Restaurar la corrección de perspectiva automática",
    "s3:redetect": "Volver a buscar filas dentro de la zona delimitada",
    "s3:manual_band": "Traza una fila en 2 pasos: frente y fondo",
    "s3:use_row": "Incluir esta fila para generar sus plazas",
    "s3:discard_row": "Quitar esta detección falsa",
    "s4:tool_div": "Seleccionar plazas, mover esquinas, lados o divisiones compartidas",
    "s4:tool_quad": "Dibuja una plaza arrastrando de una esquina a la opuesta",
    "s4:tool_prop": "Extiende plazas siguientes respetando la perspectiva",
    "s4:split_div": "Divide la plaza seleccionada en dos espacios",
    "s4:merge_div": "Une la plaza seleccionada con su vecina",
    "s4:delete_space": "Elimina la plaza seleccionada",
    "s4:confirm_space": "Marca esta plaza como revisada y correcta",
    "s5:accept_all": "Confirmar las plazas revisadas y válidas",
    "s5:next_review": "Saltar a la siguiente plaza que necesita revisión",
    "s5:reject": "Descartar la plaza seleccionada",
    "s5:save": "Guardar de forma segura en carpeta de borradores",
    "zoom:in": "Acercar la imagen",
    "zoom:out": "Alejar la imagen",
    "zoom:fit": "Encajar la imagen completa en pantalla",
}

HANDLE_HINTS: dict[str, str] = {
    "roi_corner": "Arrastra esta esquina para ajustar la zona",
    "roi_edge": "Arrastra este borde completo",
    "roi_move": "Arrastra para mover toda la zona",
    "cal_corner": "Arrastra esta esquina hasta una referencia del suelo",
    "cal_edge": "Arrastra este borde para alinearlo con una línea del suelo",
    "row_edge": "Arrastra para ajustar el alcance o profundidad de la fila",
    "shared_divider": "Arrastra para mover la división entre ambas plazas vecinas",
    "space_corner": "Arrastra esta esquina para adaptar la plaza",
    "space_side": "Arrastra este lado completo de la plaza",
}


def describe_row_status(candidate: DetectedRowCandidate) -> tuple[str, str, str]:
    """Devuelve ``(icono, titulo_corto, explicacion_humana)`` para una fila."""
    if candidate.human_reason_es:
        if candidate.readiness == RowReadinessStatus.READY_TO_ACCEPT:
            return ("✓", "Parece correcta", candidate.human_reason_es)
        if candidate.readiness == RowReadinessStatus.NEEDS_REVIEW:
            return ("!", "Necesita revisión", candidate.human_reason_es)
        return ("✕", "No se pudo detectar bien", candidate.human_reason_es)

    if candidate.readiness == RowReadinessStatus.READY_TO_ACCEPT:
        return ("✓", "Parece correcta", "Se detectaron líneas claras y completas en esta fila.")
    if candidate.readiness == RowReadinessStatus.NEEDS_REVIEW:
        if candidate.inferred_divider_count > 0:
            return (
                "!",
                "Necesita revisión",
                "Hay vehículos o sombras que ocultan parte de las líneas.",
            )
        if candidate.estimated_stall_count <= 1:
            return (
                "!",
                "Necesita revisión",
                "La fila es muy corta o la perspectiva dificulta la detección.",
            )
        return (
            "!",
            "Necesita revisión",
            "Líneas desgastadas o parciales: verifica los límites antes de continuar.",
        )
    return (
        "✕",
        "No se pudo detectar bien",
        "No se encontraron suficientes líneas pintadas en esta zona.",
    )


def describe_space_review_reason(proposal: SpaceProposal) -> str:
    """Traduce el estado y origen de una plaza a un mensaje cotidiano claro."""
    if proposal.validation_severity == ValidationSeverity.ERROR:
        return "Conflicto geométrico: forma inválida o se cruza demasiado con otra plaza."
    if proposal.validation_severity == ValidationSeverity.WARNING:
        return "Posible cruce o tamaño inusual: revisa sus bordes antes de confirmar."
    if proposal.space.origin == SpaceOrigin.RECONSTRUCTED:
        return "Estimada bajo vehículo o sombra: confirma si realmente existe esta plaza."
    if proposal.confidence_tier.value != "high":
        return "Líneas poco claras en esta zona: conviene confirmar sus límites."
    return "Líneas claras y forma válida."
