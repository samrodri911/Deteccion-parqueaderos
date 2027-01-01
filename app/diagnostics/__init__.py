"""Módulo externo de diagnóstico de precisión (Etapa 1).

No modifica ninguno de los módulos de producción de las Fases 1–5.
"""

from app.diagnostics.models import (
    DiagnosticCause,
    GeometryDiagnosticCategory,
    OccupancyImpactLevel,
    ReferenceAnnotation,
    SpaceGeometryAuditRecord,
)

__all__ = [
    "DiagnosticCause",
    "GeometryDiagnosticCategory",
    "OccupancyImpactLevel",
    "ReferenceAnnotation",
    "SpaceGeometryAuditRecord",
]
