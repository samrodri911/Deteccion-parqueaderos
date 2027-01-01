import { useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  FlipHorizontal,
  Minus,
  Plus,
  Scissors,
  Trash2,
} from 'lucide-react';
import type { DetectedRowDTO, EditableRowDTO } from '../../types/api';

interface RowToolsPanelProps {
  stage: 'row_detection' | 'space_editing';
  detectedRows: DetectedRowDTO[];
  editableRows: EditableRowDTO[];
  selectedRowId: string | null;
  abstainedNotes: string[];
  busy: boolean;
  drawMode: string;
  draftCount: number;
  onStartManualRow: () => void;
  onCancelDraw: () => void;
  onAutoDetectRows: () => void;
  onGenerateRows: () => void;
  onSelectRow: (rowId: string) => void;
  onToggleRow: (rowId: string) => void;
  onAdjustCount: (rowId: string, delta: number) => void;
  onSetCount: (rowId: string, count: number) => void;
  onSlant: (rowId: string, deltaT: number) => void;
  onFlip: (rowId: string) => void;
  onStartAddDivider: () => void;
  onStartRemoveDivider: () => void;
  onDeleteRow: (rowId: string) => void;
}

const CONF_BADGE: Record<string, { label: string; cls: string }> = {
  high: { label: 'Confianza alta', cls: 'badge badge-free' },
  medium: { label: 'Revisar', cls: 'badge badge-unknown' },
  low: { label: 'Evidencia baja', cls: 'badge badge-occupied' },
};

export function RowToolsPanel({
  stage,
  detectedRows,
  editableRows,
  selectedRowId,
  abstainedNotes,
  busy,
  drawMode,
  draftCount,
  onStartManualRow,
  onCancelDraw,
  onAutoDetectRows,
  onGenerateRows,
  onSelectRow,
  onToggleRow,
  onAdjustCount,
  onSetCount,
  onSlant,
  onFlip,
  onStartAddDivider,
  onStartRemoveDivider,
  onDeleteRow,
}: RowToolsPanelProps) {
  const [diagOpen, setDiagOpen] = useState(false);

  const selectedDet = detectedRows.find((r) => r.row_id === selectedRowId) ?? null;
  const selectedEdit = editableRows.find((r) => r.row_id === selectedRowId) ?? null;
  const activeCount = selectedEdit?.stall_count ?? selectedDet?.estimated_stall_count ?? 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 9 }}>
        <h2 className="card-title">
          {stage === 'row_detection'
            ? `Filas (${detectedRows.length})`
            : `Filas editables (${editableRows.length})`}
        </h2>

        {drawMode === 'manual_row' ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div className="alert alert-info" style={{ fontSize: 12, padding: '7px 9px' }}>
              <span>
                {draftCount < 2
                  ? `Frente: haz clic en inicio y fin (${draftCount}/2).`
                  : 'Fondo: mueve el ratón y haz clic donde termina la fila.'}
              </span>
            </div>
            <button type="button" className="btn btn-danger btn-sm" onClick={onCancelDraw}>
              Cancelar creación (Esc)
            </button>
          </div>
        ) : (
          <button
            type="button"
            className="btn btn-primary"
            disabled={busy}
            onClick={onStartManualRow}
          >
            <Plus size={14} /> Crear fila manual
          </button>
        )}

        {stage === 'row_detection' ? (
          <button
            type="button"
            className="btn btn-sm"
            disabled={busy}
            onClick={onAutoDetectRows}
          >
            Detectar filas automáticamente
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-sm"
            disabled={busy}
            onClick={onGenerateRows}
          >
            Sincronizar desde filas activas
          </button>
        )}

        {/* Lista de filas seleccionables */}
        {stage === 'row_detection' && detectedRows.length === 0 && (
          <div className="alert alert-warn" style={{ fontSize: 12, padding: '8px 10px' }}>
            <span>
              No se detectaron filas con evidencia suficiente. Pulsa «Crear fila manual» para trazar una en 2 pasos.
            </span>
          </div>
        )}

        <div style={{ display: 'flex', flexDirection: 'column', gap: 5, maxHeight: 190, overflowY: 'auto' }}>
          {(stage === 'row_detection' ? detectedRows : editableRows).map((r) => {
            const isSel = r.row_id === selectedRowId;
            const det = stage === 'row_detection' ? (r as DetectedRowDTO) : null;
            const count = det ? det.estimated_stall_count : (r as EditableRowDTO).stall_count;
            return (
              <div
                key={r.row_id}
                className={`space-row ${isSel ? 'selected' : ''}`}
                style={{ cursor: 'pointer' }}
                onClick={() => onSelectRow(r.row_id)}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  {det && (
                    <input
                      type="checkbox"
                      checked={det.active}
                      onClick={(e) => e.stopPropagation()}
                      onChange={() => onToggleRow(det.row_id)}
                    />
                  )}
                  <strong>{r.row_id}</strong>
                  {det?.is_manual && <span className="badge badge-info">Manual</span>}
                </div>
                <span style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                  {count} plazas
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Panel de edición completa de la fila seleccionada */}
      {(selectedDet || selectedEdit) && (
        <div
          className="card"
          style={{
            background: 'var(--bg-panel-alt)',
            borderColor: 'rgba(56, 189, 248, 0.4)',
            display: 'flex',
            flexDirection: 'column',
            gap: 8,
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong style={{ fontSize: 14 }}>Fila {selectedRowId}</strong>
            {selectedDet && (
              <span className={(CONF_BADGE[selectedDet.confidence_tier] ?? CONF_BADGE.medium).cls}>
                {(CONF_BADGE[selectedDet.confidence_tier] ?? CONF_BADGE.medium).label}
              </span>
            )}
          </div>

          {selectedDet?.human_reason_es && (
            <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
              {selectedDet.human_reason_es}
            </div>
          )}

          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
            <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Espacios:</span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
              <button
                type="button"
                className="btn btn-sm"
                disabled={busy || activeCount <= 1}
                onClick={() => selectedRowId && onAdjustCount(selectedRowId, -1)}
              >
                <Minus size={12} />
              </button>
              <input
                type="number"
                min={1}
                max={40}
                className="input"
                style={{ width: 54, padding: '3px 6px', textAlign: 'center' }}
                value={activeCount}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  if (selectedRowId && Number.isFinite(val) && val >= 1 && val <= 40) {
                    onSetCount(selectedRowId, val);
                  }
                }}
              />
              <button
                type="button"
                className="btn btn-sm"
                disabled={busy || activeCount >= 40}
                onClick={() => selectedRowId && onAdjustCount(selectedRowId, 1)}
              >
                <Plus size={12} />
              </button>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
            <button
              type="button"
              className={`btn btn-sm ${drawMode === 'add_divider' ? 'btn-primary' : ''}`}
              disabled={busy}
              onClick={drawMode === 'add_divider' ? onCancelDraw : onStartAddDivider}
            >
              <Scissors size={12} /> + Divisor
            </button>
            <button
              type="button"
              className={`btn btn-sm ${drawMode === 'remove_divider' ? 'btn-danger' : ''}`}
              disabled={busy}
              onClick={drawMode === 'remove_divider' ? onCancelDraw : onStartRemoveDivider}
            >
              <Trash2 size={12} /> - Divisor
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={busy}
              onClick={() => selectedRowId && onSlant(selectedRowId, -0.06)}
            >
              Inclinar ◀
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={busy}
              onClick={() => selectedRowId && onSlant(selectedRowId, 0.06)}
            >
              Inclinar ▶
            </button>
          </div>

          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="btn btn-sm"
              style={{ flex: 1 }}
              disabled={busy}
              onClick={() => selectedRowId && onFlip(selectedRowId)}
            >
              <FlipHorizontal size={12} /> Invertir frente/fondo
            </button>
            <button
              type="button"
              className="btn btn-danger btn-sm"
              disabled={busy}
              onClick={() => {
                if (!selectedRowId) return;
                if (window.confirm(`¿Eliminar la fila "${selectedRowId}" y sus plazas? Podrás deshacerlo con Deshacer.`)) {
                  onDeleteRow(selectedRowId);
                }
              }}
            >
              <Trash2 size={12} />
            </button>
          </div>
          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
            Consejo: arrastra las esquinas blancas, los puntos medios (curvar/mover límite), el centro amarillo (mover fila) o los extremos de cada divisor azul.
          </div>
        </div>
      )}

      {/* Sección colapsable de diagnóstico */}
      {stage === 'row_detection' && abstainedNotes.length > 0 && (
        <div className="card" style={{ padding: 10 }}>
          <button
            type="button"
            className="btn btn-sm"
            style={{ width: '100%', justifyContent: 'space-between' }}
            onClick={() => setDiagOpen((o) => !o)}
          >
            <span>Diagnóstico avanzado ({abstainedNotes.length})</span>
            {diagOpen ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
          </button>
          {diagOpen && (
            <ul style={{ margin: '8px 0 0', paddingLeft: 16, fontSize: 11.5, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
              {abstainedNotes.slice(0, 8).map((n, i) => (
                <li key={i}>{n}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </div>
  );
}
