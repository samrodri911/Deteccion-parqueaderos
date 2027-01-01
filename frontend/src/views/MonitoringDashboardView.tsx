import { useMemo, useState } from 'react';
import {
  ArrowRight,
  LayoutGrid,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  RotateCcw,
  Square,
} from 'lucide-react';
import { apiClient } from '../services/apiClient';
import type {
  AppSection,
  CameraSourceDTO,
  InstallationDTO,
  OccupancyStatus,
  SessionStateDTO,
  SpaceOccupancyDTO,
} from '../types/api';

interface MonitoringDashboardViewProps {
  activeInstallation: InstallationDTO | null;
  sources: CameraSourceDTO[];
  sessionState: SessionStateDTO | null;
  frameStep: number;
  loopVideo: boolean;
  showVehicleBoxes: boolean;
  selectedSpaceGlobalId: string | null;
  onSelectSpace: (globalId: string | null) => void;
  onSessionChange: (state: SessionStateDTO) => void;
  onOpenHomography: (cameraId: string, spaceGlobalId?: string | null) => void;
  onNavigate: (section: AppSection) => void;
}

const STATUS_STYLE: Record<
  OccupancyStatus,
  { fill: string; stroke: string; label: string; badgeCls: string; text: string }
> = {
  FREE: {
    fill: 'rgba(16, 185, 129, 0.25)',
    stroke: '#10b981',
    label: 'Libre',
    badgeCls: 'badge badge-free',
    text: '#6ee7b7',
  },
  OCCUPIED: {
    fill: 'rgba(239, 68, 68, 0.30)',
    stroke: '#ef4444',
    label: 'Ocupado',
    badgeCls: 'badge badge-occupied',
    text: '#fca5a5',
  },
  UNKNOWN: {
    fill: 'rgba(245, 158, 11, 0.22)',
    stroke: '#f59e0b',
    label: 'Sin evidencia',
    badgeCls: 'badge badge-unknown',
    text: '#fcd34d',
  },
};

export function MonitoringDashboardView({
  activeInstallation,
  sources,
  sessionState,
  frameStep,
  loopVideo,
  showVehicleBoxes,
  selectedSpaceGlobalId,
  onSelectSpace,
  onSessionChange,
  onOpenHomography,
  onNavigate,
}: MonitoringDashboardViewProps) {
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<'ALL' | OccupancyStatus>('ALL');
  const [expandedCameraId, setExpandedCameraId] = useState<string | null>(null);

  const configuredSources = useMemo(
    () => sources.filter((c) => c.has_valid_calibration && c.configured_spaces_count > 0),
    [sources],
  );

  if (!activeInstallation) {
    return (
      <div className="card">
        <h2 className="card-title">Ningún parqueadero seleccionado</h2>
        <p style={{ color: 'var(--text-secondary)' }}>
          Crea un parqueadero o carga un video de prueba desde la pantalla de Inicio.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => onNavigate('home')}>
          Ir a Inicio
        </button>
      </div>
    );
  }

  const spaces = sessionState?.spaces ?? [];
  const summary = sessionState?.summary ?? {
    total_spaces: 0,
    free_count: 0,
    occupied_count: 0,
    unknown_count: 0,
    decided_spaces: 0,
    occupancy_rate_over_decided: null,
    occupancy_rate_over_total: 0,
  };
  const status = sessionState?.status ?? 'stopped';

  const runAction = async (label: string, fn: () => Promise<SessionStateDTO>) => {
    setBusy(label);
    setError(null);
    try {
      const next = await fn();
      onSessionChange(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo ejecutar la acción.');
    } finally {
      setBusy(null);
    }
  };

  const selectedSpace: SpaceOccupancyDTO | null =
    spaces.find((s) => s.global_space_id === selectedSpaceGlobalId) ?? null;

  const filteredSpaces = spaces.filter((s) => filter === 'ALL' || s.status === filter);
  const visibleCameras = expandedCameraId
    ? configuredSources.filter((c) => c.camera_id === expandedCameraId)
    : configuredSources;

  return (
    <div>
      <div className="section-header">
        <div>
          <h1>Monitorización en tiempo real</h1>
          <p>{activeInstallation.name} · Estado actualizado automáticamente desde las cámaras configuradas.</p>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          {status === 'stopped' || status === 'error' ? (
            <button
              type="button"
              className="btn btn-success"
              disabled={busy !== null || configuredSources.length === 0}
              onClick={() =>
                runAction('start', () =>
                  apiClient.startSession(activeInstallation.installation_id, {
                    frame_step: frameStep,
                    loop_video: loopVideo,
                    show_vehicle_boxes: showVehicleBoxes,
                  }),
                )
              }
            >
              <Play size={15} />
              {busy === 'start' ? 'Iniciando…' : 'Iniciar detección'}
            </button>
          ) : null}

          {status === 'running' || status === 'starting' ? (
            <button
              type="button"
              className="btn"
              disabled={busy !== null}
              onClick={() => runAction('pause', () => apiClient.pauseSession(activeInstallation.installation_id))}
            >
              <Pause size={15} /> Pausar
            </button>
          ) : null}

          {status === 'paused' ? (
            <button
              type="button"
              className="btn btn-success"
              disabled={busy !== null}
              onClick={() => runAction('resume', () => apiClient.resumeSession(activeInstallation.installation_id))}
            >
              <Play size={15} /> Reanudar
            </button>
          ) : null}

          {status !== 'stopped' ? (
            <>
              <button
                type="button"
                className="btn"
                disabled={busy !== null}
                onClick={() => runAction('restart', () => apiClient.restartSession(activeInstallation.installation_id))}
              >
                <RotateCcw size={14} /> Reiniciar
              </button>
              <button
                type="button"
                className="btn btn-danger"
                disabled={busy !== null}
                onClick={() => runAction('stop', () => apiClient.stopSession(activeInstallation.installation_id))}
              >
                <Square size={14} /> Detener
              </button>
            </>
          ) : null}
        </div>
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: 14 }}>
          <span>{error}</span>
        </div>
      )}

      {sessionState?.errors && sessionState.errors.length > 0 && (
        <div className="alert alert-error" style={{ marginBottom: 14 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <strong>Errores de la sesión de detección:</strong>
            {sessionState.errors.slice(0, 5).map((msg, idx) => (
              <span key={`${idx}-${msg.slice(0, 24)}`}>{msg}</span>
            ))}
          </div>
        </div>
      )}

      {configuredSources.length > 1 && (
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 14 }}>
          <button
            type="button"
            className={`btn btn-sm ${expandedCameraId === null ? 'btn-primary' : ''}`}
            onClick={() => setExpandedCameraId(null)}
          >
            Todas las cámaras ({configuredSources.length})
          </button>
          {configuredSources.map((cam) => (
            <button
              key={cam.camera_id}
              type="button"
              className={`btn btn-sm ${expandedCameraId === cam.camera_id ? 'btn-primary' : ''}`}
              onClick={() => setExpandedCameraId(cam.camera_id)}
            >
              {cam.name}
            </button>
          ))}
        </div>
      )}

      {configuredSources.length === 0 && (
        <div className="alert alert-warn" style={{ marginBottom: 16 }}>
          <div>
            <strong>Aún no hay cámaras listas para monitorizar.</strong> Agrega una fuente de video y guarda su calibración y espacios en el asistente.{' '}
            <button type="button" className="btn btn-sm" style={{ marginLeft: 8 }} onClick={() => onNavigate('sources')}>
              Ir a fuentes
            </button>
          </div>
        </div>
      )}

      {/* Tarjetas KPI reales */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Espacios configurados</span>
          <span className="kpi-value">{summary.total_spaces}</span>
          <span className="kpi-sub">{configuredSources.length} cámara(s) activa(s)</span>
        </div>
        <div className="kpi-card" style={{ borderColor: 'rgba(16, 185, 129, 0.35)' }}>
          <span className="kpi-label">Libres</span>
          <span className="kpi-value" style={{ color: 'var(--free)' }}>
            {summary.free_count}
          </span>
          <span className="kpi-sub">Con visibilidad verificada</span>
        </div>
        <div className="kpi-card" style={{ borderColor: 'rgba(239, 68, 68, 0.35)' }}>
          <span className="kpi-label">Ocupados</span>
          <span className="kpi-value" style={{ color: 'var(--occupied)' }}>
            {summary.occupied_count}
          </span>
          <span className="kpi-sub">Vehículo confirmado</span>
        </div>
        <div className="kpi-card" style={{ borderColor: 'rgba(245, 158, 11, 0.35)' }}>
          <span className="kpi-label">Sin evidencia suficiente</span>
          <span className="kpi-value" style={{ color: 'var(--unknown)' }}>
            {summary.unknown_count}
          </span>
          <span className="kpi-sub">No se cuentan como libres</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Ocupación</span>
          <span className="kpi-value" style={{ color: 'var(--accent)' }}>
            {summary.occupancy_rate_over_decided !== null
              ? `${summary.occupancy_rate_over_decided.toFixed(1)}%`
              : '—'}
          </span>
          <span className="kpi-sub">
            {summary.decided_spaces} de {summary.total_spaces} con estado decidido
          </span>
        </div>
      </div>

      {/* Área principal: Cámaras + Inspector lateral */}
      <div className="monitor-layout">
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {visibleCameras.map((cam) => {
            const camSpaces = spaces.filter((s) => s.camera_id === cam.camera_id);
            const camHealth = sessionState?.cameras.find((c) => c.camera_id === cam.camera_id);
            const refW = cam.width ?? 1280;
            const refH = cam.height ?? 720;
            const isExpanded = expandedCameraId === cam.camera_id;

            return (
              <div key={cam.camera_id} className="card">
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    marginBottom: 10,
                    gap: 10,
                    flexWrap: 'wrap',
                  }}
                >
                  <div>
                    <strong style={{ fontSize: 15 }}>{cam.name}</strong>
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                      {camHealth && camHealth.frames_processed > 0
                        ? `${camHealth.processing_fps.toFixed(1)} ciclos/s · ${camHealth.inference_ms.toFixed(0)} ms · ${camHealth.active_vehicles_count} vehículo(s)${
                            (camHealth.active_pedestrians_count ?? 0) > 0
                              ? ` · ${camHealth.active_pedestrians_count} peatón(es)`
                              : ''
                          }`
                        : `${cam.width ?? '?'}×${cam.height ?? '?'} · ${camSpaces.length} espacios`}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 7 }}>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => onOpenHomography(cam.camera_id, selectedSpaceGlobalId)}
                    >
                      <LayoutGrid size={13} /> Vista superior
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => setExpandedCameraId(isExpanded ? null : cam.camera_id)}
                      title={isExpanded ? 'Reducir vista' : 'Ampliar cámara'}
                    >
                      {isExpanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                    </button>
                  </div>
                </div>

                <div className="camera-stage">
                  <img
                    src={`/api/streams/cameras/${cam.camera_id}/mjpeg`}
                    alt={`Transmisión de ${cam.name}`}
                  />
                  <svg viewBox={`0 0 ${refW} ${refH}`} preserveAspectRatio="xMidYMid meet">
                    {camSpaces.map((sp) => {
                      const st = STATUS_STYLE[sp.status];
                      const ptsStr = sp.polygon_px.map(([x, y]) => `${x},${y}`).join(' ');
                      const cx =
                        sp.polygon_px.reduce((acc, p) => acc + p[0], 0) /
                        Math.max(1, sp.polygon_px.length);
                      const cy =
                        sp.polygon_px.reduce((acc, p) => acc + p[1], 0) /
                        Math.max(1, sp.polygon_px.length);
                      const isSel = sp.global_space_id === selectedSpaceGlobalId;

                      return (
                        <g
                          key={sp.global_space_id}
                          style={{ cursor: 'pointer' }}
                          onClick={() => onSelectSpace(sp.global_space_id)}
                        >
                          <polygon
                            points={ptsStr}
                            fill={st.fill}
                            stroke={isSel ? '#38bdf8' : st.stroke}
                            strokeWidth={isSel ? 4 : 2.2}
                            strokeDasharray={sp.status === 'UNKNOWN' ? '6 4' : undefined}
                            className={isSel ? 'space-highlight' : undefined}
                          />
                          <text
                            x={cx}
                            y={cy}
                            textAnchor="middle"
                            dominantBaseline="central"
                            fill="#ffffff"
                            fontSize={Math.max(11, Math.min(18, refW / 75))}
                            fontWeight={700}
                            style={{
                              paintOrder: 'stroke',
                              stroke: '#020617',
                              strokeWidth: 4,
                              pointerEvents: 'none',
                            }}
                          >
                            {sp.local_space_id}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>

                <div className="legend-bar">
                  <span className="legend-item">
                    <span className="dot" style={{ background: 'var(--free)' }} /> Libre
                  </span>
                  <span className="legend-item">
                    <span className="dot" style={{ background: 'var(--occupied)' }} /> Ocupado
                  </span>
                  <span className="legend-item">
                    <span className="dot" style={{ background: 'var(--unknown)' }} /> Sin evidencia suficiente
                  </span>
                  <span style={{ color: 'var(--text-muted)', marginLeft: 'auto' }}>
                    Haz clic en cualquier espacio para ver su detalle
                  </span>
                </div>
              </div>
            );
          })}
        </div>

        {/* Columna derecha: Inspector + Lista + Transiciones */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="card">
            <h2 className="card-title">Detalle del espacio</h2>
            {!selectedSpace ? (
              <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: 12.5 }}>
                Selecciona un espacio sobre el video o en la lista inferior para inspeccionar su estado y motivo.
              </p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <strong style={{ fontSize: 18 }}>{selectedSpace.local_space_id}</strong>
                  <span className={STATUS_STYLE[selectedSpace.status].badgeCls}>
                    {selectedSpace.status_label_es}
                  </span>
                </div>

                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 4 }}>
                    <span style={{ color: 'var(--text-secondary)' }}>Solidez de evidencia (heurística)</span>
                    <strong>{Math.round(selectedSpace.evidence_solidity_score * 100)}%</strong>
                  </div>
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.round(selectedSpace.evidence_solidity_score * 100)}%`,
                        background: STATUS_STYLE[selectedSpace.status].stroke,
                      }}
                    />
                  </div>
                </div>

                <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <div>
                    Visibilidad efectiva: <strong>{Math.round(selectedSpace.instant_visibility * 100)}%</strong>
                  </div>
                  <div>
                    Tiempo en estado: <strong>{selectedSpace.seconds_in_current_state.toFixed(1)} s</strong>
                  </div>
                  <div>
                    Motivo: <span style={{ color: 'var(--text-primary)' }}>{selectedSpace.reason_es}</span>
                  </div>
                </div>

                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={() => onOpenHomography(selectedSpace.camera_id, selectedSpace.global_space_id)}
                >
                  <LayoutGrid size={13} /> Ver en vista superior
                  <ArrowRight size={13} />
                </button>
              </div>
            )}
          </div>

          <div className="card">
            <h2 className="card-title">Espacios ({filteredSpaces.length})</h2>
            <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', marginBottom: 10 }}>
              {(['ALL', 'FREE', 'OCCUPIED', 'UNKNOWN'] as const).map((k) => (
                <button
                  key={k}
                  type="button"
                  className={`btn btn-sm ${filter === k ? 'btn-primary' : ''}`}
                  onClick={() => setFilter(k)}
                >
                  {k === 'ALL'
                    ? 'Todos'
                    : k === 'FREE'
                      ? 'Libres'
                      : k === 'OCCUPIED'
                        ? 'Ocupados'
                        : 'Sin evid.'}
                </button>
              ))}
            </div>
            <div className="space-list">
              {filteredSpaces.map((sp) => (
                <button
                  key={sp.global_space_id}
                  type="button"
                  className={`space-row ${sp.global_space_id === selectedSpaceGlobalId ? 'selected' : ''}`}
                  onClick={() => onSelectSpace(sp.global_space_id)}
                >
                  <strong>{sp.local_space_id}</strong>
                  <span className={STATUS_STYLE[sp.status].badgeCls}>
                    {STATUS_STYLE[sp.status].label}
                  </span>
                </button>
              ))}
            </div>
          </div>

          <div className="card">
            <h2 className="card-title">Cambios recientes</h2>
            {!sessionState || sessionState.recent_transitions.length === 0 ? (
              <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: 12 }}>
                Los cambios de ocupación aparecerán aquí automáticamente.
              </p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 190, overflowY: 'auto' }}>
                {sessionState.recent_transitions.slice(0, 12).map((tr, i) => (
                  <div
                    key={`${tr.global_space_id}-${tr.timestamp}-${i}`}
                    style={{
                      fontSize: 12,
                      padding: '6px 9px',
                      borderRadius: 7,
                      background: 'var(--bg-panel-alt)',
                      border: '1px solid var(--border)',
                    }}
                  >
                    <strong>{tr.local_space_id}</strong>: {tr.previous_status} → <strong>{tr.new_status}</strong>
                    <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>t = {tr.timestamp.toFixed(1)} s</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
