import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Maximize,
  RefreshCw,
  Sliders,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { apiClient } from '../services/apiClient';
import type {
  AppSection,
  CameraSourceDTO,
  HomographyViewDTO,
  OccupancyStatus,
  SessionStateDTO,
} from '../types/api';

interface HomographyTopDownViewProps {
  sources: CameraSourceDTO[];
  activeCameraId: string | null;
  onSelectCamera: (cameraId: string) => void;
  sessionState: SessionStateDTO | null;
  selectedSpaceGlobalId: string | null;
  onSelectSpace: (globalId: string | null) => void;
  onLocateInCamera: (cameraId: string, spaceGlobalId: string) => void;
  onOpenCalibration: (cameraId: string) => void;
  onNavigate: (section: AppSection) => void;
}

const STATUS_COLORS: Record<OccupancyStatus, { fill: string; stroke: string; label: string; badge: string }> = {
  FREE: {
    fill: 'rgba(16, 185, 129, 0.30)',
    stroke: '#10b981',
    label: 'Libre',
    badge: 'badge badge-free',
  },
  OCCUPIED: {
    fill: 'rgba(239, 68, 68, 0.35)',
    stroke: '#ef4444',
    label: 'Ocupado',
    badge: 'badge badge-occupied',
  },
  UNKNOWN: {
    fill: 'rgba(245, 158, 11, 0.25)',
    stroke: '#f59e0b',
    label: 'Sin evidencia',
    badge: 'badge badge-unknown',
  },
};

export function HomographyTopDownView({
  sources,
  activeCameraId,
  onSelectCamera,
  sessionState,
  selectedSpaceGlobalId,
  onSelectSpace,
  onLocateInCamera,
  onOpenCalibration,
  onNavigate,
}: HomographyTopDownViewProps) {
  const [data, setData] = useState<HomographyViewDTO | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [imageTick, setImageTick] = useState(0);
  const [layerMode, setLayerMode] = useState<'warped' | 'schematic' | 'mixed'>('warped');
  const [showCalHull, setShowCalHull] = useState(true);

  // Pan & Zoom
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);

  const selectedCameraId = activeCameraId ?? sources[0]?.camera_id ?? null;

  const loadView = async (camId: string) => {
    setLoading(true);
    setError(null);
    try {
      const dto = await apiClient.getHomographyView(camId);
      setData(dto);
      setImageTick((n) => n + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo cargar la vista superior.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (selectedCameraId) {
      void loadView(selectedCameraId);
    } else {
      setData(null);
    }
  }, [selectedCameraId]);

  const liveStatusMap = new Map(
    (sessionState?.spaces ?? []).map((s) => [s.global_space_id, s]),
  );

  const selectedSpace = data?.spaces.find((s) => s.global_space_id === selectedSpaceGlobalId) ?? null;

  if (sources.length === 0) {
    return (
      <div className="card">
        <h2 className="card-title">No hay cámaras configuradas</h2>
        <p style={{ color: 'var(--text-secondary)' }}>
          Agrega una fuente de video y realiza la calibración de perspectiva para ver la representación superior.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => onNavigate('sources')}>
          Ir a fuentes
        </button>
      </div>
    );
  }

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  return (
    <div>
      <div className="section-header">
        <div>
          <h1>Vista superior del parqueadero</h1>
          <p>
            Proyección rectificada del suelo calculada con la calibración real de cada cámara (sin mezclar planos independientes).
          </p>
        </div>

        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <select
            className="select select-inline"
            value={selectedCameraId ?? ''}
            onChange={(e) => onSelectCamera(e.target.value)}
          >
            {sources.map((c) => (
              <option key={c.camera_id} value={c.camera_id}>
                {c.name}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn"
            onClick={() => selectedCameraId && void loadView(selectedCameraId)}
            disabled={loading}
          >
            <RefreshCw size={14} /> Actualizar imagen
          </button>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: 14 }}>
          <span>{error}</span>
        </div>
      )}

      {data && !data.has_valid_calibration && (
        <div className="card">
          <div className="alert alert-warn" style={{ marginBottom: 14 }}>
            <AlertTriangle size={17} />
            <span>{data.invalid_reason_es}</span>
          </div>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onOpenCalibration(data.camera_id)}
          >
            <Sliders size={14} /> Ir al Paso 2 de Calibración
          </button>
        </div>
      )}

      {data && data.has_valid_calibration && (
        <>
          <div className="alert alert-info" style={{ marginBottom: 14 }}>
            <span>
              <strong>{data.unit_label_es}.</strong> {data.parallax_disclaimer_es}
            </span>
          </div>

          <div className="homography-layout">
            <div className="card" style={{ padding: 12 }}>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 8,
                  marginBottom: 10,
                  flexWrap: 'wrap',
                }}
              >
                <div style={{ display: 'flex', gap: 6 }}>
                  {(['warped', 'mixed', 'schematic'] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      className={`btn btn-sm ${layerMode === mode ? 'btn-primary' : ''}`}
                      onClick={() => setLayerMode(mode)}
                    >
                      {mode === 'warped'
                        ? 'Imagen rectificada'
                        : mode === 'mixed'
                          ? 'Mixto'
                          : 'Esquema limpio'}
                    </button>
                  ))}
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 12, marginLeft: 6 }}>
                    <input
                      type="checkbox"
                      checked={showCalHull}
                      onChange={(e) => setShowCalHull(e.target.checked)}
                    />
                    Área calibrada
                  </label>
                </div>

                <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.2).toFixed(2))))}
                  >
                    <ZoomOut size={13} />
                  </button>
                  <span style={{ fontSize: 12, minWidth: 44, textAlign: 'center' }}>
                    {Math.round(zoom * 100)}%
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setZoom((z) => Math.min(3.5, Number((z + 0.2).toFixed(2))))}
                  >
                    <ZoomIn size={13} />
                  </button>
                  <button type="button" className="btn btn-sm" onClick={resetView} title="Ajustar a pantalla">
                    <Maximize size={13} /> Ajustar
                  </button>
                </div>
              </div>

              <div
                className="homography-viewport"
                onWheel={(e) => {
                  e.preventDefault();
                  const delta = e.deltaY < 0 ? 0.14 : -0.14;
                  setZoom((z) => Math.max(0.5, Math.min(3.5, Number((z + delta).toFixed(2)))));
                }}
                onMouseDown={(e) => {
                  if ((e.target as HTMLElement).tagName.toLowerCase() === 'polygon') return;
                  dragRef.current = { startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y };
                }}
                onMouseMove={(e) => {
                  if (!dragRef.current) return;
                  setPan({
                    x: dragRef.current.origX + (e.clientX - dragRef.current.startX),
                    y: dragRef.current.origY + (e.clientY - dragRef.current.startY),
                  });
                }}
                onMouseUp={() => {
                  dragRef.current = null;
                }}
                onMouseLeave={() => {
                  dragRef.current = null;
                }}
              >
                <div
                  style={{
                    position: 'absolute',
                    inset: 0,
                    display: 'grid',
                    placeItems: 'center',
                    transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                    transformOrigin: 'center center',
                  }}
                >
                  <div style={{ position: 'relative', width: '96%', maxWidth: data.canvas_width }}>
                    {layerMode !== 'schematic' && (
                      <img
                        src={`${data.rectified_image_url}?t=${imageTick}`}
                        alt={`Vista superior rectificada de ${data.camera_name}`}
                        style={{
                          width: '100%',
                          height: 'auto',
                          display: 'block',
                          opacity: layerMode === 'mixed' ? 0.45 : 1,
                          borderRadius: 6,
                          pointerEvents: 'none',
                        }}
                      />
                    )}
                    {layerMode === 'schematic' && (
                      <div
                        style={{
                          width: '100%',
                          aspectRatio: `${data.canvas_width} / ${data.canvas_height}`,
                          background: '#0f172a',
                          borderRadius: 6,
                          border: '1px solid var(--border)',
                        }}
                      />
                    )}

                    <svg
                      viewBox={`0 0 ${data.canvas_width} ${data.canvas_height}`}
                      style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
                    >
                      {showCalHull && data.calibration_quad_canvas_px.length === 4 && (
                        <polygon
                          points={data.calibration_quad_canvas_px.map(([x, y]) => `${x},${y}`).join(' ')}
                          fill="none"
                          stroke="rgba(56, 189, 248, 0.55)"
                          strokeWidth={2}
                          strokeDasharray="8 6"
                        />
                      )}

                      {data.zones.map((z) => (
                        <polygon
                          key={z.zone_id}
                          points={z.canvas_polygon_px.map(([x, y]) => `${x},${y}`).join(' ')}
                          fill="rgba(148, 163, 184, 0.14)"
                          stroke="rgba(148, 163, 184, 0.5)"
                          strokeWidth={1.5}
                          strokeDasharray="4 4"
                        />
                      ))}

                      {data.spaces.map((sp) => {
                        const live = liveStatusMap.get(sp.global_space_id);
                        const effStatus: OccupancyStatus = live ? live.status : sp.status;
                        const st = STATUS_COLORS[effStatus];
                        const pts = sp.canvas_polygon_px.map(([x, y]) => `${x},${y}`).join(' ');
                        const cx =
                          sp.canvas_polygon_px.reduce((a, p) => a + p[0], 0) /
                          Math.max(1, sp.canvas_polygon_px.length);
                        const cy =
                          sp.canvas_polygon_px.reduce((a, p) => a + p[1], 0) /
                          Math.max(1, sp.canvas_polygon_px.length);
                        const isSel = sp.global_space_id === selectedSpaceGlobalId;

                        return (
                          <g
                            key={sp.global_space_id}
                            style={{ cursor: 'pointer' }}
                            onClick={() => onSelectSpace(sp.global_space_id)}
                          >
                            <polygon
                              points={pts}
                              fill={st.fill}
                              stroke={isSel ? '#38bdf8' : !sp.projection_reliable ? '#fbbf24' : st.stroke}
                              strokeWidth={isSel ? 4 : 2.2}
                              strokeDasharray={!sp.projection_reliable ? '5 3' : undefined}
                            />
                            <text
                              x={cx}
                              y={cy}
                              textAnchor="middle"
                              dominantBaseline="central"
                              fill="#ffffff"
                              fontSize={13}
                              fontWeight={700}
                              style={{
                                paintOrder: 'stroke',
                                stroke: '#020617',
                                strokeWidth: 3.5,
                                pointerEvents: 'none',
                              }}
                            >
                              {sp.space_id}
                            </text>
                          </g>
                        );
                      })}

                      {data.projected_vehicles.map((v) => (
                        <circle
                          key={`veh-${v.track_id}`}
                          cx={v.canvas_contact_px[0]}
                          cy={v.canvas_contact_px[1]}
                          r={6}
                          fill="#38bdf8"
                          stroke="#ffffff"
                          strokeWidth={1.8}
                        />
                      ))}
                    </svg>
                  </div>
                </div>
              </div>

              <div className="legend-bar">
                <span className="legend-item">
                  <span className="dot" style={{ background: 'var(--free)' }} /> Libre
                </span>
                <span className="legend-item">
                  <span className="dot" style={{ background: 'var(--occupied)' }} /> Ocupado
                </span>
                <span className="legend-item">
                  <span className="dot" style={{ background: 'var(--unknown)' }} /> Sin evidencia
                </span>
                <span className="legend-item">
                  <span className="dot" style={{ background: 'var(--accent)' }} /> Vehículo proyectado
                </span>
                <span style={{ color: 'var(--text-muted)', marginLeft: 'auto' }}>
                  Rueda para zoom · Arrastra para mover
                </span>
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div className="card">
                <h2 className="card-title">Espacio seleccionado</h2>
                {!selectedSpace ? (
                  <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: 12.5 }}>
                    Haz clic en cualquier plaza del plano superior para inspeccionar su fiabilidad y localizarla en la cámara original.
                  </p>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    {(() => {
                      const live = liveStatusMap.get(selectedSpace.global_space_id);
                      const effStatus: OccupancyStatus = live ? live.status : selectedSpace.status;
                      const st = STATUS_COLORS[effStatus];
                      return (
                        <>
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                            <strong style={{ fontSize: 18 }}>{selectedSpace.space_id}</strong>
                            <span className={st.badge}>{st.label}</span>
                          </div>
                          {!selectedSpace.projection_reliable && (
                            <div className="alert alert-warn" style={{ fontSize: 12, padding: '7px 10px' }}>
                              <AlertTriangle size={14} />
                              <span>
                                Proyección fuera del área más fiable ({Math.round(selectedSpace.outside_hull_ratio * 100)}% fuera).
                              </span>
                            </div>
                          )}
                          <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
                            {selectedSpace.diagnosis_summary_es}
                          </div>
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() => onLocateInCamera(data.camera_id, selectedSpace.global_space_id)}
                          >
                            <ArrowLeft size={13} /> Localizar en cámara original
                          </button>
                        </>
                      );
                    })()}
                  </div>
                )}
              </div>

              {data.recommendations_es.length > 0 && (
                <div className="card">
                  <h2 className="card-title">Notas de calibración</h2>
                  <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--text-secondary)', fontSize: 12, display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {data.recommendations_es.map((rec, i) => (
                      <li key={i}>{rec}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
