import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Hand,
  Maximize,
  Plus,
  Redo2,
  Save,
  Trash2,
  Undo2,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { RowToolsPanel } from '../components/Calibration/RowToolsPanel';
import { apiClient } from '../services/apiClient';
import type {
  AppSection,
  CalibrationWizardStateDTO,
  CameraSourceDTO,
  Point2D,
} from '../types/api';

interface CalibrationWizardViewProps {
  sources: CameraSourceDTO[];
  activeCameraId: string | null;
  onSelectCamera: (cameraId: string) => void;
  onSaved: () => Promise<void>;
  onNavigate: (section: AppSection) => void;
}

const STEPS = [
  { num: 1, stage: 'parking_area', label: 'Zona de parqueo' },
  { num: 2, stage: 'calibration', label: 'Perspectiva' },
  { num: 3, stage: 'row_detection', label: 'Detectar filas' },
  { num: 4, stage: 'space_editing', label: 'Ajustar plazas' },
  { num: 5, stage: 'review_save', label: 'Revisar y guardar' },
] as const;

type DrawMode =
  | 'none'
  | 'pan'
  | 'zone'
  | 'manual_row'
  | 'polygon'
  | 'add_divider'
  | 'remove_divider';

type DragTarget =
  | { kind: 'roi'; index: number }
  | { kind: 'cal'; index: number }
  | { kind: 'row_move'; rowId: string; startPt: Point2D }
  | { kind: 'row_corner'; rowId: string; cornerKey: string }
  | { kind: 'row_rail'; rowId: string; rail: 'front' | 'back'; startPt: Point2D }
  | { kind: 'divider'; rowId: string; index: number; endpoint: 'whole' | 'front' | 'back' }
  | { kind: 'vertex'; spaceId: string; index: number };

function midpoint(a: Point2D, b: Point2D): Point2D {
  return [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
}

function buildManualRowPreview(
  f0: Point2D,
  f1: Point2D,
  cursor: Point2D,
  count = 4,
): { band: Point2D[]; dividers: [Point2D, Point2D][] } {
  const fm = midpoint(f0, f1);
  const dx = cursor[0] - fm[0];
  const dy = cursor[1] - fm[1];
  const b0: Point2D = [f0[0] + dx, f0[1] + dy];
  const b1: Point2D = [f1[0] + dx, f1[1] + dy];
  const divs: [Point2D, Point2D][] = [];
  for (let i = 0; i <= count; i++) {
    const t = i / count;
    divs.push([
      [f0[0] + t * (f1[0] - f0[0]), f0[1] + t * (f1[1] - f0[1])],
      [b0[0] + t * (b1[0] - b0[0]), b0[1] + t * (b1[1] - b0[1])],
    ]);
  }
  return { band: [f0, f1, b1, b0], dividers: divs };
}

function getLiveRowPoints(
  rowId: string,
  fPtsOrig: Point2D[],
  bPtsOrig: Point2D[],
  drag: DragTarget | null,
  dragPos: Point2D | null,
): { fPts: Point2D[]; bPts: Point2D[] } {
  const fPts = fPtsOrig.map((p): Point2D => [p[0], p[1]]);
  const bPts = bPtsOrig.map((p): Point2D => [p[0], p[1]]);
  if (!drag || !dragPos) return { fPts, bPts };
  if (drag.kind === 'row_move' && drag.rowId === rowId) {
    const dx = dragPos[0] - drag.startPt[0];
    const dy = dragPos[1] - drag.startPt[1];
    return {
      fPts: fPts.map(([x, y]): Point2D => [x + dx, y + dy]),
      bPts: bPts.map(([x, y]): Point2D => [x + dx, y + dy]),
    };
  }
  if (drag.kind === 'row_rail' && drag.rowId === rowId) {
    const dx = dragPos[0] - drag.startPt[0];
    const dy = dragPos[1] - drag.startPt[1];
    if (drag.rail === 'front') {
      return { fPts: fPts.map(([x, y]): Point2D => [x + dx, y + dy]), bPts };
    }
    return { fPts, bPts: bPts.map(([x, y]): Point2D => [x + dx, y + dy]) };
  }
  if (drag.kind === 'row_corner' && drag.rowId === rowId) {
    if (drag.cornerKey === 'f0' && fPts.length >= 1) fPts[0] = dragPos;
    else if (drag.cornerKey === 'f1' && fPts.length >= 2) fPts[fPts.length - 1] = dragPos;
    else if (drag.cornerKey === 'b0' && bPts.length >= 1) bPts[0] = dragPos;
    else if (drag.cornerKey === 'b1' && bPts.length >= 2) bPts[bPts.length - 1] = dragPos;
    else if (drag.cornerKey === 'f_bend') {
      if (fPts.length >= 3) fPts[1] = dragPos;
      else if (fPts.length === 2) fPts.splice(1, 0, dragPos);
    } else if (drag.cornerKey === 'b_bend') {
      if (bPts.length >= 3) bPts[1] = dragPos;
      else if (bPts.length === 2) bPts.splice(1, 0, dragPos);
    }
  }
  return { fPts, bPts };
}

export function CalibrationWizardView({
  sources,
  activeCameraId,
  onSelectCamera,
  onSaved,
  onNavigate,
}: CalibrationWizardViewProps) {
  const [state, setState] = useState<CalibrationWizardStateDTO | null>(null);
  const [loading, setLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [previewTick, setPreviewTick] = useState(0);
  const [refTick, setRefTick] = useState(0);
  const [refSecond, setRefSecond] = useState(0);

  // Zoom & Pan del lienzo
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const panDragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);

  // Modos de dibujo e interacción
  const [drawMode, setDrawMode] = useState<DrawMode>('none');
  const [draftPoints, setDraftPoints] = useState<Point2D[]>([]);
  const [hoverImgPt, setHoverImgPt] = useState<Point2D | null>(null);
  const [zoneType, setZoneType] = useState<'driving_lane' | 'obstacle' | 'outside'>('driving_lane');
  const [renameInput, setRenameInput] = useState('');

  const svgRef = useRef<SVGSVGElement | null>(null);
  const canvasWrapRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<DragTarget | null>(null);
  const dragMovedRef = useRef(false);
  const justDraggedRef = useRef(false);
  const [dragPos, setDragPos] = useState<Point2D | null>(null);

  const selectedCameraId = activeCameraId ?? sources[0]?.camera_id ?? null;

  const initSession = async (camId: string, opts?: { forceReload?: boolean; timestampSec?: number }) => {
    setLoading(true);
    setError(null);
    try {
      const dto = await apiClient.initCalibrationSession(camId, {
        force_reload: opts?.forceReload,
        timestamp_sec: opts?.timestampSec,
      });
      setState(dto);
      setRefSecond(dto.reference_timestamp_sec);
      setPreviewTick((n) => n + 1);
      setRefTick((n) => n + 1);
      setDrawMode('none');
      setDraftPoints([]);
      setZoom(1);
      setPan({ x: 0, y: 0 });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo abrir el asistente.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (selectedCameraId) {
      void initSession(selectedCameraId);
    } else {
      setState(null);
    }
  }, [selectedCameraId]);

  // Listener no-pasivo de rueda para evitar scroll accidental de la página al hacer zoom.
  useEffect(() => {
    const el = canvasWrapRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const d = e.deltaY < 0 ? 0.2 : -0.2;
      setZoom((prev) => {
        const next = Math.max(1, Math.min(4, Number((prev + d).toFixed(2))));
        if (next <= 1.01) setPan({ x: 0, y: 0 });
        return next;
      });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [state?.camera_id, state?.stage]);

  // Tecla Escape cancela herramienta de dibujo activa sin perder trabajo.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && drawMode !== 'none') {
        setDrawMode('none');
        setDraftPoints([]);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [drawMode]);

  const sendAction = async (action: string, payload: Record<string, unknown> = {}) => {
    if (!state) return;
    setBusy(true);
    setError(null);
    try {
      const next = await apiClient.applyCalibrationAction(state.camera_id, action, payload);
      setState(next);
      if (
        action.includes('cal') ||
        action === 'set_stall_angle' ||
        action === 'reset_calibration' ||
        action === 'set_stage'
      ) {
        setPreviewTick((n) => n + 1);
      }
      if (action === 'save') {
        await onSaved();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo aplicar el cambio.');
    } finally {
      setBusy(false);
    }
  };

  const clientToSvgPoint = (evt: React.MouseEvent<SVGElement>): Point2D => {
    const svg = svgRef.current;
    if (!svg || !state) return [0, 0];
    const rect = svg.getBoundingClientRect();
    const [rw, rh] = state.reference_resolution;
    const x = ((evt.clientX - rect.left) / Math.max(1, rect.width)) * rw;
    const y = ((evt.clientY - rect.top) / Math.max(1, rect.height)) * rh;
    return [
      Math.max(0, Math.min(rw, Number(x.toFixed(1)))),
      Math.max(0, Math.min(rh, Number(y.toFixed(1)))),
    ];
  };

  const handleSvgClick = async (evt: React.MouseEvent<SVGSVGElement>) => {
    if (!state) return;
    if (justDraggedRef.current) {
      justDraggedRef.current = false;
      return;
    }
    if (drawMode === 'none' || drawMode === 'pan') return;
    const pt = clientToSvgPoint(evt);

    if (drawMode === 'add_divider') {
      setDrawMode('none');
      await sendAction('add_row_divider', { row_id: state.selected_row_id ?? '', point_px: pt });
      return;
    }

    if (drawMode === 'manual_row') {
      if (draftPoints.length === 1) {
        const len = Math.hypot(pt[0] - draftPoints[0][0], pt[1] - draftPoints[0][1]);
        if (len < 20) {
          setError('El frente de la fila debe medir al menos 20 px. Haz clic más lejos del primer punto.');
          return;
        }
      }
      const nextPts = [...draftPoints, pt];
      setDraftPoints(nextPts);
      setError(null);
      if (nextPts.length === 3) {
        const f0 = nextPts[0];
        const f1 = nextPts[1];
        const fm = midpoint(f0, f1);
        const dx = pt[0] - fm[0];
        const dy = pt[1] - fm[1];
        const backRail: [Point2D, Point2D] = [
          [f0[0] + dx, f0[1] + dy],
          [f1[0] + dx, f1[1] + dy],
        ];
        setDrawMode('none');
        setDraftPoints([]);
        await sendAction('add_manual_row', {
          front_rail_px: [f0, f1],
          back_rail_px: backRail,
          expected_count: 4,
        });
      }
      return;
    }

    const nextPts = [...draftPoints, pt];
    setDraftPoints(nextPts);
    if (drawMode === 'polygon' && nextPts.length === 4) {
      setDrawMode('none');
      setDraftPoints([]);
      await sendAction('add_manual_polygon', { polygon_px: nextPts });
    }
  };

  const handleSvgMouseUp = async () => {
    panDragRef.current = null;
    const drag = dragRef.current;
    const pt = dragPos;
    const didMove = dragMovedRef.current;
    dragRef.current = null;
    dragMovedRef.current = false;
    setDragPos(null);
    if (didMove) {
      justDraggedRef.current = true;
      window.setTimeout(() => {
        justDraggedRef.current = false;
      }, 120);
    }
    if (!drag || !pt || !state) return;

    if (drag.kind === 'roi') {
      await sendAction('move_roi_corner', { index: drag.index, point_px: pt });
    } else if (drag.kind === 'cal') {
      await sendAction('move_cal_corner', { index: drag.index, point_px: pt });
    } else if (drag.kind === 'row_move') {
      const dx = pt[0] - drag.startPt[0];
      const dy = pt[1] - drag.startPt[1];
      if (Math.hypot(dx, dy) >= 2) {
        await sendAction('translate_row', { row_id: drag.rowId, delta_px: [dx, dy] });
      }
    } else if (drag.kind === 'row_corner') {
      await sendAction('move_row_corner', {
        row_id: drag.rowId,
        corner_key: drag.cornerKey,
        point_px: pt,
      });
    } else if (drag.kind === 'row_rail') {
      const dx = pt[0] - drag.startPt[0];
      const dy = pt[1] - drag.startPt[1];
      if (Math.hypot(dx, dy) >= 2) {
        await sendAction('move_row_rail', {
          row_id: drag.rowId,
          rail: drag.rail,
          delta_px: [dx, dy],
        });
      }
    } else if (drag.kind === 'divider') {
      await sendAction('move_row_divider_handle', {
        row_id: drag.rowId,
        divider_index: drag.index,
        endpoint: drag.endpoint,
        point_px: pt,
      });
    } else if (drag.kind === 'vertex') {
      await sendAction('move_space_vertex', {
        space_id: drag.spaceId,
        vertex_index: drag.index,
        point_px: pt,
      });
    }
  };

  if (sources.length === 0) {
    return (
      <div className="card">
        <h2 className="card-title">Primero agrega una fuente de video</h2>
        <p style={{ color: 'var(--text-secondary)' }}>
          Necesitas al menos un video o cámara conectada para abrir el asistente de calibración y espacios.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => onNavigate('sources')}>
          Ir a fuentes
        </button>
      </div>
    );
  }

  const [refW, refH] = state?.reference_resolution ?? [1280, 720];
  const handleR = Math.max(5.5, 9.5 / Math.max(1, zoom));
  const selectedSpace = state?.spaces.find((sp) => sp.space_id === state.selected_space_id) ?? null;
  const selectedRowId = state?.selected_row_id ?? null;

  const isRowDrawingActive =
    drawMode === 'manual_row' || drawMode === 'zone' || drawMode === 'polygon' || drawMode === 'add_divider';

  const manualPreview =
    drawMode === 'manual_row' && draftPoints.length === 2 && hoverImgPt
      ? buildManualRowPreview(draftPoints[0], draftPoints[1], hoverImgPt, 4)
      : null;

  return (
    <div>
      <div className="section-header">
        <div>
          <h1>Asistente de calibración y espacios</h1>
          <p>{state ? state.step_instruction_es : 'Cargando asistente…'}</p>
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
          {state?.has_unsaved_changes && (
            <span className="badge badge-unknown">Cambios sin guardar</span>
          )}
        </div>
      </div>

      {/* Stepper superior */}
      <div className="stepper">
        {STEPS.map((st) => (
          <button
            key={st.stage}
            type="button"
            className={`step-pill ${state?.stage === st.stage ? 'active' : ''}`}
            disabled={!state || busy}
            onClick={() => {
              setDrawMode('none');
              setDraftPoints([]);
              void sendAction('set_stage', { stage: st.stage });
            }}
          >
            <span className="step-num">{st.num}</span>
            <span>{st.label}</span>
          </button>
        ))}
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: 12 }}>
          <span>{error}</span>
        </div>
      )}

      {loading || !state ? (
        <div className="card">
          <p style={{ margin: 0, color: 'var(--text-secondary)' }}>
            Preparando fotograma de referencia y asistente…
          </p>
        </div>
      ) : (
        <>
          {/* Barra compacta de Zoom / Pan */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 6,
              marginBottom: 8,
              flexWrap: 'wrap',
            }}
          >
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
              title="Alejar"
            >
              <ZoomOut size={13} />
            </button>
            <span style={{ fontSize: 12, minWidth: 44, textAlign: 'center' }}>
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setZoom((z) => Math.min(4, Number((z + 0.25).toFixed(2))))}
              title="Acercar"
            >
              <ZoomIn size={13} />
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
              }}
              title="Ajustar imagen"
            >
              <Maximize size={13} /> Encuadrar
            </button>
            <button
              type="button"
              className={`btn btn-sm ${drawMode === 'pan' ? 'btn-primary' : ''}`}
              onClick={() => setDrawMode(drawMode === 'pan' ? 'none' : 'pan')}
              title="Mover la vista"
            >
              <Hand size={13} /> Mover vista
            </button>
          </div>

          <div className="wizard-grid">
            {/* Lienzo principal */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className={state.stage === 'calibration' ? 'grid-2' : ''}>
                <div
                  ref={canvasWrapRef}
                  className="wizard-canvas-wrap"
                  style={{ overflow: 'hidden' }}
                >
                  <div
                    style={{
                      position: 'relative',
                      width: '100%',
                      transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                      transformOrigin: 'center center',
                    }}
                  >
                    <img
                      src={`${state.reference_image_url}?t=${refTick}`}
                      alt="Fotograma de referencia de la cámara"
                    />
                    <svg
                      ref={svgRef}
                      viewBox={`0 0 ${refW} ${refH}`}
                      style={{
                        cursor:
                          drawMode === 'pan'
                            ? 'grab'
                            : isRowDrawingActive
                              ? 'crosshair'
                              : drawMode === 'remove_divider'
                                ? 'not-allowed'
                                : 'default',
                      }}
                      onClick={handleSvgClick}
                      onMouseDown={(e) => {
                        if (drawMode === 'pan' || e.button === 1) {
                          panDragRef.current = {
                            startX: e.clientX,
                            startY: e.clientY,
                            origX: pan.x,
                            origY: pan.y,
                          };
                        }
                      }}
                      onMouseMove={(e) => {
                        if (panDragRef.current) {
                          setPan({
                            x: panDragRef.current.origX + (e.clientX - panDragRef.current.startX),
                            y: panDragRef.current.origY + (e.clientY - panDragRef.current.startY),
                          });
                          return;
                        }
                        const pt = clientToSvgPoint(e);
                        if (isRowDrawingActive) setHoverImgPt(pt);
                        if (dragRef.current) {
                          dragMovedRef.current = true;
                          setDragPos(pt);
                        }
                      }}
                      onMouseUp={handleSvgMouseUp}
                      onMouseLeave={() => {
                        setHoverImgPt(null);
                        void handleSvgMouseUp();
                      }}
                    >
                      {/* Paso 1: ROI y zonas excluidas */}
                      {state.stage === 'parking_area' && (
                        <>
                          {state.search_roi_px.length >= 3 && (
                            <polygon
                              points={state.search_roi_px
                                .map((p, idx) =>
                                  dragRef.current?.kind === 'roi' && dragRef.current.index === idx && dragPos
                                    ? `${dragPos[0]},${dragPos[1]}`
                                    : `${p[0]},${p[1]}`,
                                )
                                .join(' ')}
                              fill="rgba(56, 189, 248, 0.14)"
                              stroke="#38bdf8"
                              strokeWidth={3 / zoom}
                            />
                          )}
                          {state.search_roi_px.map((p, idx) => {
                            const pt =
                              dragRef.current?.kind === 'roi' && dragRef.current.index === idx && dragPos
                                ? dragPos
                                : p;
                            return (
                              <circle
                                key={`roi-${idx}`}
                                cx={pt[0]}
                                cy={pt[1]}
                                r={handleR}
                                fill="#0ea5e9"
                                stroke="#fff"
                                strokeWidth={2 / zoom}
                                style={{ cursor: 'grab' }}
                                onMouseDown={(e) => {
                                  if (drawMode !== 'none') return;
                                  e.stopPropagation();
                                  dragRef.current = { kind: 'roi', index: idx };
                                  setDragPos(pt);
                                }}
                              />
                            );
                          })}
                          {state.zones.map((z) => (
                            <polygon
                              key={z.zone_id}
                              points={z.polygon_px.map(([x, y]) => `${x},${y}`).join(' ')}
                              fill="rgba(239, 68, 68, 0.25)"
                              stroke="#ef4444"
                              strokeWidth={2 / zoom}
                              strokeDasharray="6 4"
                            />
                          ))}
                        </>
                      )}

                      {/* Paso 2: Malla de calibración proyectiva */}
                      {state.stage === 'calibration' && (
                        <>
                          {state.projected_grid_lines_px.map((seg, i) => (
                            <line
                              key={`gl-${i}`}
                              x1={seg[0][0]}
                              y1={seg[0][1]}
                              x2={seg[1][0]}
                              y2={seg[1][1]}
                              stroke="rgba(56, 189, 248, 0.55)"
                              strokeWidth={1.6 / zoom}
                            />
                          ))}
                          {state.calibration_quad_px.length === 4 && (
                            <polygon
                              points={state.calibration_quad_px
                                .map((p, idx) =>
                                  dragRef.current?.kind === 'cal' && dragRef.current.index === idx && dragPos
                                    ? `${dragPos[0]},${dragPos[1]}`
                                    : `${p[0]},${p[1]}`,
                                )
                                .join(' ')}
                              fill="rgba(16, 185, 129, 0.10)"
                              stroke="#10b981"
                              strokeWidth={3 / zoom}
                            />
                          )}
                          {state.calibration_quad_px.map((p, idx) => {
                            const labels = ['Fondo Izq', 'Fondo Der', 'Frente Der', 'Frente Izq'];
                            const pt =
                              dragRef.current?.kind === 'cal' && dragRef.current.index === idx && dragPos
                                ? dragPos
                                : p;
                            return (
                              <g key={`cal-${idx}`}>
                                <circle
                                  cx={pt[0]}
                                  cy={pt[1]}
                                  r={handleR}
                                  fill="#10b981"
                                  stroke="#fff"
                                  strokeWidth={2.2 / zoom}
                                  style={{ cursor: 'grab' }}
                                  onMouseDown={(e) => {
                                    e.stopPropagation();
                                    dragRef.current = { kind: 'cal', index: idx };
                                    setDragPos(pt);
                                  }}
                                />
                                <text
                                  x={pt[0]}
                                  y={pt[1] - 13 / zoom}
                                  textAnchor="middle"
                                  fill="#fff"
                                  fontSize={12 / zoom}
                                  fontWeight={700}
                                  style={{ paintOrder: 'stroke', stroke: '#020617', strokeWidth: 3 / zoom, pointerEvents: 'none' }}
                                >
                                  {labels[idx]}
                                </text>
                              </g>
                            );
                          })}
                        </>
                      )}

                      {/* Paso 3: Bandas, previsualización de plazas y controles completos */}
                      {state.stage === 'row_detection' &&
                        state.detected_rows.map((r) => {
                          if (r.front_rail_px.length < 2 || r.back_rail_px.length < 2) return null;
                          const isSel = r.row_id === selectedRowId;
                          const fPtsBase = r.front_points_px?.length ? r.front_points_px : r.front_rail_px;
                          const bPtsBase = r.back_points_px?.length ? r.back_points_px : r.back_rail_px;
                          const { fPts, bPts } = getLiveRowPoints(r.row_id, fPtsBase, bPtsBase, dragRef.current, dragPos);
                          const bandPts = [...fPts, ...[...bPts].reverse()];
                          const center = midpoint(
                            midpoint(fPts[0], fPts[fPts.length - 1]),
                            midpoint(bPts[0], bPts[bPts.length - 1]),
                          );
                          const strokeCol = isSel ? '#38bdf8' : r.active ? '#10b981' : '#64748b';
                          const fillCol = isSel
                            ? 'rgba(56, 189, 248, 0.22)'
                            : r.active
                              ? 'rgba(16, 185, 129, 0.16)'
                              : 'rgba(148, 163, 184, 0.12)';

                          return (
                            <g key={r.row_id}>
                              <polygon
                                points={bandPts.map(([x, y]) => `${x},${y}`).join(' ')}
                                fill={fillCol}
                                stroke={strokeCol}
                                strokeWidth={(isSel ? 3 : 2) / zoom}
                                style={{ cursor: isRowDrawingActive ? 'crosshair' : 'pointer' }}
                                onClick={(e) => {
                                  if (drawMode !== 'none' || justDraggedRef.current) return;
                                  e.stopPropagation();
                                  void sendAction('select_row', { row_id: r.row_id });
                                }}
                              />
                              {/* Previsualización de plazas de la fila */}
                              {(r.preview_polygons_px ?? []).map((poly, pi) => (
                                <polygon
                                  key={`${r.row_id}-prev-${pi}`}
                                  points={poly.map(([x, y]) => `${x},${y}`).join(' ')}
                                  fill="none"
                                  stroke={isSel ? 'rgba(255,255,255,0.65)' : 'rgba(16,185,129,0.55)'}
                                  strokeWidth={1.3 / zoom}
                                  style={{ pointerEvents: 'none' }}
                                />
                              ))}
                              <text
                                x={center[0]}
                                y={center[1] - 10 / zoom}
                                textAnchor="middle"
                                fill="#fff"
                                fontSize={13 / zoom}
                                fontWeight={700}
                                style={{ paintOrder: 'stroke', stroke: '#020617', strokeWidth: 3.5 / zoom, pointerEvents: 'none' }}
                              >
                                {r.row_id} ({r.estimated_stall_count})
                              </text>

                              {/* Controles de edición de fila seleccionada */}
                              {isSel && !isRowDrawingActive && (
                                <>
                                  {/* Límites frente / fondo arrastrables */}
                                  <polyline
                                    points={fPts.map(([x, y]) => `${x},${y}`).join(' ')}
                                    fill="none"
                                    stroke="#0ea5e9"
                                    strokeWidth={10 / zoom}
                                    strokeOpacity={0.28}
                                    style={{ cursor: 'ns-resize' }}
                                    onMouseDown={(e) => {
                                      if (drawMode !== 'none') return;
                                      e.stopPropagation();
                                      const pt = clientToSvgPoint(e);
                                      dragRef.current = { kind: 'row_rail', rowId: r.row_id, rail: 'front', startPt: pt };
                                      setDragPos(pt);
                                    }}
                                  />
                                  <polyline
                                    points={bPts.map(([x, y]) => `${x},${y}`).join(' ')}
                                    fill="none"
                                    stroke="#38bdf8"
                                    strokeWidth={10 / zoom}
                                    strokeOpacity={0.28}
                                    style={{ cursor: 'ns-resize' }}
                                    onMouseDown={(e) => {
                                      if (drawMode !== 'none') return;
                                      e.stopPropagation();
                                      const pt = clientToSvgPoint(e);
                                      dragRef.current = { kind: 'row_rail', rowId: r.row_id, rail: 'back', startPt: pt };
                                      setDragPos(pt);
                                    }}
                                  />

                                  {/* Divisores editables (quitar clicando si está en modo remove_divider) */}
                                  {(r.divider_lines_px ?? []).map((seg, di) => {
                                    if (seg.length < 2) return null;
                                    const activeDivDrag =
                                      dragRef.current?.kind === 'divider' &&
                                      dragRef.current.rowId === r.row_id &&
                                      dragRef.current.index === di &&
                                      dragPos;
                                    const p1 = activeDivDrag && dragRef.current?.kind === 'divider' && dragRef.current.endpoint === 'front' ? dragPos : seg[0];
                                    const p2 = activeDivDrag && dragRef.current?.kind === 'divider' && dragRef.current.endpoint === 'back' ? dragPos : seg[1];
                                    return (
                                      <line
                                        key={`d3-${r.row_id}-${di}`}
                                        x1={p1[0]}
                                        y1={p1[1]}
                                        x2={p2[0]}
                                        y2={p2[1]}
                                        stroke={drawMode === 'remove_divider' ? '#ef4444' : '#38bdf8'}
                                        strokeWidth={(drawMode === 'remove_divider' ? 6 : 2.5) / zoom}
                                        strokeOpacity={0.85}
                                        style={{ cursor: drawMode === 'remove_divider' ? 'not-allowed' : 'ew-resize' }}
                                        onClick={(e) => {
                                          if (drawMode === 'remove_divider') {
                                            e.stopPropagation();
                                            setDrawMode('none');
                                            void sendAction('remove_row_divider', { row_id: r.row_id, divider_index: di });
                                          }
                                        }}
                                        onMouseDown={(e) => {
                                          if (drawMode !== 'none') return;
                                          e.stopPropagation();
                                          dragRef.current = { kind: 'divider', rowId: r.row_id, index: di, endpoint: 'whole' };
                                          setDragPos(clientToSvgPoint(e));
                                        }}
                                      />
                                    );
                                  })}

                                  {/* Asa central para mover toda la fila */}
                                  <circle
                                    cx={center[0]}
                                    cy={center[1]}
                                    r={handleR * 1.15}
                                    fill="#f59e0b"
                                    stroke="#fff"
                                    strokeWidth={2 / zoom}
                                    style={{ cursor: 'move' }}
                                    onMouseDown={(e) => {
                                      e.stopPropagation();
                                      const pt = clientToSvgPoint(e);
                                      dragRef.current = { kind: 'row_move', rowId: r.row_id, startPt: pt };
                                      setDragPos(pt);
                                    }}
                                  />

                                  {/* Asas de extremos y curvatura */}
                                  {([
                                    ['f0', fPts[0]],
                                    ['f1', fPts[fPts.length - 1]],
                                    ['b0', bPts[0]],
                                    ['b1', bPts[bPts.length - 1]],
                                  ] as [string, Point2D][]).map(([key, pt]) => (
                                    <circle
                                      key={`rc-${r.row_id}-${key}`}
                                      cx={pt[0]}
                                      cy={pt[1]}
                                      r={handleR}
                                      fill="#ffffff"
                                      stroke="#0284c7"
                                      strokeWidth={2.2 / zoom}
                                      style={{ cursor: 'grab' }}
                                      onMouseDown={(e) => {
                                        e.stopPropagation();
                                        dragRef.current = { kind: 'row_corner', rowId: r.row_id, cornerKey: key };
                                        setDragPos(pt);
                                      }}
                                    />
                                  ))}
                                  {([
                                    ['f_bend', fPts.length >= 3 ? fPts[1] : midpoint(fPts[0], fPts[fPts.length - 1])],
                                    ['b_bend', bPts.length >= 3 ? bPts[1] : midpoint(bPts[0], bPts[bPts.length - 1])],
                                  ] as [string, Point2D][]).map(([key, pt]) => (
                                    <circle
                                      key={`rb-${r.row_id}-${key}`}
                                      cx={pt[0]}
                                      cy={pt[1]}
                                      r={handleR * 0.78}
                                      fill="#38bdf8"
                                      stroke="#fff"
                                      strokeWidth={1.8 / zoom}
                                      style={{ cursor: 'ns-resize' }}
                                      onMouseDown={(e) => {
                                        e.stopPropagation();
                                        dragRef.current = { kind: 'row_corner', rowId: r.row_id, cornerKey: key };
                                        setDragPos(pt);
                                      }}
                                    />
                                  ))}
                                </>
                              )}
                            </g>
                          );
                        })}

                      {/* Pasos 4 y 5: Espacios + edición completa de filas y divisores compartidos */}
                      {(state.stage === 'space_editing' || state.stage === 'review_save') && (
                        <>
                          {state.spaces.map((sp) => {
                            const isSel = sp.space_id === state.selected_space_id;
                            const color =
                              sp.bucket === 'conflict'
                                ? '#ef4444'
                                : sp.bucket === 'review'
                                  ? '#f59e0b'
                                  : '#10b981';
                            const fill =
                              sp.bucket === 'conflict'
                                ? 'rgba(239, 68, 68, 0.25)'
                                : sp.bucket === 'review'
                                  ? 'rgba(245, 158, 11, 0.22)'
                                  : 'rgba(16, 185, 129, 0.20)';
                            const pts = sp.polygon_px.map((p, idx) =>
                              isSel && dragRef.current?.kind === 'vertex' && dragRef.current.index === idx && dragPos
                                ? dragPos
                                : p,
                            );
                            const cx = pts.reduce((a, p) => a + p[0], 0) / Math.max(1, pts.length);
                            const cy = pts.reduce((a, p) => a + p[1], 0) / Math.max(1, pts.length);
                            return (
                              <g key={sp.space_id}>
                                <polygon
                                  points={pts.map(([x, y]) => `${x},${y}`).join(' ')}
                                  fill={fill}
                                  stroke={isSel ? '#38bdf8' : color}
                                  strokeWidth={(isSel ? 3.2 : 2) / zoom}
                                  style={{ cursor: isRowDrawingActive ? 'crosshair' : 'pointer' }}
                                  onClick={(e) => {
                                    if (drawMode !== 'none') return;
                                    e.stopPropagation();
                                    setRenameInput(sp.space_id);
                                    void sendAction('select_space', { space_id: sp.space_id });
                                    if (sp.row_id) {
                                      void sendAction('select_row', { row_id: sp.row_id });
                                    }
                                  }}
                                />
                                <text
                                  x={cx}
                                  y={cy}
                                  textAnchor="middle"
                                  dominantBaseline="central"
                                  fill="#fff"
                                  fontSize={12 / zoom}
                                  fontWeight={700}
                                  style={{ paintOrder: 'stroke', stroke: '#020617', strokeWidth: 3 / zoom, pointerEvents: 'none' }}
                                >
                                  {sp.space_id}
                                </text>
                                {isSel &&
                                  state.stage === 'space_editing' &&
                                  drawMode === 'none' &&
                                  pts.map((pt, vidx) => (
                                    <circle
                                      key={`v-${sp.space_id}-${vidx}`}
                                      cx={pt[0]}
                                      cy={pt[1]}
                                      r={handleR * 0.85}
                                      fill="#38bdf8"
                                      stroke="#fff"
                                      strokeWidth={2 / zoom}
                                      style={{ cursor: 'grab' }}
                                      onMouseDown={(e) => {
                                        e.stopPropagation();
                                        dragRef.current = { kind: 'vertex', spaceId: sp.space_id, index: vidx };
                                        setDragPos(pt);
                                      }}
                                    />
                                  ))}
                              </g>
                            );
                          })}

                          {/* Contorno y controles de fila seleccionada en Paso 4 */}
                          {state.stage === 'space_editing' &&
                            selectedRowId &&
                            (() => {
                              const erow = state.editable_rows.find((r) => r.row_id === selectedRowId);
                              if (!erow) return null;
                              const fBase = erow.front_points_px?.length ? erow.front_points_px : erow.front_rail_px;
                              const bBase = erow.back_points_px?.length ? erow.back_points_px : erow.back_rail_px;
                              if (fBase.length < 2 || bBase.length < 2) return null;
                              const { fPts, bPts } = getLiveRowPoints(erow.row_id, fBase, bBase, dragRef.current, dragPos);
                              const bandPts = [...fPts, ...[...bPts].reverse()];
                              const center = midpoint(
                                midpoint(fPts[0], fPts[fPts.length - 1]),
                                midpoint(bPts[0], bPts[bPts.length - 1]),
                              );
                              return (
                                <g key={`s4-row-${erow.row_id}`}>
                                  <polygon
                                    points={bandPts.map(([x, y]) => `${x},${y}`).join(' ')}
                                    fill="none"
                                    stroke="#38bdf8"
                                    strokeWidth={2 / zoom}
                                    strokeDasharray="6 4"
                                    style={{ pointerEvents: 'none' }}
                                  />
                                  {!isRowDrawingActive && drawMode === 'none' && (
                                    <>
                                      <polyline
                                        points={fPts.map(([x, y]) => `${x},${y}`).join(' ')}
                                        fill="none"
                                        stroke="#0ea5e9"
                                        strokeWidth={10 / zoom}
                                        strokeOpacity={0.28}
                                        style={{ cursor: 'ns-resize' }}
                                        onMouseDown={(e) => {
                                          e.stopPropagation();
                                          const pt = clientToSvgPoint(e);
                                          dragRef.current = { kind: 'row_rail', rowId: erow.row_id, rail: 'front', startPt: pt };
                                          setDragPos(pt);
                                        }}
                                      />
                                      <polyline
                                        points={bPts.map(([x, y]) => `${x},${y}`).join(' ')}
                                        fill="none"
                                        stroke="#38bdf8"
                                        strokeWidth={10 / zoom}
                                        strokeOpacity={0.28}
                                        style={{ cursor: 'ns-resize' }}
                                        onMouseDown={(e) => {
                                          e.stopPropagation();
                                          const pt = clientToSvgPoint(e);
                                          dragRef.current = { kind: 'row_rail', rowId: erow.row_id, rail: 'back', startPt: pt };
                                          setDragPos(pt);
                                        }}
                                      />
                                      <circle
                                        cx={center[0]}
                                        cy={center[1]}
                                        r={handleR * 1.05}
                                        fill="#f59e0b"
                                        stroke="#fff"
                                        strokeWidth={2 / zoom}
                                        style={{ cursor: 'move' }}
                                        onMouseDown={(e) => {
                                          e.stopPropagation();
                                          const pt = clientToSvgPoint(e);
                                          dragRef.current = { kind: 'row_move', rowId: erow.row_id, startPt: pt };
                                          setDragPos(pt);
                                        }}
                                      />
                                      {([
                                        ['f0', fPts[0]],
                                        ['f1', fPts[fPts.length - 1]],
                                        ['b0', bPts[0]],
                                        ['b1', bPts[bPts.length - 1]],
                                      ] as [string, Point2D][]).map(([key, pt]) => (
                                        <circle
                                          key={`s4c-${erow.row_id}-${key}`}
                                          cx={pt[0]}
                                          cy={pt[1]}
                                          r={handleR * 0.88}
                                          fill="#ffffff"
                                          stroke="#0284c7"
                                          strokeWidth={2 / zoom}
                                          style={{ cursor: 'grab' }}
                                          onMouseDown={(e) => {
                                            e.stopPropagation();
                                            dragRef.current = { kind: 'row_corner', rowId: erow.row_id, cornerKey: key };
                                            setDragPos(pt);
                                          }}
                                        />
                                      ))}
                                      {([
                                        ['f_bend', fPts.length >= 3 ? fPts[1] : midpoint(fPts[0], fPts[fPts.length - 1])],
                                        ['b_bend', bPts.length >= 3 ? bPts[1] : midpoint(bPts[0], bPts[bPts.length - 1])],
                                      ] as [string, Point2D][]).map(([key, pt]) => (
                                        <circle
                                          key={`s4b-${erow.row_id}-${key}`}
                                          cx={pt[0]}
                                          cy={pt[1]}
                                          r={handleR * 0.72}
                                          fill="#38bdf8"
                                          stroke="#fff"
                                          strokeWidth={1.8 / zoom}
                                          style={{ cursor: 'ns-resize' }}
                                          onMouseDown={(e) => {
                                            e.stopPropagation();
                                            dragRef.current = { kind: 'row_corner', rowId: erow.row_id, cornerKey: key };
                                            setDragPos(pt);
                                          }}
                                        />
                                      ))}
                                    </>
                                  )}
                                </g>
                              );
                            })()}

                          {/* Divisores compartidos (3 puntos de agarre: front, whole, back) */}
                          {state.stage === 'space_editing' &&
                            state.editable_rows.map((row) =>
                              row.dividers.map((d) => {
                                const isDivDrag =
                                  dragRef.current?.kind === 'divider' &&
                                  dragRef.current.rowId === row.row_id &&
                                  dragRef.current.index === d.index &&
                                  dragPos;
                                const pF = isDivDrag && dragRef.current?.kind === 'divider' && dragRef.current.endpoint === 'front' ? dragPos : d.p_front_px;
                                const pB = isDivDrag && dragRef.current?.kind === 'divider' && dragRef.current.endpoint === 'back' ? dragPos : d.p_back_px;
                                const mid = midpoint(pF, pB);
                                const isRemove = drawMode === 'remove_divider';
                                return (
                                  <g key={`div-${row.row_id}-${d.index}`}>
                                    <line
                                      x1={pF[0]}
                                      y1={pF[1]}
                                      x2={pB[0]}
                                      y2={pB[1]}
                                      stroke={isRemove ? '#ef4444' : '#38bdf8'}
                                      strokeWidth={(isRemove ? 6 : 3) / zoom}
                                      strokeOpacity={0.8}
                                      style={{ cursor: isRemove ? 'not-allowed' : 'ew-resize' }}
                                      onClick={(e) => {
                                        if (isRemove) {
                                          e.stopPropagation();
                                          setDrawMode('none');
                                          void sendAction('remove_row_divider', { row_id: row.row_id, divider_index: d.index });
                                        }
                                      }}
                                      onMouseDown={(e) => {
                                        if (drawMode !== 'none') return;
                                        e.stopPropagation();
                                        dragRef.current = { kind: 'divider', rowId: row.row_id, index: d.index, endpoint: 'whole' };
                                        setDragPos(clientToSvgPoint(e));
                                      }}
                                    />
                                    {row.row_id === selectedRowId && !isRemove && drawMode === 'none' && (
                                      <>
                                        <circle
                                          cx={pF[0]}
                                          cy={pF[1]}
                                          r={handleR * 0.6}
                                          fill="#f8fafc"
                                          stroke="#0ea5e9"
                                          strokeWidth={1.6 / zoom}
                                          style={{ cursor: 'ew-resize' }}
                                          onMouseDown={(e) => {
                                            e.stopPropagation();
                                            dragRef.current = { kind: 'divider', rowId: row.row_id, index: d.index, endpoint: 'front' };
                                            setDragPos(pF);
                                          }}
                                        />
                                        <circle
                                          cx={mid[0]}
                                          cy={mid[1]}
                                          r={handleR * 0.62}
                                          fill="#10b981"
                                          stroke="#fff"
                                          strokeWidth={1.6 / zoom}
                                          style={{ cursor: 'move' }}
                                          onMouseDown={(e) => {
                                            e.stopPropagation();
                                            dragRef.current = { kind: 'divider', rowId: row.row_id, index: d.index, endpoint: 'whole' };
                                            setDragPos(mid);
                                          }}
                                        />
                                        <circle
                                          cx={pB[0]}
                                          cy={pB[1]}
                                          r={handleR * 0.6}
                                          fill="#f8fafc"
                                          stroke="#0ea5e9"
                                          strokeWidth={1.6 / zoom}
                                          style={{ cursor: 'ew-resize' }}
                                          onMouseDown={(e) => {
                                            e.stopPropagation();
                                            dragRef.current = { kind: 'divider', rowId: row.row_id, index: d.index, endpoint: 'back' };
                                            setDragPos(pB);
                                          }}
                                        />
                                      </>
                                    )}
                                  </g>
                                );
                              }),
                            )}
                        </>
                      )}

                      {/* Previsualización en vivo de creación de fila manual */}
                      {manualPreview && (
                        <g style={{ pointerEvents: 'none' }}>
                          <polygon
                            points={manualPreview.band.map(([x, y]) => `${x},${y}`).join(' ')}
                            fill="rgba(56, 189, 248, 0.24)"
                            stroke="#38bdf8"
                            strokeWidth={2.5 / zoom}
                          />
                          {manualPreview.dividers.map((seg, i) => (
                            <line
                              key={`mp-${i}`}
                              x1={seg[0][0]}
                              y1={seg[0][1]}
                              x2={seg[1][0]}
                              y2={seg[1][1]}
                              stroke="#fbbf24"
                              strokeWidth={2 / zoom}
                              strokeDasharray="6 4"
                            />
                          ))}
                        </g>
                      )}

                      {/* Trazado en curso */}
                      {draftPoints.length > 0 && (
                        <g style={{ pointerEvents: 'none' }}>
                          <polyline
                            points={[
                              ...draftPoints,
                              ...(hoverImgPt && drawMode === 'manual_row' && draftPoints.length === 1 ? [hoverImgPt] : []),
                            ]
                              .map(([x, y]) => `${x},${y}`)
                              .join(' ')}
                            fill="none"
                            stroke="#fbbf24"
                            strokeWidth={3 / zoom}
                          />
                          {draftPoints.map(([x, y], i) => (
                            <circle key={`dp-${i}`} cx={x} cy={y} r={handleR * 0.72} fill="#fbbf24" stroke="#000" strokeWidth={1.5 / zoom} />
                          ))}
                        </g>
                      )}
                    </svg>
                  </div>
                </div>

                {/* Vista superior rectificada en vivo para el Paso 2 */}
                {state.stage === 'calibration' && (
                  <div className="wizard-canvas-wrap" style={{ display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
                    <img
                      src={`${state.rectified_preview_url}?t=${previewTick}`}
                      alt="Vista superior rectificada en vivo"
                    />
                    <div
                      style={{
                        position: 'absolute',
                        bottom: 8,
                        left: 8,
                        padding: '4px 9px',
                        borderRadius: 6,
                        background: 'rgba(9, 14, 26, 0.85)',
                        fontSize: 12,
                        color: 'var(--text-primary)',
                      }}
                    >
                      Vista superior en vivo · {state.stall_angle_deg}°
                    </div>
                  </div>
                )}
              </div>

              <div className="alert alert-info" style={{ padding: '8px 12px', fontSize: 12.5 }}>
                <span>{state.status_message_es}</span>
              </div>
            </div>

            {/* Panel lateral contextual por etapa */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              {state.is_video_file && state.video_duration_sec && state.video_duration_sec > 1 && (
                <div className="card">
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 6 }}>
                    Fotograma de referencia: <strong>{refSecond.toFixed(1)} s</strong>
                  </div>
                  <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                    <input
                      type="range"
                      min={0}
                      max={Math.floor(state.video_duration_sec)}
                      step={1}
                      value={refSecond}
                      onChange={(e) => setRefSecond(Number(e.target.value))}
                      style={{ flex: 1 }}
                    />
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => void initSession(state.camera_id, { forceReload: true, timestampSec: refSecond })}
                    >
                      Cargar
                    </button>
                  </div>
                </div>
              )}

              {state.stage === 'parking_area' && (
                <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <h2 className="card-title">Herramientas — Paso 1</h2>
                  <button type="button" className="btn btn-primary" disabled={busy} onClick={() => void sendAction('auto_roi')}>
                    Detectar zona automáticamente
                  </button>
                  <div>
                    <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'block', marginBottom: 4 }}>
                      Marcar zona excluida (opcional)
                    </label>
                    <select
                      className="select"
                      value={zoneType}
                      onChange={(e) => setZoneType(e.target.value as 'driving_lane' | 'obstacle' | 'outside')}
                    >
                      <option value="driving_lane">Carril de circulación</option>
                      <option value="obstacle">Obstáculo / columna</option>
                      <option value="outside">Fuera del parqueadero</option>
                    </select>
                  </div>
                  {drawMode === 'zone' ? (
                    <div style={{ display: 'flex', gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-success btn-sm"
                        disabled={draftPoints.length < 3}
                        onClick={async () => {
                          const pts = draftPoints;
                          setDrawMode('none');
                          setDraftPoints([]);
                          await sendAction('add_zone', { zone_type: zoneType, polygon_px: pts });
                        }}
                      >
                        Cerrar zona ({draftPoints.length})
                      </button>
                      <button type="button" className="btn btn-sm" onClick={() => { setDrawMode('none'); setDraftPoints([]); }}>
                        Cancelar
                      </button>
                    </div>
                  ) : (
                    <button type="button" className="btn" onClick={() => { setDrawMode('zone'); setDraftPoints([]); }}>
                      <Plus size={14} /> Dibujar exclusión
                    </button>
                  )}

                  {state.zones.length > 0 && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                      <strong style={{ fontSize: 12 }}>Zonas excluidas ({state.zones.length})</strong>
                      {state.zones.map((z) => (
                        <div key={z.zone_id} className="space-row">
                          <span>{z.label}</span>
                          <button type="button" className="btn btn-sm btn-danger" onClick={() => void sendAction('remove_zone', { zone_id: z.zone_id })}>
                            <Trash2 size={12} />
                          </button>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {state.stage === 'calibration' && (
                <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <h2 className="card-title">Herramientas — Paso 2</h2>
                  <button type="button" className="btn btn-primary" disabled={busy} onClick={() => void sendAction('auto_calibrate')}>
                    Recalcular perspectiva automática
                  </button>
                  <div>
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 4 }}>
                      Ángulo de plazas: <strong>{state.stall_angle_deg}°</strong>
                    </div>
                    <input
                      type="range"
                      min={45}
                      max={135}
                      value={state.stall_angle_deg}
                      onChange={(e) => void sendAction('set_stall_angle', { angle_deg: Number(e.target.value) })}
                      style={{ width: '100%' }}
                    />
                    <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
                      <button type="button" className="btn btn-sm" onClick={() => void sendAction('set_stall_angle', { angle_deg: 90 })}>
                        90° Rectas
                      </button>
                      <button type="button" className="btn btn-sm" onClick={() => void sendAction('set_stall_angle', { angle_deg: 60 })}>
                        60° Diagonal
                      </button>
                    </div>
                  </div>
                  {state.stability && (
                    <div className={`alert ${state.stability.confidence_tier === 'high' ? 'alert-ok' : 'alert-warn'}`} style={{ fontSize: 12 }}>
                      <div>
                        <strong>{state.stability.status_label_es}</strong>
                        <div style={{ marginTop: 2 }}>{state.stability.unit_label_es}</div>
                      </div>
                    </div>
                  )}
                  <button type="button" className="btn btn-sm" onClick={() => void sendAction('reset_calibration')}>
                    Restaurar propuesta inicial
                  </button>
                </div>
              )}

              {(state.stage === 'row_detection' || state.stage === 'space_editing') && (
                <RowToolsPanel
                  stage={state.stage}
                  detectedRows={state.detected_rows}
                  editableRows={state.editable_rows}
                  selectedRowId={selectedRowId}
                  abstainedNotes={state.abstained_row_notes_es ?? []}
                  busy={busy}
                  drawMode={drawMode}
                  draftCount={draftPoints.length}
                  onStartManualRow={() => {
                    setError(null);
                    setDrawMode('manual_row');
                    setDraftPoints([]);
                  }}
                  onCancelDraw={() => {
                    setDrawMode('none');
                    setDraftPoints([]);
                  }}
                  onAutoDetectRows={() => void sendAction('auto_detect_rows')}
                  onGenerateRows={() => void sendAction('generate_rows')}
                  onSelectRow={(rid) => void sendAction('select_row', { row_id: rid })}
                  onToggleRow={(rid) => void sendAction('toggle_row', { row_id: rid })}
                  onAdjustCount={(rid, delta) => void sendAction('adjust_row_count', { row_id: rid, delta })}
                  onSetCount={(rid, count) => void sendAction('set_row_stall_count', { row_id: rid, count })}
                  onSlant={(rid, deltaT) => void sendAction('slant_row_dividers', { row_id: rid, delta_t: deltaT })}
                  onFlip={(rid) => void sendAction('flip_row_orientation', { row_id: rid })}
                  onStartAddDivider={() => {
                    setDrawMode('add_divider');
                    setDraftPoints([]);
                  }}
                  onStartRemoveDivider={() => {
                    setDrawMode('remove_divider');
                    setDraftPoints([]);
                  }}
                  onDeleteRow={(rid) => void sendAction('delete_row', { row_id: rid })}
                />
              )}

              {state.stage === 'space_editing' && (
                <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <button
                    type="button"
                    className={`btn btn-sm ${drawMode === 'polygon' ? 'btn-primary' : ''}`}
                    onClick={() => {
                      setDrawMode(drawMode === 'polygon' ? 'none' : 'polygon');
                      setDraftPoints([]);
                    }}
                  >
                    <Plus size={14} />
                    {drawMode === 'polygon'
                      ? `Marca 4 esquinas (${draftPoints.length}/4)`
                      : 'Dibujar plaza individual (4 clics)'}
                  </button>

                  {selectedSpace && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 4 }}>
                      <strong style={{ fontSize: 12.5 }}>Plaza: {selectedSpace.space_id}</strong>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <input
                          className="input"
                          value={renameInput}
                          onChange={(e) => setRenameInput(e.target.value)}
                          placeholder="Nuevo ID"
                        />
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() =>
                            void sendAction('rename_space', {
                              space_id: selectedSpace.space_id,
                              new_space_id: renameInput,
                            })
                          }
                        >
                          Renombrar
                        </button>
                      </div>
                      <div style={{ display: 'flex', gap: 6 }}>
                        {selectedSpace.bucket === 'review' && (
                          <button type="button" className="btn btn-success btn-sm" onClick={() => void sendAction('confirm_space', { space_id: selectedSpace.space_id })}>
                            Confirmar
                          </button>
                        )}
                        <button type="button" className="btn btn-danger btn-sm" onClick={() => void sendAction('delete_space', { space_id: selectedSpace.space_id })}>
                          <Trash2 size={12} /> Eliminar plaza
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {state.stage === 'review_save' && (
                <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <h2 className="card-title">Resumen para guardar</h2>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 13 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span>Listas para guardar:</span>
                      <span className="badge badge-free">{state.bucket_counts.ready}</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span>Por revisar:</span>
                      <span className="badge badge-unknown">{state.bucket_counts.review}</span>
                    </div>
                    <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                      <span>Con conflicto:</span>
                      <span className="badge badge-occupied">{state.bucket_counts.conflicts}</span>
                    </div>
                  </div>
                  {state.bucket_counts.review > 0 && (
                    <button type="button" className="btn btn-sm" onClick={() => void sendAction('accept_all_valid')}>
                      Confirmar todas las válidas
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-success"
                    disabled={busy}
                    onClick={() => void sendAction('save', { include_pending: false })}
                  >
                    <Save size={15} /> Guardar configuración
                  </button>
                  {state.saved_yaml_path && !state.has_unsaved_changes && (
                    <div className="alert alert-ok" style={{ fontSize: 12 }}>
                      <CheckCircle2 size={15} />
                      <span>Guardado correctamente.</span>
                    </div>
                  )}
                  <button type="button" className="btn btn-primary" onClick={() => onNavigate('monitoring')}>
                    <Activity size={14} /> Ir a Monitorización
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Barra inferior */}
          <div className="wizard-footer">
            <div style={{ display: 'flex', gap: 8 }}>
              <button
                type="button"
                className="btn"
                disabled={busy || state.step_number <= 1}
                onClick={() => {
                  const prev = STEPS[state.step_number - 2];
                  if (prev) void sendAction('set_stage', { stage: prev.stage });
                }}
              >
                <ArrowLeft size={14} /> Paso anterior
              </button>
              <button type="button" className="btn" disabled={busy || !state.can_undo} onClick={() => void sendAction('undo')}>
                <Undo2 size={14} /> Deshacer
              </button>
              <button type="button" className="btn" disabled={busy || !state.can_redo} onClick={() => void sendAction('redo')}>
                <Redo2 size={14} /> Rehacer
              </button>
            </div>

            <div style={{ display: 'flex', gap: 8 }}>
              {state.step_number < 5 ? (
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busy}
                  onClick={() => {
                    const next = STEPS[state.step_number];
                    if (next) void sendAction('set_stage', { stage: next.stage });
                  }}
                >
                  Siguiente paso <ArrowRight size={14} />
                </button>
              ) : (
                <button
                  type="button"
                  className="btn btn-success"
                  disabled={busy}
                  onClick={() => void sendAction('save', { include_pending: false })}
                >
                  <Save size={14} /> Guardar configuración
                </button>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
