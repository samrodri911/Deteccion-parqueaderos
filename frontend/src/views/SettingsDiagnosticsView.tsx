import { useEffect, useState } from 'react';
import { CheckCircle2, Cpu, ShieldCheck, Trash2 } from 'lucide-react';
import { apiClient } from '../services/apiClient';
import type {
  AppSection,
  HealthResponseDTO,
  InstallationDTO,
  SessionStateDTO,
} from '../types/api';

interface SettingsDiagnosticsViewProps {
  activeInstallation: InstallationDTO | null;
  sessionState: SessionStateDTO | null;
  frameStep: number;
  loopVideo: boolean;
  showVehicleBoxes: boolean;
  onChangeRuntimePrefs: (prefs: {
    frameStep?: number;
    loopVideo?: boolean;
    showVehicleBoxes?: boolean;
  }) => void;
  onRefreshInstallations: (selectId?: string) => Promise<void>;
  onNavigate: (section: AppSection) => void;
}

export function SettingsDiagnosticsView({
  activeInstallation,
  sessionState,
  frameStep,
  loopVideo,
  showVehicleBoxes,
  onChangeRuntimePrefs,
  onRefreshInstallations,
  onNavigate,
}: SettingsDiagnosticsViewProps) {
  const [health, setHealth] = useState<HealthResponseDTO | null>(null);
  const [editName, setEditName] = useState(activeInstallation?.name ?? '');
  const [editDesc, setEditDesc] = useState(activeInstallation?.description ?? '');
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setEditName(activeInstallation?.name ?? '');
    setEditDesc(activeInstallation?.description ?? '');
  }, [activeInstallation?.installation_id]);

  useEffect(() => {
    apiClient.getHealth().then(setHealth).catch(() => {});
  }, []);

  const handleRename = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeInstallation || !editName.trim()) return;
    setError(null);
    setNotice(null);
    try {
      await apiClient.updateInstallation(activeInstallation.installation_id, {
        name: editName.trim(),
        description: editDesc.trim(),
      });
      await onRefreshInstallations(activeInstallation.installation_id);
      setNotice('Datos del parqueadero actualizados.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo actualizar.');
    }
  };

  const handleDelete = async () => {
    if (!activeInstallation) return;
    const confirmed = window.confirm(
      `¿Eliminar el parqueadero "${activeInstallation.name}" y todas sus copias de configuración? Los videos originales del disco no se eliminarán.`,
    );
    if (!confirmed) return;
    setError(null);
    try {
      await apiClient.deleteInstallation(activeInstallation.installation_id);
      await onRefreshInstallations();
      onNavigate('home');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo eliminar el parqueadero.');
    }
  };

  return (
    <div>
      <div className="section-header">
        <div>
          <h1>Configuración y estado del sistema</h1>
          <p>Ajusta las preferencias de procesamiento y revisa el estado de salud del equipo.</p>
        </div>
      </div>

      {notice && (
        <div className="alert alert-ok" style={{ marginBottom: 14 }}>
          <CheckCircle2 size={16} />
          <span>{notice}</span>
        </div>
      )}
      {error && (
        <div className="alert alert-error" style={{ marginBottom: 14 }}>
          <span>{error}</span>
        </div>
      )}

      <div className="grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <h2 className="card-title">Parámetros de detección</h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div>
              <label style={{ fontSize: 12.5, color: 'var(--text-secondary)', display: 'block', marginBottom: 6 }}>
                Frecuencia de análisis (analizar 1 de cada <strong>{frameStep}</strong> fotogramas)
              </label>
              <input
                type="range"
                min={1}
                max={15}
                value={frameStep}
                onChange={(e) => onChangeRuntimePrefs({ frameStep: Number(e.target.value) })}
                style={{ width: '100%' }}
              />
              <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                Valores más altos reducen el consumo del equipo; valores bajos ofrecen respuesta más rápida.
              </div>
            </div>

            <label style={{ display: 'flex', alignItems: 'center', gap: 9, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={loopVideo}
                onChange={(e) => onChangeRuntimePrefs({ loopVideo: e.target.checked })}
              />
              <span>Repetir automáticamente videos locales al llegar al final</span>
            </label>

            <label style={{ display: 'flex', alignItems: 'center', gap: 9, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={showVehicleBoxes}
                onChange={(e) => onChangeRuntimePrefs({ showVehicleBoxes: e.target.checked })}
              />
              <span>Mostrar recuadros sobre los vehículos detectados en el video</span>
            </label>
          </div>
        </div>

        <div className="card">
          <h2 className="card-title">
            <Cpu size={16} color="var(--accent)" />
            Estado técnico del servidor
          </h2>
          {!health ? (
            <p style={{ color: 'var(--text-muted)' }}>Consultando estado del sistema…</p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 9, fontSize: 13 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Aceleración de cálculo:</span>
                <span className={`badge ${health.cuda_available ? 'badge-free' : 'badge-neutral'}`}>
                  {health.device_label}
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Modelo de vehículos listo:</span>
                <span className={`badge ${health.yolo_model_present ? 'badge-free' : 'badge-occupied'}`}>
                  {health.yolo_model_present ? 'Disponible' : 'No encontrado'}
                </span>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Sesiones activas:</span>
                <strong>{health.active_sessions_count}</strong>
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span style={{ color: 'var(--text-secondary)' }}>Integridad de archivos base:</span>
                <span className={`badge ${health.canonical_integrity_ok ? 'badge-free' : 'badge-occupied'}`}>
                  <ShieldCheck size={12} />
                  {health.canonical_integrity_ok
                    ? `Intactos (${health.canonical_files_checked} archivos · ${health.canonical_spaces_count} plazas)`
                    : 'Revisar integridad'}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>

      {activeInstallation && (
        <div className="grid-2">
          <form className="card" onSubmit={handleRename}>
            <h2 className="card-title">Datos del parqueadero activo</h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <input
                className="input"
                value={editName}
                onChange={(e) => setEditName(e.target.value)}
                required
              />
              <input
                className="input"
                value={editDesc}
                onChange={(e) => setEditDesc(e.target.value)}
                placeholder="Descripción"
              />
              <div style={{ display: 'flex', gap: 10, justifyContent: 'space-between', flexWrap: 'wrap' }}>
                <button type="submit" className="btn btn-primary">
                  Guardar cambios
                </button>
                <button type="button" className="btn btn-danger" onClick={handleDelete}>
                  <Trash2 size={14} /> Eliminar parqueadero
                </button>
              </div>
            </div>
          </form>

          <div className="card">
            <h2 className="card-title">Registro reciente de incidencias</h2>
            {!sessionState || sessionState.errors.length === 0 ? (
              <p style={{ margin: 0, color: 'var(--text-muted)' }}>
                No se han registrado errores en la sesión actual.
              </p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 7, maxHeight: 190, overflowY: 'auto' }}>
                {sessionState.errors.map((msg, idx) => (
                  <div key={idx} className="alert alert-warn" style={{ padding: '7px 10px', fontSize: 12 }}>
                    <span>{msg}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
