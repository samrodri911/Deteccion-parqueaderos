import { useEffect, useState } from 'react';
import {
  Camera,
  CheckCircle2,
  Film,
  Radio,
  RefreshCw,
  ShieldCheck,
  Sliders,
  Trash2,
  Upload,
} from 'lucide-react';
import { apiClient } from '../services/apiClient';
import type {
  AppSection,
  CameraSourceDTO,
  InstallationDTO,
  LiveCameraTestResponse,
  LocalVideoCatalogItemDTO,
} from '../types/api';

interface SourcesViewProps {
  activeInstallation: InstallationDTO | null;
  sources: CameraSourceDTO[];
  onRefreshSources: () => Promise<void>;
  onRefreshInstallations: () => Promise<void>;
  onOpenCalibration: (cameraId: string) => void;
  onNavigate: (section: AppSection) => void;
}

const OP_STATUS_LABEL: Record<string, { label: string; cls: string }> = {
  configured: { label: 'Lista para detectar', cls: 'badge badge-free' },
  running: { label: 'En ejecución', cls: 'badge badge-free' },
  calibration_pending: { label: 'Falta calibrar', cls: 'badge badge-unknown' },
  calibration_invalid: { label: 'Calibración inválida', cls: 'badge badge-occupied' },
  disconnected: { label: 'Desconectada', cls: 'badge badge-occupied' },
  error: { label: 'Error', cls: 'badge badge-occupied' },
  available: { label: 'Disponible', cls: 'badge badge-info' },
  unconfigured: { label: 'Sin configurar', cls: 'badge badge-neutral' },
  reconnecting: { label: 'Reconectando…', cls: 'badge badge-unknown' },
};

export function SourcesView({
  activeInstallation,
  sources,
  onRefreshSources,
  onRefreshInstallations,
  onOpenCalibration,
  onNavigate,
}: SourcesViewProps) {
  const [tab, setTab] = useState<'local' | 'live'>('local');
  const [localCatalog, setLocalCatalog] = useState<LocalVideoCatalogItemDTO[]>([]);
  const [videoName, setVideoName] = useState('');
  const [selectedVideoPath, setSelectedVideoPath] = useState('');
  const [uploadFile, setUploadFile] = useState<File | null>(null);

  const [liveType, setLiveType] = useState<'webcam' | 'rtsp'>('rtsp');
  const [liveName, setLiveName] = useState('');
  const [liveSource, setLiveSource] = useState('');
  const [testResult, setTestResult] = useState<LiveCameraTestResponse | null>(null);

  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    apiClient.listLocalVideos().then((list) => {
      setLocalCatalog(list);
      if (list.length > 0 && !selectedVideoPath) {
        setSelectedVideoPath(list[0].absolute_path);
      }
    }).catch(() => {});
  }, []);

  if (!activeInstallation) {
    return (
      <div className="card">
        <h2 className="card-title">Selecciona o crea un parqueadero primero</h2>
        <p style={{ color: 'var(--text-secondary)' }}>
          Para agregar videos o cámaras en vivo, primero crea un parqueadero en la sección de Inicio.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => onNavigate('home')}>
          Ir a Inicio
        </button>
      </div>
    );
  }

  const handleRegisterLocal = async () => {
    if (!selectedVideoPath) return;
    setBusy('local');
    setError(null);
    setNotice(null);
    try {
      const label = videoName.trim() || selectedVideoPath.split(/[/\\]/).pop() || 'Video local';
      await apiClient.registerLocalVideo(activeInstallation.installation_id, label, selectedVideoPath);
      setVideoName('');
      setNotice('Video local validado y agregado correctamente.');
      await onRefreshSources();
      await onRefreshInstallations();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo agregar el video.');
    } finally {
      setBusy(null);
    }
  };

  const handleUpload = async () => {
    if (!uploadFile) return;
    setBusy('upload');
    setError(null);
    setNotice(null);
    try {
      const label = videoName.trim() || uploadFile.name.replace(/\.[^.]+$/, '');
      await apiClient.uploadLocalVideo(activeInstallation.installation_id, label, uploadFile);
      setUploadFile(null);
      setVideoName('');
      setNotice('Archivo subido, validado y agregado correctamente.');
      await onRefreshSources();
      await onRefreshInstallations();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo subir el video.');
    } finally {
      setBusy(null);
    }
  };

  const handleTestLive = async () => {
    if (!liveSource.trim()) return;
    setBusy('test');
    setError(null);
    setTestResult(null);
    try {
      const res = await apiClient.testLiveCamera(liveType, liveSource.trim(), liveName || 'prueba');
      setTestResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo probar la conexión.');
    } finally {
      setBusy(null);
    }
  };

  const handleSaveLive = async (allowDisconnected = false) => {
    if (!liveName.trim() || !liveSource.trim()) return;
    setBusy('save_live');
    setError(null);
    setNotice(null);
    try {
      await apiClient.registerLiveCamera(activeInstallation.installation_id, {
        name: liveName.trim(),
        source_type: liveType,
        source: liveSource.trim(),
        allow_disconnected: allowDisconnected,
      });
      setLiveName('');
      setLiveSource('');
      setTestResult(null);
      setNotice('Cámara en vivo guardada correctamente.');
      await onRefreshSources();
      await onRefreshInstallations();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo guardar la cámara.');
    } finally {
      setBusy(null);
    }
  };

  const handleReconnect = async (camId: string) => {
    setBusy(`rec_${camId}`);
    setError(null);
    try {
      await apiClient.reconnectSource(camId);
      await onRefreshSources();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Error al reconectar.');
    } finally {
      setBusy(null);
    }
  };

  const handleDelete = async (cam: CameraSourceDTO) => {
    if (!window.confirm(`¿Eliminar la fuente "${cam.name}" y su configuración de trabajo? El video original no se borrará.`)) {
      return;
    }
    setBusy(`del_${cam.camera_id}`);
    setError(null);
    try {
      await apiClient.deleteSource(cam.camera_id);
      await onRefreshSources();
      await onRefreshInstallations();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo eliminar la fuente.');
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      <div className="section-header">
        <div>
          <h1>Fuentes de video y cámaras</h1>
          <p>
            Parqueadero activo: <strong>{activeInstallation.name}</strong>. Agrega archivos de video locales o cámaras en vivo.
          </p>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: 14 }}>
          <span>{error}</span>
        </div>
      )}
      {notice && (
        <div className="alert alert-ok" style={{ marginBottom: 14 }}>
          <CheckCircle2 size={16} />
          <span>{notice}</span>
        </div>
      )}

      {/* Selector de modo: Video Local vs Cámara en Vivo */}
      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', gap: 10, marginBottom: 16 }}>
          <button
            type="button"
            className={`btn ${tab === 'local' ? 'btn-primary' : ''}`}
            onClick={() => setTab('local')}
          >
            <Film size={15} />
            Video local
          </button>
          <button
            type="button"
            className={`btn ${tab === 'live' ? 'btn-primary' : ''}`}
            onClick={() => setTab('live')}
          >
            <Radio size={15} />
            Cámara en vivo
          </button>
        </div>

        {tab === 'local' ? (
          <div className="grid-2">
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <strong style={{ fontSize: 13.5 }}>Seleccionar video disponible</strong>
              <div>
                <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'block', marginBottom: 4 }}>
                  Nombre descriptivo de la cámara
                </label>
                <input
                  className="input"
                  placeholder="Ej. Entrada Principal"
                  value={videoName}
                  onChange={(e) => setVideoName(e.target.value)}
                />
              </div>
              <div>
                <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'block', marginBottom: 4 }}>
                  Archivo (.mp4, .avi, .mov, .mkv)
                </label>
                <select
                  className="select"
                  value={selectedVideoPath}
                  onChange={(e) => setSelectedVideoPath(e.target.value)}
                >
                  {localCatalog.map((item) => (
                    <option key={item.absolute_path} value={item.absolute_path}>
                      {item.file_name} — {item.size_mb} MB ({item.source_folder})
                    </option>
                  ))}
                </select>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy !== null || !selectedVideoPath}
                onClick={handleRegisterLocal}
              >
                <Film size={14} />
                {busy === 'local' ? 'Validando video…' : 'Validar y agregar video'}
              </button>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <strong style={{ fontSize: 13.5 }}>O subir un archivo desde tu equipo</strong>
              <p style={{ margin: 0, fontSize: 12, color: 'var(--text-secondary)' }}>
                El archivo se transfiere por bloques sin cargarse completo en memoria.
              </p>
              <input
                type="file"
                accept=".mp4,.avi,.mov,.mkv"
                onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                style={{ color: 'var(--text-secondary)', fontSize: 12.5 }}
              />
              {uploadFile && (
                <div style={{ fontSize: 12, color: 'var(--accent)' }}>
                  Seleccionado: {uploadFile.name} ({(uploadFile.size / (1024 * 1024)).toFixed(1)} MB)
                </div>
              )}
              <button
                type="button"
                className="btn"
                disabled={busy !== null || !uploadFile}
                onClick={handleUpload}
              >
                <Upload size={14} />
                {busy === 'upload' ? 'Subiendo y validando…' : 'Subir video'}
              </button>
            </div>
          </div>
        ) : (
          <div className="grid-2">
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'flex', gap: 8 }}>
                <button
                  type="button"
                  className={`btn btn-sm ${liveType === 'rtsp' ? 'btn-primary' : ''}`}
                  onClick={() => {
                    setLiveType('rtsp');
                    setLiveSource('');
                    setTestResult(null);
                  }}
                >
                  Cámara IP (RTSP)
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${liveType === 'webcam' ? 'btn-primary' : ''}`}
                  onClick={() => {
                    setLiveType('webcam');
                    setLiveSource('0');
                    setTestResult(null);
                  }}
                >
                  Webcam local
                </button>
              </div>

              <div>
                <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'block', marginBottom: 4 }}>
                  Nombre de la cámara
                </label>
                <input
                  className="input"
                  placeholder="Ej. Cámara Patio Oeste"
                  value={liveName}
                  onChange={(e) => setLiveName(e.target.value)}
                />
              </div>

              <div>
                <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'block', marginBottom: 4 }}>
                  {liveType === 'rtsp'
                    ? 'Dirección RTSP o referencia segura env:NOMBRE_VAR'
                    : 'Índice de la cámara (ej. 0 para principal)'}
                </label>
                <input
                  className="input"
                  type={liveType === 'rtsp' ? 'password' : 'text'}
                  placeholder={liveType === 'rtsp' ? 'rtsp://usuario:clave@192.168.1.20:554/stream1' : '0'}
                  value={liveSource}
                  onChange={(e) => setLiveSource(e.target.value)}
                />
                <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 4, display: 'flex', alignItems: 'center', gap: 5 }}>
                  <ShieldCheck size={12} color="var(--free)" />
                  Las credenciales nunca se muestran en pantalla ni se escriben en los registros.
                </div>
              </div>

              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="btn"
                  disabled={busy !== null || !liveSource.trim()}
                  onClick={handleTestLive}
                >
                  {busy === 'test' ? 'Probando conexión…' : 'Probar conexión'}
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busy !== null || !liveName.trim() || !liveSource.trim()}
                  onClick={() => handleSaveLive(false)}
                >
                  Conectar y guardar
                </button>
                {testResult && !testResult.ok && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={busy !== null || !liveName.trim()}
                    onClick={() => handleSaveLive(true)}
                  >
                    Guardar como desconectada
                  </button>
                )}
              </div>
            </div>

            <div className="card" style={{ background: 'var(--bg-panel-alt)' }}>
              <strong style={{ fontSize: 13 }}>Resultado de la prueba</strong>
              {!testResult ? (
                <p style={{ color: 'var(--text-muted)', fontSize: 12.5 }}>
                  Pulsa «Probar conexión» para comprobar que la cámara responde y obtener su resolución real.
                </p>
              ) : (
                <div style={{ marginTop: 10, display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <div className={`alert ${testResult.ok ? 'alert-ok' : 'alert-error'}`}>
                    <span>{testResult.message_es}</span>
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    Origen protegido: <code>{testResult.display_source}</code>
                  </div>
                  {testResult.preview_base64_jpeg && (
                    <img
                      src={`data:image/jpeg;base64,${testResult.preview_base64_jpeg}`}
                      alt="Vista previa de cámara en vivo"
                      style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }}
                    />
                  )}
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Cámaras registradas */}
      <h2 style={{ fontSize: 16, margin: '0 0 12px' }}>
        Fuentes registradas ({sources.length})
      </h2>
      {sources.length === 0 ? (
        <div className="card">
          <p style={{ margin: 0, color: 'var(--text-muted)' }}>
            Este parqueadero aún no tiene fuentes de video configuradas.
          </p>
        </div>
      ) : (
        <div className="grid-3">
          {sources.map((cam) => {
            const st = OP_STATUS_LABEL[cam.operational_status] ?? OP_STATUS_LABEL.unconfigured;
            return (
              <div key={cam.camera_id} className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ position: 'relative', borderRadius: 8, overflow: 'hidden', background: '#050810', aspectRatio: '16 / 9' }}>
                  <img
                    src={`${cam.preview_url}?t=${encodeURIComponent(cam.updated_at)}`}
                    alt={cam.name}
                    style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                  />
                  <span
                    className={st.cls}
                    style={{ position: 'absolute', top: 8, right: 8, backdropFilter: 'blur(6px)' }}
                  >
                    {st.label}
                  </span>
                </div>

                <div>
                  <div style={{ fontWeight: 700, fontSize: 14 }}>{cam.name}</div>
                  <div style={{ fontSize: 11.5, color: 'var(--text-muted)', wordBreak: 'break-all' }}>
                    {cam.display_source}
                  </div>
                </div>

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, fontSize: 12, color: 'var(--text-secondary)' }}>
                  <span>{cam.width && cam.height ? `${cam.width}×${cam.height}` : 'Sin resolución'}</span>
                  {cam.fps ? <span>· {cam.fps.toFixed(1)} FPS</span> : null}
                  {cam.duration_seconds ? <span>· {cam.duration_seconds.toFixed(0)} s</span> : null}
                  <span>· {cam.configured_spaces_count} plazas</span>
                </div>

                {cam.last_error && (
                  <div className="alert alert-error" style={{ fontSize: 11.5, padding: '6px 9px' }}>
                    <span>{cam.last_error}</span>
                  </div>
                )}

                <div style={{ display: 'flex', gap: 7, flexWrap: 'wrap', marginTop: 'auto' }}>
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    onClick={() => onOpenCalibration(cam.camera_id)}
                  >
                    <Sliders size={13} />
                    Configurar espacios
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={busy === `rec_${cam.camera_id}`}
                    onClick={() => handleReconnect(cam.camera_id)}
                    title="Comprobar conexión de nuevo"
                  >
                    <RefreshCw size={13} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    disabled={busy === `del_${cam.camera_id}`}
                    onClick={() => handleDelete(cam)}
                    title="Eliminar fuente"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
