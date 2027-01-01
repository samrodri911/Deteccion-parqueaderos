import { useState } from 'react';
import {
  Activity,
  ArrowRight,
  Camera,
  CheckCircle2,
  Circle,
  Film,
  Plus,
  Sliders,
  Sparkles,
} from 'lucide-react';
import { apiClient } from '../services/apiClient';
import type {
  AppSection,
  DemoCatalogItemDTO,
  InstallationDTO,
} from '../types/api';

interface HomeViewProps {
  installations: InstallationDTO[];
  activeInstallation: InstallationDTO | null;
  demos: DemoCatalogItemDTO[];
  onRefresh: (selectInstallationId?: string) => Promise<void>;
  onNavigate: (section: AppSection) => void;
  onSelectInstallation: (id: string) => void;
}

export function HomeView({
  installations,
  activeInstallation,
  demos,
  onRefresh,
  onNavigate,
  onSelectInstallation,
}: HomeViewProps) {
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy('create');
    setError(null);
    try {
      const created = await apiClient.createInstallation(name.trim(), description.trim());
      setName('');
      setDescription('');
      await onRefresh(created.installation_id);
      onNavigate('sources');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo crear el parqueadero.');
    } finally {
      setBusy(null);
    }
  };

  const handleImportDemo = async (demo: DemoCatalogItemDTO) => {
    setBusy(demo.demo_id);
    setError(null);
    try {
      const res = await apiClient.importDemo({
        demo_id: demo.demo_id,
        installation_name: demo.title,
      });
      await onRefresh(res.installation.installation_id);
      onNavigate(demo.has_preconfigured_geometry ? 'monitoring' : 'calibration');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'No se pudo cargar el video de prueba.');
    } finally {
      setBusy(null);
    }
  };

  const step1Done = (activeInstallation?.camera_count ?? 0) > 0;
  const step2Done = (activeInstallation?.configured_space_count ?? 0) > 0;
  const step3Done = activeInstallation?.session_status === 'running';

  return (
    <div>
      <div className="section-header">
        <div>
          <h1>Inicio y parqueaderos</h1>
          <p>
            Administra tus instalaciones, conecta videos locales o cámaras en vivo y supervisa la ocupación en tiempo real.
          </p>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginBottom: 16 }}>
          <span>{error}</span>
        </div>
      )}

      {/* Guía de 3 pasos */}
      <div className="card" style={{ marginBottom: 18 }}>
        <h2 className="card-title">
          <Sparkles size={16} color="var(--accent)" />
          Puesta en marcha rápida
          {activeInstallation ? ` — ${activeInstallation.name}` : ''}
        </h2>
        <div className="grid-3">
          <div className="card" style={{ background: 'var(--bg-panel-alt)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              {step1Done ? <CheckCircle2 size={17} color="var(--free)" /> : <Circle size={17} color="var(--text-muted)" />}
              <strong>1. Conectar fuente</strong>
            </div>
            <p style={{ margin: '0 0 10px', color: 'var(--text-secondary)', fontSize: 12.5 }}>
              Agrega un archivo de video local, una webcam o una cámara IP por RTSP.
            </p>
            <button type="button" className="btn btn-sm" onClick={() => onNavigate('sources')}>
              <Camera size={13} /> Ir a fuentes
            </button>
          </div>

          <div className="card" style={{ background: 'var(--bg-panel-alt)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              {step2Done ? <CheckCircle2 size={17} color="var(--free)" /> : <Circle size={17} color="var(--text-muted)" />}
              <strong>2. Calibrar espacios</strong>
            </div>
            <p style={{ margin: '0 0 10px', color: 'var(--text-secondary)', fontSize: 12.5 }}>
              Usa el asistente guiado de 5 pasos para ajustar perspectiva y delimitar plazas.
            </p>
            <button type="button" className="btn btn-sm" onClick={() => onNavigate('calibration')}>
              <Sliders size={13} /> Ir al asistente
            </button>
          </div>

          <div className="card" style={{ background: 'var(--bg-panel-alt)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
              {step3Done ? <CheckCircle2 size={17} color="var(--free)" /> : <Circle size={17} color="var(--text-muted)" />}
              <strong>3. Iniciar monitorización</strong>
            </div>
            <p style={{ margin: '0 0 10px', color: 'var(--text-secondary)', fontSize: 12.5 }}>
              Visualiza espacios libres, ocupados y desconocidos en vivo y en vista superior.
            </p>
            <button type="button" className="btn btn-sm btn-primary" onClick={() => onNavigate('monitoring')}>
              <Activity size={13} /> Monitorizar
            </button>
          </div>
        </div>
      </div>

      <div className="grid-2" style={{ marginBottom: 18 }}>
        {/* Crear nuevo parqueadero */}
        <form className="card" onSubmit={handleCreate}>
          <h2 className="card-title">
            <Plus size={16} color="var(--accent)" />
            Crear nuevo parqueadero
          </h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div>
              <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'block', marginBottom: 4 }}>
                Nombre del parqueadero
              </label>
              <input
                className="input"
                placeholder="Ej. Parqueadero Principal — Zona Norte"
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
              />
            </div>
            <div>
              <label style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'block', marginBottom: 4 }}>
                Descripción (opcional)
              </label>
              <input
                className="input"
                placeholder="Ej. Acceso principal con 2 cámaras fijas"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
              />
            </div>
            <button type="submit" className="btn btn-primary" disabled={busy !== null || !name.trim()}>
              <Plus size={15} />
              {busy === 'create' ? 'Creando…' : 'Crear y agregar cámaras'}
            </button>
          </div>
        </form>

        {/* Lista de instalaciones existentes */}
        <div className="card">
          <h2 className="card-title">Parqueaderos guardados ({installations.length})</h2>
          {installations.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', margin: 0 }}>
              Aún no has creado ningún parqueadero. Crea uno a la izquierda o carga un video de prueba abajo.
            </p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 8, maxHeight: 210, overflowY: 'auto' }}>
              {installations.map((inst) => (
                <div
                  key={inst.installation_id}
                  className={`space-row ${inst.installation_id === activeInstallation?.installation_id ? 'selected' : ''}`}
                  onClick={() => onSelectInstallation(inst.installation_id)}
                >
                  <div>
                    <div style={{ fontWeight: 600 }}>{inst.name}</div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                      {inst.camera_count} cámara(s) · {inst.configured_space_count} plazas listas
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectInstallation(inst.installation_id);
                      onNavigate(inst.configured_space_count > 0 ? 'monitoring' : 'sources');
                    }}
                  >
                    Abrir <ArrowRight size={13} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Catálogo de demos en 1 clic */}
      {demos.length > 0 && (
        <div className="card">
          <h2 className="card-title">
            <Film size={16} color="var(--accent)" />
            Cargar video real del proyecto (copia segura en borrador)
          </h2>
          <p style={{ margin: '0 0 12px', color: 'var(--text-secondary)', fontSize: 12.5 }}>
            Importa un video real con una copia independiente de su configuración para probar sin modificar los archivos originales del proyecto.
          </p>
          <div className="grid-3">
            {demos.map((demo) => (
              <div
                key={demo.demo_id}
                className="card"
                style={{ background: 'var(--bg-panel-alt)', display: 'flex', flexDirection: 'column', gap: 8 }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                  <strong style={{ fontSize: 13.5 }}>{demo.title}</strong>
                  {demo.has_preconfigured_geometry && (
                    <span className="badge badge-free">{demo.spaces_count} plazas</span>
                  )}
                </div>
                <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: 12, flex: 1 }}>
                  {demo.description}
                </p>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={busy !== null}
                  onClick={() => handleImportDemo(demo)}
                >
                  {busy === demo.demo_id ? 'Importando…' : 'Cargar ahora'}
                  <ArrowRight size={13} />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
