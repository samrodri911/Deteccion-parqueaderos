import type { ReactNode } from 'react';
import {
  Activity,
  Camera,
  Home,
  LayoutGrid,
  Settings,
  Sliders,
  Wifi,
  WifiOff,
} from 'lucide-react';
import type { AppSection, InstallationDTO } from '../../types/api';
import type { SocketConnectionStatus } from '../../hooks/useOccupancySocket';

interface AppShellProps {
  activeSection: AppSection;
  onNavigate: (section: AppSection) => void;
  installations: InstallationDTO[];
  activeInstallation: InstallationDTO | null;
  onSelectInstallation: (id: string) => void;
  sessionStatus: string;
  socketStatus: SocketConnectionStatus;
  children: ReactNode;
}

const NAV_ITEMS: { id: AppSection; label: string; icon: typeof Home }[] = [
  { id: 'home', label: 'Inicio', icon: Home },
  { id: 'sources', label: 'Fuentes de video', icon: Camera },
  { id: 'calibration', label: 'Calibración y espacios', icon: Sliders },
  { id: 'monitoring', label: 'Monitorización', icon: Activity },
  { id: 'homography', label: 'Vista superior', icon: LayoutGrid },
  { id: 'settings', label: 'Configuración', icon: Settings },
];

const SESSION_BADGE: Record<string, { label: string; cls: string; dot: string }> = {
  running: { label: 'En ejecución', cls: 'badge badge-free', dot: '#10b981' },
  starting: { label: 'Iniciando…', cls: 'badge badge-info', dot: '#38bdf8' },
  paused: { label: 'Pausado', cls: 'badge badge-unknown', dot: '#f59e0b' },
  error: { label: 'Error', cls: 'badge badge-occupied', dot: '#ef4444' },
  stopped: { label: 'Detenido', cls: 'badge badge-neutral', dot: '#94a3b8' },
};

export function AppShell({
  activeSection,
  onNavigate,
  installations,
  activeInstallation,
  onSelectInstallation,
  sessionStatus,
  socketStatus,
  children,
}: AppShellProps) {
  const sBadge = SESSION_BADGE[sessionStatus] ?? SESSION_BADGE.stopped;
  const wsConnected = socketStatus === 'connected';

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">P</div>
          <div>
            <div className="brand-title">Monitor de Parqueaderos</div>
            <div className="brand-sub">Detección inteligente</div>
          </div>
        </div>

        <nav className="nav-list" aria-label="Navegación principal">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              className={`nav-btn ${activeSection === id ? 'active' : ''}`}
              onClick={() => onNavigate(id)}
            >
              <Icon size={17} />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div>
            {activeInstallation
              ? `${activeInstallation.configured_space_count} espacios listos`
              : 'Sin parqueadero activo'}
          </div>
          <div>Persistencia local activa</div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <label htmlFor="inst-select" style={{ color: 'var(--text-secondary)', fontSize: 12.5 }}>
              Parqueadero:
            </label>
            <select
              id="inst-select"
              className="select select-inline"
              value={activeInstallation?.installation_id ?? ''}
              onChange={(e) => onSelectInstallation(e.target.value)}
              disabled={installations.length === 0}
            >
              {installations.length === 0 ? (
                <option value="">Ninguno creado todavía</option>
              ) : (
                installations.map((inst) => (
                  <option key={inst.installation_id} value={inst.installation_id}>
                    {inst.name} ({inst.configured_space_count} plazas)
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="topbar-right">
            <span className={sBadge.cls}>
              <span className="dot" style={{ background: sBadge.dot }} />
              {sBadge.label}
            </span>
            <span
              className={`badge ${wsConnected ? 'badge-info' : 'badge-neutral'}`}
              title="Estado de la conexión de actualizaciones en tiempo real"
            >
              {wsConnected ? <Wifi size={12} /> : <WifiOff size={12} />}
              {socketStatus === 'connected'
                ? 'En vivo'
                : socketStatus === 'reconnecting'
                  ? 'Reconectando…'
                  : socketStatus === 'connecting'
                    ? 'Conectando…'
                    : 'Sin conexión'}
            </span>
          </div>
        </header>

        <main className="page-content">{children}</main>
      </div>
    </div>
  );
}
