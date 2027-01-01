import type {
  CalibrationWizardStateDTO,
  CameraSourceDTO,
  DemoCatalogItemDTO,
  HealthResponseDTO,
  HomographyViewDTO,
  InstallationDTO,
  LiveCameraTestResponse,
  LocalVideoCatalogItemDTO,
  SessionStateDTO,
} from '../types/api';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers:
      init?.body instanceof FormData
        ? init.headers
        : { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  });

  if (!res.ok) {
    let detail = `Error HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (typeof data?.detail === 'string') {
        detail = data.detail;
      }
    } catch {
      // mantener mensaje por defecto
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => requestJson<HealthResponseDTO>('/api/health'),

  // Instalaciones / parqueaderos
  listInstallations: () => requestJson<InstallationDTO[]>('/api/installations'),
  createInstallation: (name: string, description: string) =>
    requestJson<InstallationDTO>('/api/installations', {
      method: 'POST',
      body: JSON.stringify({ name, description }),
    }),
  updateInstallation: (id: string, payload: { name?: string; description?: string }) =>
    requestJson<InstallationDTO>(`/api/installations/${id}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  deleteInstallation: (id: string) =>
    requestJson<{ status: string }>(`/api/installations/${id}`, { method: 'DELETE' }),

  // Catálogos y demos
  listLocalVideos: () => requestJson<LocalVideoCatalogItemDTO[]>('/api/catalog/local-videos'),
  listDemos: () => requestJson<DemoCatalogItemDTO[]>('/api/catalog/demos'),
  importDemo: (payload: {
    demo_id: string;
    installation_id?: string;
    installation_name?: string;
    camera_name?: string;
  }) =>
    requestJson<{ installation: InstallationDTO; camera: CameraSourceDTO }>(
      '/api/installations/import-demo',
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),

  // Fuentes
  listSources: (installationId: string) =>
    requestJson<CameraSourceDTO[]>(`/api/installations/${installationId}/sources`),
  registerLocalVideo: (installationId: string, name: string, filePath: string) =>
    requestJson<CameraSourceDTO>(`/api/installations/${installationId}/sources/local-video`, {
      method: 'POST',
      body: JSON.stringify({ name, file_path: filePath }),
    }),
  uploadLocalVideo: (installationId: string, name: string, file: File) => {
    const fd = new FormData();
    fd.append('name', name);
    fd.append('file', file);
    return requestJson<CameraSourceDTO>(
      `/api/installations/${installationId}/sources/upload-video`,
      { method: 'POST', body: fd },
    );
  },
  testLiveCamera: (sourceType: 'webcam' | 'rtsp', source: string, cameraName = 'prueba') =>
    requestJson<LiveCameraTestResponse>('/api/sources/test-live', {
      method: 'POST',
      body: JSON.stringify({ source_type: sourceType, source, camera_name: cameraName }),
    }),
  registerLiveCamera: (
    installationId: string,
    payload: {
      name: string;
      source_type: 'webcam' | 'rtsp';
      source: string;
      allow_disconnected?: boolean;
    },
  ) =>
    requestJson<CameraSourceDTO>(`/api/installations/${installationId}/sources/live-camera`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  reconnectSource: (cameraId: string) =>
    requestJson<CameraSourceDTO>(`/api/sources/${cameraId}/reconnect`, { method: 'POST' }),
  deleteSource: (cameraId: string) =>
    requestJson<{ status: string }>(`/api/sources/${cameraId}`, { method: 'DELETE' }),

  // Calibración (AssistantSession de 5 pasos)
  initCalibrationSession: (
    cameraId: string,
    opts?: { force_reload?: boolean; timestamp_sec?: number },
  ) =>
    requestJson<CalibrationWizardStateDTO>(`/api/calibration/${cameraId}/session`, {
      method: 'POST',
      body: JSON.stringify({
        force_reload: opts?.force_reload ?? false,
        timestamp_sec: opts?.timestamp_sec ?? null,
      }),
    }),
  getCalibrationState: (cameraId: string) =>
    requestJson<CalibrationWizardStateDTO>(`/api/calibration/${cameraId}/state`),
  applyCalibrationAction: (
    cameraId: string,
    action: string,
    payload: Record<string, unknown> = {},
  ) =>
    requestJson<CalibrationWizardStateDTO>(`/api/calibration/${cameraId}/action`, {
      method: 'POST',
      body: JSON.stringify({ action, payload }),
    }),

  // Sesiones de monitorización
  getSessionState: (installationId: string) =>
    requestJson<SessionStateDTO>(`/api/installations/${installationId}/session`),
  startSession: (
    installationId: string,
    opts: { frame_step: number; loop_video: boolean; show_vehicle_boxes: boolean },
  ) =>
    requestJson<SessionStateDTO>(`/api/installations/${installationId}/session/start`, {
      method: 'POST',
      body: JSON.stringify(opts),
    }),
  pauseSession: (installationId: string) =>
    requestJson<SessionStateDTO>(`/api/installations/${installationId}/session/pause`, {
      method: 'POST',
    }),
  resumeSession: (installationId: string) =>
    requestJson<SessionStateDTO>(`/api/installations/${installationId}/session/resume`, {
      method: 'POST',
    }),
  stopSession: (installationId: string) =>
    requestJson<SessionStateDTO>(`/api/installations/${installationId}/session/stop`, {
      method: 'POST',
    }),
  restartSession: (installationId: string) =>
    requestJson<SessionStateDTO>(`/api/installations/${installationId}/session/restart`, {
      method: 'POST',
    }),

  // Vista Superior / Homografía
  getHomographyView: (cameraId: string) =>
    requestJson<HomographyViewDTO>(`/api/cameras/${cameraId}/homography`),
};
