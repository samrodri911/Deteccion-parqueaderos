import { useCallback, useEffect, useState } from 'react';
import { AppShell } from './components/Layout/AppShell';
import { useOccupancySocket } from './hooks/useOccupancySocket';
import { apiClient } from './services/apiClient';
import type {
  AppSection,
  CameraSourceDTO,
  DemoCatalogItemDTO,
  InstallationDTO,
  SessionStateDTO,
} from './types/api';
import { CalibrationWizardView } from './views/CalibrationWizardView';
import { HomeView } from './views/HomeView';
import { HomographyTopDownView } from './views/HomographyTopDownView';
import { MonitoringDashboardView } from './views/MonitoringDashboardView';
import { SettingsDiagnosticsView } from './views/SettingsDiagnosticsView';
import { SourcesView } from './views/SourcesView';

export function App() {
  const [section, setSection] = useState<AppSection>('home');
  const [installations, setInstallations] = useState<InstallationDTO[]>([]);
  const [activeInstallationId, setActiveInstallationId] = useState<string | null>(null);
  const [sources, setSources] = useState<CameraSourceDTO[]>([]);
  const [demos, setDemos] = useState<DemoCatalogItemDTO[]>([]);
  const [sessionState, setSessionState] = useState<SessionStateDTO | null>(null);

  const [selectedCameraId, setSelectedCameraId] = useState<string | null>(null);
  const [selectedSpaceGlobalId, setSelectedSpaceGlobalId] = useState<string | null>(null);

  const [frameStep, setFrameStep] = useState(5);
  const [loopVideo, setLoopVideo] = useState(true);
  const [showVehicleBoxes, setShowVehicleBoxes] = useState(true);

  const refreshInstallations = useCallback(async (selectId?: string) => {
    const list = await apiClient.listInstallations();
    setInstallations(list);
    setActiveInstallationId((prev) => {
      if (selectId) return selectId;
      if (prev && list.some((i) => i.installation_id === prev)) return prev;
      return list[0]?.installation_id ?? null;
    });
  }, []);

  const refreshSourcesAndSession = useCallback(async (instId: string | null) => {
    if (!instId) {
      setSources([]);
      setSessionState(null);
      return;
    }
    const [srcList, sState] = await Promise.all([
      apiClient.listSources(instId),
      apiClient.getSessionState(instId),
    ]);
    setSources(srcList);
    setSessionState(sState);
    setSelectedCameraId((prev) =>
      prev && srcList.some((c) => c.camera_id === prev) ? prev : (srcList[0]?.camera_id ?? null),
    );
  }, []);

  useEffect(() => {
    void refreshInstallations();
    apiClient.listDemos().then(setDemos).catch(() => {});
  }, [refreshInstallations]);

  useEffect(() => {
    void refreshSourcesAndSession(activeInstallationId);
  }, [activeInstallationId, refreshSourcesAndSession]);

  const socketStatus = useOccupancySocket(
    activeInstallationId,
    (nextState) => {
      setSessionState(nextState);
    },
    (nextStatus) => {
      setInstallations((prev) =>
        prev.map((i) =>
          i.installation_id === activeInstallationId ? { ...i, session_status: nextStatus } : i,
        ),
      );
      if (nextStatus === 'stopped' || nextStatus === 'error') {
        void refreshSourcesAndSession(activeInstallationId);
      }
    },
  );

  const activeInstallation =
    installations.find((i) => i.installation_id === activeInstallationId) ?? null;

  const openCalibration = (cameraId: string) => {
    setSelectedCameraId(cameraId);
    setSection('calibration');
  };

  const openHomography = (cameraId: string, spaceGlobalId?: string | null) => {
    setSelectedCameraId(cameraId);
    if (spaceGlobalId !== undefined) setSelectedSpaceGlobalId(spaceGlobalId);
    setSection('homography');
  };

  const locateInCamera = (cameraId: string, spaceGlobalId: string) => {
    setSelectedCameraId(cameraId);
    setSelectedSpaceGlobalId(spaceGlobalId);
    setSection('monitoring');
  };

  return (
    <AppShell
      activeSection={section}
      onNavigate={setSection}
      installations={installations}
      activeInstallation={activeInstallation}
      onSelectInstallation={(id) => {
        setActiveInstallationId(id);
        setSelectedSpaceGlobalId(null);
      }}
      sessionStatus={sessionState?.status ?? activeInstallation?.session_status ?? 'stopped'}
      socketStatus={socketStatus}
    >
      {section === 'home' && (
        <HomeView
          installations={installations}
          activeInstallation={activeInstallation}
          demos={demos}
          onRefresh={refreshInstallations}
          onNavigate={setSection}
          onSelectInstallation={(id) => setActiveInstallationId(id)}
        />
      )}

      {section === 'sources' && (
        <SourcesView
          activeInstallation={activeInstallation}
          sources={sources}
          onRefreshSources={() => refreshSourcesAndSession(activeInstallationId)}
          onRefreshInstallations={() => refreshInstallations(activeInstallationId ?? undefined)}
          onOpenCalibration={openCalibration}
          onNavigate={setSection}
        />
      )}

      {section === 'calibration' && (
        <CalibrationWizardView
          sources={sources}
          activeCameraId={selectedCameraId}
          onSelectCamera={setSelectedCameraId}
          onSaved={async () => {
            await refreshSourcesAndSession(activeInstallationId);
            await refreshInstallations(activeInstallationId ?? undefined);
          }}
          onNavigate={setSection}
        />
      )}

      {section === 'monitoring' && (
        <MonitoringDashboardView
          activeInstallation={activeInstallation}
          sources={sources}
          sessionState={sessionState}
          frameStep={frameStep}
          loopVideo={loopVideo}
          showVehicleBoxes={showVehicleBoxes}
          selectedSpaceGlobalId={selectedSpaceGlobalId}
          onSelectSpace={setSelectedSpaceGlobalId}
          onSessionChange={setSessionState}
          onOpenHomography={openHomography}
          onNavigate={setSection}
        />
      )}

      {section === 'homography' && (
        <HomographyTopDownView
          sources={sources}
          activeCameraId={selectedCameraId}
          onSelectCamera={setSelectedCameraId}
          sessionState={sessionState}
          selectedSpaceGlobalId={selectedSpaceGlobalId}
          onSelectSpace={setSelectedSpaceGlobalId}
          onLocateInCamera={locateInCamera}
          onOpenCalibration={openCalibration}
          onNavigate={setSection}
        />
      )}

      {section === 'settings' && (
        <SettingsDiagnosticsView
          activeInstallation={activeInstallation}
          sessionState={sessionState}
          frameStep={frameStep}
          loopVideo={loopVideo}
          showVehicleBoxes={showVehicleBoxes}
          onChangeRuntimePrefs={(prefs) => {
            if (prefs.frameStep !== undefined) setFrameStep(prefs.frameStep);
            if (prefs.loopVideo !== undefined) setLoopVideo(prefs.loopVideo);
            if (prefs.showVehicleBoxes !== undefined) setShowVehicleBoxes(prefs.showVehicleBoxes);
          }}
          onRefreshInstallations={refreshInstallations}
          onNavigate={setSection}
        />
      )}
    </AppShell>
  );
}
