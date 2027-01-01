import { useEffect, useRef, useState } from 'react';
import type { SessionStateDTO } from '../types/api';

export type SocketConnectionStatus = 'offline' | 'connecting' | 'connected' | 'reconnecting';

interface SocketEnvelope {
  event: string;
  timestamp: string;
  payload: Record<string, unknown>;
}

export function useOccupancySocket(
  installationId: string | null,
  onSessionUpdate: (state: SessionStateDTO) => void,
  onStatusChange?: (status: string) => void,
  onErrorEvent?: (message: string) => void,
): SocketConnectionStatus {
  const [connStatus, setConnStatus] = useState<SocketConnectionStatus>('offline');
  const onUpdateRef = useRef(onSessionUpdate);
  const onStatusRef = useRef(onStatusChange);
  const onErrRef = useRef(onErrorEvent);

  onUpdateRef.current = onSessionUpdate;
  onStatusRef.current = onStatusChange;
  onErrRef.current = onErrorEvent;

  useEffect(() => {
    if (!installationId) {
      setConnStatus('offline');
      return;
    }

    let cancelled = false;
    let ws: WebSocket | null = null;
    let retryTimer: number | null = null;
    let pingTimer: number | null = null;
    let retryDelay = 1000;

    const connect = () => {
      if (cancelled) return;
      setConnStatus((prev) => (prev === 'connected' ? 'connected' : 'connecting'));
      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = `${proto}//${window.location.host}/api/ws/installations/${installationId}`;
      ws = new WebSocket(url);

      ws.onopen = () => {
        if (cancelled) return;
        retryDelay = 1000;
        setConnStatus('connected');
        pingTimer = window.setInterval(() => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send('ping');
          }
        }, 20000);
      };

      ws.onmessage = (evt) => {
        if (cancelled) return;
        try {
          const msg = JSON.parse(evt.data) as SocketEnvelope;
          if (msg.event === 'initial_state' || msg.event === 'occupancy_tick') {
            onUpdateRef.current(msg.payload as unknown as SessionStateDTO);
          } else if (msg.event === 'session_status') {
            onStatusRef.current?.(String(msg.payload.status ?? 'stopped'));
          } else if (msg.event === 'error_event') {
            onErrRef.current?.(String(msg.payload.message ?? 'Error en tiempo real'));
          }
        } catch {
          // ignorar paquete malformado
        }
      };

      ws.onclose = () => {
        if (pingTimer !== null) {
          window.clearInterval(pingTimer);
          pingTimer = null;
        }
        if (cancelled) return;
        setConnStatus('reconnecting');
        retryTimer = window.setTimeout(connect, retryDelay);
        retryDelay = Math.min(8000, retryDelay * 2);
      };

      ws.onerror = () => {
        // onclose gestionará el reintento
      };
    };

    connect();

    return () => {
      cancelled = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      if (pingTimer !== null) window.clearInterval(pingTimer);
      ws?.close();
    };
  }, [installationId]);

  return connStatus;
}
