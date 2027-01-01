"""Pruebas de integración FastAPI + WebSocket + ciclo de vida de sesión (Fase 6)."""

from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from app.api.app import create_app


def test_phase6_api_health_crud_homography_and_ws(tmp_path: Path) -> None:
    app = create_app(state_dir=tmp_path)
    with TestClient(app) as client:
        # 1. Health check
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["canonical_integrity_ok"] is True
        assert health["canonical_files_checked"] == 6
        assert health["canonical_spaces_count"] == 157

        # 2. Catálogo de demos e importación segura en borrador
        r_demos = client.get("/api/catalog/demos")
        assert r_demos.status_code == 200
        demos = r_demos.json()
        demo_ids = {d["demo_id"] for d in demos}
        if "parking_006" not in demo_ids:
            pytest.skip("Demo parking_006 no disponible.")

        r_imp = client.post(
            "/api/installations/import-demo",
            json={"demo_id": "parking_006", "installation_name": "Test Parqueadero 006"},
        )
        assert r_imp.status_code == 200
        payload = r_imp.json()
        inst_id = payload["installation"]["installation_id"]
        cam_id = payload["camera"]["camera_id"]
        assert payload["camera"]["configured_spaces_count"] > 0

        # 3. Preview, calibración y vista superior / homografía
        assert client.get(f"/api/sources/{cam_id}/preview.jpg").status_code == 200
        r_cal = client.post(f"/api/calibration/{cam_id}/session", json={})
        assert r_cal.status_code == 200
        assert r_cal.json()["step_number"] == 1

        r_hom = client.get(f"/api/cameras/{cam_id}/homography")
        assert r_hom.status_code == 200
        hom = r_hom.json()
        assert hom["has_valid_calibration"] is True
        assert len(hom["spaces"]) > 0
        r_hom_img = client.get(f"/api/cameras/{cam_id}/homography-image.jpg")
        assert r_hom_img.status_code == 200
        assert r_hom_img.headers["content-type"] == "image/jpeg"

        # 4. WebSocket estado inicial + ping/pong
        with client.websocket_connect(f"/api/ws/installations/{inst_id}") as ws:
            init_msg = ws.receive_json()
            assert init_msg["event"] == "initial_state"
            assert init_msg["payload"]["installation_id"] == inst_id
            ws.send_text("ping")
            pong = ws.receive_json()
            assert pong["event"] == "pong"

        # 5. Inicio real, idempotencia de doble start, pause, resume y stop
        r_start1 = client.post(
            f"/api/installations/{inst_id}/session/start",
            json={"frame_step": 10, "loop_video": True, "show_vehicle_boxes": True},
        )
        assert r_start1.status_code == 200
        r_start2 = client.post(
            f"/api/installations/{inst_id}/session/start",
            json={"frame_step": 10, "loop_video": True, "show_vehicle_boxes": True},
        )
        assert r_start2.status_code == 200
        assert r_start2.json()["status"] in ("starting", "running")

        # Esperar hasta que procese al menos 1 frame real con YOLO + OccupancyEngine.
        deadline = time.time() + 45.0
        got_frame = False
        while time.time() < deadline:
            st = client.get(f"/api/installations/{inst_id}/session").json()
            cams = st["cameras"]
            if cams and cams[0]["frames_processed"] >= 1:
                got_frame = True
                assert st["summary"]["total_spaces"] > 0
                break
            if st["status"] == "error":
                pytest.fail(f"Sesión falló con errores: {st['errors']}")
            time.sleep(0.5)
        assert got_frame, "La sesión no procesó ningún fotograma real dentro del tiempo límite."

        assert client.post(f"/api/installations/{inst_id}/session/pause").json()["status"] == "paused"
        assert client.post(f"/api/installations/{inst_id}/session/resume").json()["status"] == "running"
        assert client.post(f"/api/installations/{inst_id}/session/stop").json()["status"] == "stopped"

        # 6. Sanitización RTSP vía API
        r_test_rtsp = client.post(
            "/api/sources/test-live",
            json={
                "source_type": "rtsp",
                "source": "rtsp://usuario:ClaveSecreta987@127.0.0.1:19999/no_existe",
            },
        )
        assert r_test_rtsp.status_code == 200
        assert "ClaveSecreta987" not in r_test_rtsp.text
        assert r_test_rtsp.json()["ok"] is False

        # 7. Persistencia entre reinicios de la app
        app2 = create_app(state_dir=tmp_path)
        with TestClient(app2) as client2:
            insts = client2.get("/api/installations").json()
            assert any(i["installation_id"] == inst_id for i in insts)
