"""Recorrido E2E real con Google Chrome (CDP) y captura de las 6 pantallas de Fase 6."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import shutil
import subprocess
import time

import httpx
import websockets

CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
APP_URL = "http://127.0.0.1:8000"
CDP_PORT = 9223
SCREENSHOT_DIR = Path("outputs/phase6_full_app/screenshots")
ARTIFACT_DIR = Path(
    r"C:\Users\User\.gemini\antigravity\brain\44003b0e-c7c9-41bf-9168-77d352370d32"
)


class CDPClient:
    def __init__(self, ws) -> None:
        self.ws = ws
        self.msg_id = 0

    async def call(self, method: str, params: dict | None = None) -> dict:
        self.msg_id += 1
        mid = self.msg_id
        payload = {"id": mid, "method": method, "params": params or {}}
        await self.ws.send(json.dumps(payload))
        while True:
            raw = await self.ws.recv()
            data = json.loads(raw)
            if data.get("id") == mid:
                if "error" in data:
                    raise RuntimeError(f"CDP error in {method}: {data['error']}")
                return data.get("result", {})

    async def eval_js(self, expression: str):
        res = await self.call(
            "Runtime.evaluate",
            {"expression": expression, "awaitPromise": True, "returnByValue": True},
        )
        exc = res.get("exceptionDetails")
        if exc:
            raise RuntimeError(f"JS exception: {exc}")
        return res.get("result", {}).get("value")

    async def screenshot(self, filename: str) -> Path:
        res = await self.call("Page.captureScreenshot", {"format": "png"})
        data = base64.b64decode(res["data"])
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        out = SCREENSHOT_DIR / filename
        out.write_bytes(data)
        shutil.copy2(out, ARTIFACT_DIR / filename)
        print(f"CAPTURED {filename} ({len(data)} bytes)")
        return out


async def wait_for_server(timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{APP_URL}/api/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            pass
        await asyncio.sleep(0.4)
    raise RuntimeError("El servidor FastAPI no respondió a tiempo.")


async def wait_for_cdp(timeout: float = 15.0) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=2.0)
            if r.status_code == 200:
                tabs = r.json()
                for t in tabs:
                    if t.get("type") == "page":
                        return t["webSocketDebuggerUrl"]
        except Exception:
            pass
        await asyncio.sleep(0.3)
    raise RuntimeError("Chrome CDP no respondió.")


async def run() -> None:
    await wait_for_server()
    user_data = Path("outputs/phase6_full_app/chrome_profile").resolve()
    user_data.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            CHROME_EXE,
            f"--remote-debugging-port={CDP_PORT}",
            f"--user-data-dir={user_data}",
            "--headless=new",
            "--disable-gpu",
            "--window-size=1440,920",
            "--no-first-run",
            "--no-default-browser-check",
            APP_URL,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    results: dict[str, object] = {}
    try:
        ws_url = await wait_for_cdp()
        async with websockets.connect(ws_url, max_size=25 * 1024 * 1024) as ws:
            cdp = CDPClient(ws)
            await cdp.call("Page.enable")
            await cdp.call("Runtime.enable")
            await cdp.call("Emulation.setDeviceMetricsOverride", {
                "width": 1440, "height": 920, "deviceScaleFactor": 1, "mobile": False
            })
            await asyncio.sleep(2.0)

            # 1. Inicio
            await cdp.screenshot("01_home.png")

            # Clic en "Cargar ahora" de parking_006
            clicked = await cdp.eval_js("""
                (() => {
                  const cards = Array.from(document.querySelectorAll('.card'));
                  for (const c of cards) {
                    if (c.innerText.includes('parking_006')) {
                      const btn = c.querySelector('button');
                      if (btn) { btn.click(); return true; }
                    }
                  }
                  return false;
                })()
            """)
            results["demo_clicked"] = clicked
            await asyncio.sleep(2.5)

            # 2. Monitorización: iniciar detección real
            await cdp.eval_js("""
                (() => {
                  const btn = Array.from(document.querySelectorAll('button'))
                    .find(b => b.innerText.includes('Iniciar detección'));
                  if (btn) btn.click();
                  return !!btn;
                })()
            """)
            # Esperar hasta que aparezcan KPIs reales con al menos 1 estado decidido o 25 s
            kpi_snapshot = {}
            for _ in range(30):
                await asyncio.sleep(1.0)
                kpi_snapshot = await cdp.eval_js("""
                    (() => {
                      const cards = Array.from(document.querySelectorAll('.kpi-card'));
                      return cards.map(c => ({
                        label: c.querySelector('.kpi-label')?.innerText || '',
                        value: c.querySelector('.kpi-value')?.innerText || '',
                        sub: c.querySelector('.kpi-sub')?.innerText || '',
                      }));
                    })()
                """)
                if kpi_snapshot and any(
                    k["label"] in ("Libres", "Ocupados") and int(k["value"] or "0") > 0
                    for k in kpi_snapshot
                ):
                    break
            await asyncio.sleep(1.5)
            # Seleccionar un espacio para abrir el inspector lateral
            await cdp.eval_js("""
                (() => {
                  const row = document.querySelector('.space-list .space-row');
                  if (row) row.click();
                  return !!row;
                })()
            """)
            await asyncio.sleep(0.6)
            results["kpis_live"] = kpi_snapshot
            await cdp.screenshot("02_monitoring_live.png")

            # 3. Vista superior (Homografía)
            await cdp.eval_js("""
                Array.from(document.querySelectorAll('.nav-btn'))
                  .find(b => b.innerText.includes('Vista superior'))?.click()
            """)
            await asyncio.sleep(2.5)
            hom_info = await cdp.eval_js("document.querySelector('h1')?.innerText + ' | ' + (document.querySelector('.alert-info')?.innerText || '')")
            results["homography_header"] = hom_info
            await cdp.screenshot("03_homography_topdown.png")

            # 4. Asistente de calibración (Paso 2 — Perspectiva)
            await cdp.eval_js("""
                Array.from(document.querySelectorAll('.nav-btn'))
                  .find(b => b.innerText.includes('Calibración'))?.click()
            """)
            await asyncio.sleep(3.0)
            await cdp.eval_js("""
                Array.from(document.querySelectorAll('.step-pill'))
                  .find(b => b.innerText.includes('Perspectiva'))?.click()
            """)
            await asyncio.sleep(2.5)
            await cdp.screenshot("04_calibration_step2.png")

            # 5. Fuentes de video
            await cdp.eval_js("""
                Array.from(document.querySelectorAll('.nav-btn'))
                  .find(b => b.innerText.includes('Fuentes de video'))?.click()
            """)
            await asyncio.sleep(1.5)
            await cdp.screenshot("05_sources.png")

            # 6. Configuración
            await cdp.eval_js("""
                Array.from(document.querySelectorAll('.nav-btn'))
                  .find(b => b.innerText.includes('Configuración'))?.click()
            """)
            await asyncio.sleep(1.5)
            await cdp.screenshot("06_settings.png")

            # 7. Detener sesión limpiamente
            await cdp.eval_js("""
                Array.from(document.querySelectorAll('.nav-btn'))
                  .find(b => b.innerText.includes('Monitorización'))?.click()
            """)
            await asyncio.sleep(1.0)
            stopped = await cdp.eval_js("""
                (() => {
                  const btn = Array.from(document.querySelectorAll('button'))
                    .find(b => b.innerText.includes('Detener'));
                  if (btn) { btn.click(); return true; }
                  return false;
                })()
            """)
            await asyncio.sleep(1.5)
            results["stopped_clicked"] = stopped

            # Guardar resumen JSON
            out_json = Path("outputs/phase6_full_app/e2e_results.json")
            out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            print("E2E_RESULTS:", json.dumps(results, indent=2, ensure_ascii=False))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    asyncio.run(run())
