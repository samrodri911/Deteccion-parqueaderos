"""Verificación E2E real en Chrome (CDP) del Asistente de Calibración (Paso 3)."""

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
CDP_PORT = 9224
OUT_DIR = Path("outputs/row_creation_repair/screenshots")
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
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
        while True:
            data = json.loads(await self.ws.recv())
            if data.get("id") == mid:
                if "error" in data:
                    raise RuntimeError(f"CDP error in {method}: {data['error']}")
                return data.get("result", {})

    async def eval_js(self, expression: str):
        res = await self.call(
            "Runtime.evaluate",
            {"expression": expression, "awaitPromise": True, "returnByValue": True},
        )
        if res.get("exceptionDetails"):
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    async def click_xy(self, x: float, y: float) -> None:
        await self.call("Input.dispatchMouseEvent", {
            "type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1
        })
        await self.call("Input.dispatchMouseEvent", {
            "type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1
        })

    async def screenshot(self, name: str) -> None:
        res = await self.call("Page.captureScreenshot", {"format": "png"})
        data = base64.b64decode(res["data"])
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / name).write_bytes(data)
        shutil.copy2(OUT_DIR / name, ARTIFACT_DIR / name)
        print(f"CAPTURED {name} ({len(data)} bytes)")


async def wait_http(url: str, timeout: float = 20.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            if httpx.get(url, timeout=2.0).status_code == 200:
                return
        except Exception:
            pass
        await asyncio.sleep(0.3)
    raise RuntimeError(f"Timeout waiting for {url}")


async def wait_cdp(timeout: float = 15.0) -> str:
    end = time.time() + timeout
    while time.time() < end:
        try:
            r = httpx.get(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=2.0)
            for tab in r.json():
                if tab.get("type") == "page":
                    return tab["webSocketDebuggerUrl"]
        except Exception:
            pass
        await asyncio.sleep(0.3)
    raise RuntimeError("Timeout waiting for Chrome CDP")


async def run() -> None:
    await wait_http(f"{APP_URL}/api/health")
    profile = Path("outputs/row_creation_repair/chrome_profile").resolve()
    profile.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            CHROME_EXE,
            f"--remote-debugging-port={CDP_PORT}",
            f"--user-data-dir={profile}",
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
    try:
        ws_url = await wait_cdp()
        async with websockets.connect(ws_url, max_size=25 * 1024 * 1024) as ws:
            cdp = CDPClient(ws)
            await cdp.call("Page.enable")
            await cdp.call("Runtime.enable")
            await cdp.call(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 920, "deviceScaleFactor": 1, "mobile": False},
            )
            await asyncio.sleep(1.5)

            # Go to Calibración y espacios
            clicked = await cdp.eval_js("""
                (() => {
                    const btns = [...document.querySelectorAll('button, a')];
                    const b = btns.find(el => el.textContent && el.textContent.includes('Calibración'));
                    if (b) { b.click(); return true; }
                    return false;
                })()
            """)
            print("NAV_CALIBRATION:", clicked)
            await asyncio.sleep(1.2)

            # Select parking_006 if selector exists
            sel = await cdp.eval_js("""
                (() => {
                    const s = document.querySelector('select');
                    if (!s) return 'no-select';
                    const opt = [...s.options].find(o => o.value.includes('parking_006') || o.text.includes('parking_006'));
                    if (!opt) return 'no-opt:' + s.options.length;
                    s.value = opt.value;
                    s.dispatchEvent(new Event('change', { bubbles: true }));
                    return opt.value;
                })()
            """)
            print("SELECTED_CAM:", sel)
            await asyncio.sleep(1.0)

            # Start/ensure wizard session at Step 3 (click step 3 or next twice)
            step3_ok = await cdp.eval_js("""
                (() => {
                    const btns = [...document.querySelectorAll('button')];
                    const b = btns.find(el => el.textContent && (el.textContent.includes('3.') || el.textContent.includes('Detectar filas') || el.textContent.includes('Filas')));
                    if (b) { b.click(); return b.textContent.trim(); }
                    return null;
                })()
            """)
            print("STEP3_CLICK:", step3_ok)
            await asyncio.sleep(1.0)

            # Trigger Detectar filas if button exists
            det_ok = await cdp.eval_js("""
                (() => {
                    const btns = [...document.querySelectorAll('button')];
                    const b = btns.find(el => el.textContent && el.textContent.includes('Detectar filas'));
                    if (b) { b.click(); return true; }
                    return false;
                })()
            """)
            print("DETECT_ROWS_CLICK:", det_ok)
            await asyncio.sleep(3.2)

            # Capture Step 3 with detected rows
            await cdp.screenshot("r7_wizard_step3_detected.png")

            # Click "Crear fila manual"
            manual_btn = await cdp.eval_js("""
                (() => {
                    const btns = [...document.querySelectorAll('button')];
                    const b = btns.find(el => el.textContent && el.textContent.includes('Crear fila manual'));
                    if (b) { b.click(); return true; }
                    return false;
                })()
            """)
            print("MANUAL_ROW_BTN:", manual_btn)
            await asyncio.sleep(0.4)

            # Locate largest canvas/svg overlay rect and place 3 clicks (front start, front end, back depth)
            rect = await cdp.eval_js("""
                (() => {
                    const svgs = [...document.querySelectorAll('svg')];
                    svgs.sort((a, b) => {
                        const ra = a.getBoundingClientRect();
                        const rb = b.getBoundingClientRect();
                        return (rb.width * rb.height) - (ra.width * ra.height);
                    });
                    const el = svgs[0];
                    if (!el) return null;
                    const r = el.getBoundingClientRect();
                    return { x: r.left, y: r.top, w: r.width, h: r.height };
                })()
            """)
            print("SVG_RECT:", rect)
            if rect and rect["w"] > 100:
                await cdp.click_xy(rect["x"] + rect["w"] * 0.18, rect["y"] + rect["h"] * 0.62)
                await asyncio.sleep(0.25)
                await cdp.click_xy(rect["x"] + rect["w"] * 0.45, rect["y"] + rect["h"] * 0.62)
                await asyncio.sleep(0.25)
                await cdp.click_xy(rect["x"] + rect["w"] * 0.45, rect["y"] + rect["h"] * 0.78)
                await asyncio.sleep(1.2)

            # Check if M1 appears in the UI text
            has_m1 = await cdp.eval_js("document.body.innerText.includes('M1') || document.body.innerText.includes('Manual')")
            print("HAS_MANUAL_ROW_M1:", has_m1)
            await cdp.screenshot("r7_wizard_step3_manual_m1.png")

            # Advance to Step 4 (Ajustar plazas) and confirm M1 + 3-handle dividers appear
            step4_click = await cdp.eval_js("""
                (() => {
                    const btns = [...document.querySelectorAll('button')];
                    const b = btns.find(el => el.textContent && el.textContent.includes('Ajustar plazas'));
                    if (b) { b.click(); return b.textContent.trim(); }
                    return null;
                })()
            """)
            print("STEP4_CLICK:", step4_click)
            await asyncio.sleep(1.2)
            step4_has_m1 = await cdp.eval_js("document.body.innerText.includes('M1')")
            await cdp.screenshot("r7_wizard_step4_editing.png")

            result = {
                "nav_calibration": clicked,
                "selected_cam": sel,
                "step3_click": step3_ok,
                "detect_rows_click": det_ok,
                "manual_row_btn": manual_btn,
                "svg_rect": rect,
                "has_manual_row_m1": has_m1,
                "step4_click": step4_click,
                "step4_has_m1": step4_has_m1,
            }
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            (OUT_DIR / "e2e_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print("E2E_RESULT:", json.dumps(result))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    asyncio.run(run())
