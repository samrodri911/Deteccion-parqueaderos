"""Lanzador unificado de la aplicación web de Detección de Parqueaderos (Fase 6).

Uso:
    .\.venv\Scripts\python.exe scripts\run_web_app.py --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def resolve_project_venv_python(project_root: Path = PROJECT_ROOT) -> Path | None:
    """Retorna la ruta al intérprete Python del entorno virtual ``.venv`` si existe."""
    candidates = (
        project_root / ".venv" / "Scripts" / "python.exe",
        project_root / ".venv" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _same_executable(path_a: Path, path_b: Path) -> bool:
    """Compara dos rutas de ejecutables (insensible a mayúsculas en Windows)."""
    return os.path.normcase(str(path_a.resolve())) == os.path.normcase(str(path_b.resolve()))


def ensure_running_in_project_venv(project_root: Path = PROJECT_ROOT) -> None:
    """Redirige la ejecución a ``.venv`` si el script se invocó con otro intérprete."""
    if os.environ.get("PARKING_SKIP_VENV_REEXEC") == "1":
        return

    venv_python = resolve_project_venv_python(project_root)
    if venv_python is None:
        return

    current_python = Path(sys.executable)
    if _same_executable(current_python, venv_python):
        return

    print(
        "[run_web_app] Ejecutando automáticamente con el entorno virtual del proyecto (.venv)...",
        flush=True,
    )
    env = os.environ.copy()
    env["PARKING_SKIP_VENV_REEXEC"] = "1"
    script_path = str(Path(__file__).resolve())
    rc = subprocess.call([str(venv_python), script_path, *sys.argv[1:]], env=env)
    raise SystemExit(rc)


def main() -> None:
    ensure_running_in_project_venv(PROJECT_ROOT)

    import uvicorn

    parser = argparse.ArgumentParser(description="Servidor web de Detección de Parqueaderos.")
    parser.add_argument("--host", default="127.0.0.1", help="Dirección de escucha.")
    parser.add_argument("--port", type=int, default=8000, help="Puerto HTTP.")
    parser.add_argument("--reload", action="store_true", help="Recarga automática para desarrollo.")
    args = parser.parse_args()

    uvicorn.run(
        "app.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
