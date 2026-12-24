"""Configuración de logging estándar y sanitización de credenciales en URLs."""

import logging
import re
from urllib.parse import urlsplit, urlunsplit

_SCHEME_WITH_CREDS = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def sanitize_source(source: str | int) -> str:
    """Oculta usuario y contraseña en URLs RTSP/HTTP antes de registrarlas en logs.

    Ejemplos:
        >>> sanitize_source("rtsp://admin:secret@192.168.1.10:554/stream1")
        'rtsp://***:***@192.168.1.10:554/stream1'
        >>> sanitize_source(0)
        '0'
    """
    if isinstance(source, int):
        return str(source)

    if not _SCHEME_WITH_CREDS.match(source):
        return source

    try:
        parsed = urlsplit(source)
    except ValueError:
        return "<invalid-url>"

    if parsed.username is None and parsed.password is None:
        return source

    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port is not None else ""
    netloc = f"***:***@{host}{port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))


def setup_logging(level: str = "INFO") -> None:
    """Configura el sistema estándar de logging con formato legible y contexto."""
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
