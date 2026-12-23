"""Local FastAPI web UI for the read-only energy advisor."""

from energy_advisor.web.app import ServeSettings, create_app, run_server

__all__ = ["ServeSettings", "create_app", "run_server"]
