"""Login to the panels: every request needs a user name and a password."""
import base64
import os
import secrets

from fastapi import FastAPI, Request, Response


def add_login(app: FastAPI, open_paths: tuple[str, ...] = ()) -> None:
    """Protect all addresses of the panel, except those that start with open_paths."""
    user = os.environ.get("PANEL_USER", "")
    password = os.environ.get("PANEL_PASSWORD", "")
    if not user or not password:
        raise RuntimeError("Set the passwords of the panels in the .env file (see .env.example)")
    expected = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()

    @app.middleware("http")
    async def check_password(request: Request, call_next):
        given = request.headers.get("authorization", "")
        is_open = request.url.path.startswith(open_paths)
        if is_open or secrets.compare_digest(given.encode(), expected.encode()):
            return await call_next(request)
        return Response("Login required", 401, {"WWW-Authenticate": 'Basic realm="FedLearn"'})
