"""Serve an optional built browser client alongside the authenticated API."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from starlette.applications import Starlette
from starlette.responses import RedirectResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles


def with_web_ui(api: FastAPI, directory: str | Path) -> Starlette:
    """Mount public assets at /app/ while retaining the API's full lifecycle.

    Only the explicitly selected build directory is exposed. API requests
    continue through all authentication and authorization middleware.
    """
    build = Path(directory).resolve(strict=True)
    if not build.is_dir() or not (build / "index.html").is_file():
        raise ValueError(f"Browser UI build must contain index.html: {build}")

    @asynccontextmanager
    async def lifespan(_application):
        # main() composes coordinator cleanup after constructing this wrapper.
        async with api.router.lifespan_context(api) as state:
            yield state

    async def redirect_to_client(_request):
        return RedirectResponse("/app/")

    return Starlette(
        routes=[
            Route("/app", redirect_to_client, methods=["GET", "HEAD"]),
            Mount("/app", app=StaticFiles(directory=build, html=True), name="browser_ui"),
            Mount("/", app=api),
        ],
        lifespan=lifespan,
    )
