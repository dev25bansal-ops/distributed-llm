"""Optional browser assets must not change API authentication or lifecycle."""

from contextlib import asynccontextmanager

import pytest
from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from distllm.api.web_ui import with_web_ui


def test_built_ui_lifecycle_assets_and_api_authentication(tmp_path):
    events = []

    @asynccontextmanager
    async def lifespan(_app):
        events.append("start")
        yield
        events.append("stop")

    api = FastAPI(lifespan=lifespan)

    @api.get("/v1/models")
    def models(authorization: str = Header(default="")):
        if authorization != "Bearer test-browser-credential":
            raise HTTPException(status_code=401)
        return {"data": []}

    build = tmp_path / "build"
    build.mkdir()
    (build / "index.html").write_text('<script src="/app/assets/client.js"></script>', encoding="utf-8")
    (build / "assets").mkdir()
    (build / "assets/client.js").write_text('console.log("browser")', encoding="utf-8")
    (tmp_path / "private.txt").write_text("must stay private", encoding="utf-8")
    with TestClient(with_web_ui(api, build)) as client:
        assert events == ["start"]
        assert client.get("/app", follow_redirects=False).status_code == 307
        assert client.get("/app/").status_code == 200
        script = client.get("/app/assets/client.js")
        assert script.status_code == 200
        assert "javascript" in script.headers["content-type"]
        assert client.head("/app/").status_code == 200
        assert client.post("/app/").status_code == 405
        assert client.get("/app/assets/missing.js").status_code == 404
        traversal = client.get("/app/%2e%2e%2fprivate.txt")
        assert traversal.status_code == 404
        assert "must stay private" not in traversal.text
        assert client.get("/v1/models").status_code == 401
        assert client.get("/v1/models", headers={"Authorization": "Bearer test-browser-credential"}).status_code == 200
        assert client.get("/application").status_code == 404
    assert events == ["start", "stop"]


def test_web_ui_uses_lifecycle_composed_after_construction(tmp_path):
    api = FastAPI()
    (tmp_path / "index.html").write_text("client", encoding="utf-8")
    wrapper = with_web_ui(api, tmp_path)
    events = []

    @asynccontextmanager
    async def lifecycle(_app):
        events.append("coordinator start")
        yield
        events.append("coordinator stop")

    api.router.lifespan_context = lifecycle
    with TestClient(wrapper):
        assert events == ["coordinator start"]
    assert events == ["coordinator start", "coordinator stop"]


def test_web_ui_rejects_missing_build(tmp_path):
    with pytest.raises(ValueError, match="index.html"):
        with_web_ui(FastAPI(), tmp_path)
    with pytest.raises(FileNotFoundError):
        with_web_ui(FastAPI(), tmp_path / "missing")
