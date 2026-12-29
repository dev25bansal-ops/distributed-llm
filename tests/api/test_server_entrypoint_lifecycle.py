"""The CLI server must run application startup and release its coordinator."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("request_failure", [False, True])
def test_cli_runs_application_lifecycle_and_releases_resources(monkeypatch, request_failure):
    from distllm.api import server, server_lifespan

    events = []
    coord = SimpleNamespace(
        scheduler=None,
        stop=Mock(side_effect=lambda: events.append("coordinator stopped")),
        _node_server=SimpleNamespace(stop=Mock(side_effect=lambda: events.append("grpc stopped"))),
    )
    shared = SimpleNamespace(coordinator=coord, ws_broadcast_task=None)
    plugins = SimpleNamespace(stop_all=lambda: events.append("plugins stopped"))
    monkeypatch.setattr(server, "state", shared)
    monkeypatch.setattr(server_lifespan, "state", shared)
    monkeypatch.setattr(server_lifespan, "_init_observability", lambda: events.append("observability"))
    monkeypatch.setattr(server_lifespan, "PluginSystem", lambda **kw: plugins)
    monkeypatch.setattr(server_lifespan, "_init_plugins", lambda ps: events.append("plugins started"))
    monkeypatch.setattr(server_lifespan, "_start_ws_broadcaster", lambda: events.append("broadcaster"))
    monkeypatch.setattr(server_lifespan, "get_api_key_store", lambda: SimpleNamespace(get_display_key=lambda: None))
    # SIGHUP is unavailable on Windows; disable it on Unix as well so this
    # test never changes the host's signal handler or starts a reload task.
    import signal
    monkeypatch.delattr(signal, "SIGHUP", raising=False)
    settings = SimpleNamespace(
        model=SimpleNamespace(name="test-model", dtype="float32"),
        coordinator=SimpleNamespace(host="127.0.0.1", api_port=8000),
    )
    monkeypatch.setattr(server, "_load_settings", lambda args: settings)
    monkeypatch.setattr(server, "create_coordinator", lambda **kw: coord)
    monkeypatch.setattr(server, "_build_uvicorn_config", lambda app, **kw: app)
    monkeypatch.setattr("sys.argv", ["distllm-api", "--model", "test-model"])
    # main wraps the context. Restore it after this test to avoid wrapping
    # another test's coordinator on subsequent invocations.
    monkeypatch.setattr(server.app.router, "lifespan_context", server.lifespan)

    class Host:
        def __init__(self, app):
            self.app = app

        def run(self):
            async def serve():
                async with self.app.router.lifespan_context(self.app):
                    events.append("serving")
                    if request_failure:
                        raise RuntimeError("host failure")
            asyncio.run(serve())

    monkeypatch.setattr(server.uvicorn, "Server", Host)
    if request_failure:
        with pytest.raises(RuntimeError, match="host failure"):
            server.main()
    else:
        server.main()
    assert events == [
        "observability", "plugins started", "broadcaster", "serving",
        "coordinator stopped", "grpc stopped", "plugins stopped",
    ]
