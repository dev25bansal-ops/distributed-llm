"""System service launch commands."""

from __future__ import annotations

import typer

from distllm.cli.http_client import make_console

console = make_console()


def system_coordinator(
    model: str = typer.Option(..., "--model", "-m", help="Model name"),
    port: int = typer.Option(50050, "--port", help="Coordinator port"),
    dtype: str = typer.Option("float16", "--dtype", help="Data type"),
    local: bool = typer.Option(False, "--local", "-l", help="Run full model locally"),
    chat_mode: bool = typer.Option(False, "--chat", help="Interactive chat mode (requires --local)"),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Trust remote code"),
    debug: bool = typer.Option(False, "--debug", help="Enable debug mode"),
):
    """Start the coordinator facade for distributed inference."""
    from loguru import logger

    from distllm.cli.coordinator_serve import serve_coordinator
    from distllm.core.coordinator import Coordinator
    from distllm.core.debug import set_debug_mode

    if debug:
        set_debug_mode(True)
        logger.info("Debug mode enabled: tensor shape logging active")

    c = Coordinator(
        model_name=model,
        port=port,
        dtype=dtype,
        trust_remote_code=trust_remote_code or None,
    )

    if local:
        c.load_local_model()
        if chat_mode:
            print(f"Model loaded: {model}")
            while True:
                prompt = input("\nPrompt (or 'quit' to exit): ")
                if prompt.lower() in ('quit', 'exit'):
                    break
                result = c.generate(prompt, max_new_tokens=128)
                print(f"\nResult: {result}")
        else:
            raise typer.Exit(serve_coordinator(c))
    else:
        raise typer.Exit(serve_coordinator(c))


def system_api(
    model: str = typer.Option(..., "--model", "-m", help="Model name"),
    host: str = typer.Option("127.0.0.1", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    dtype: str = typer.Option("float16", "--dtype", help="Data type"),
    local: bool = typer.Option(False, "--local", "-l", help="Load model locally"),
    debug: bool = typer.Option(False, "--debug", help="Enable debug mode"),
    no_auth: bool = typer.Option(False, "--no-auth", help="Disable API key authentication (development only)"),
):
    """Start the OpenAI-compatible REST API server."""
    import os

    import uvicorn
    from loguru import logger

    from distllm.api.server import app, create_coordinator
    from distllm.core.debug import set_debug_mode

    if debug:
        set_debug_mode(True)
        logger.info("Debug mode enabled: tensor shape logging active")

    if no_auth:
        # SECURITY: --no-auth is intentionally not functional.
        # Authentication is always required.  The env var is no longer
        # checked by AuthMiddleware.  Keeping the flag with this warning
        # prevents confusion for users who expect it to work.
        logger.warning(
            "SECURITY: --no-auth is deprecated and has no effect. "
            "Authentication is always required. Use a valid API key."
        )

    _coord_kwargs = dict(model_name=model, dtype=dtype, local=local)
    # NEW-3: honour hardware.preferred_backend (e.g. ollama) from config/env
    # by passing DistLLMSettings the same way the distllm-api entrypoint does.
    try:
        from distllm.config.settings import DistLLMSettings

        _settings = DistLLMSettings.from_yaml()
        _preferred = getattr(
            getattr(_settings, "hardware", None), "preferred_backend", "auto"
        )
        if isinstance(_preferred, str) and _preferred not in ("", "auto"):
            _coord_kwargs["settings"] = _settings
    except Exception:
        pass
    create_coordinator(**_coord_kwargs)
    logger.info(f"Starting API server on {host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")




def register(system_app: typer.Typer) -> None:
    system_app.command("coordinator")(system_coordinator)
    system_app.command("api")(system_api)
