"""``distllm model pull``, ``model warmup``, and ``distllm tokenize`` (ADD-04..06).

``model pull`` pre-downloads a HuggingFace snapshot **without a running
server**, so a cluster can be prepared offline. It shares the cache-root
resolution with ``tune`` and honours ``--download-dir`` exactly like
``system run --download-dir``: a custom directory means a plain snapshot
(``local_dir``), the default means the standard HuggingFace cache layout.

``model warmup`` calls ``POST /v1/models/{model_id:path}/warmup`` — the route
exists in ``routes/health.py`` and runs one dummy generation so CUDA graphs
and kernel caches are warm before real traffic.

``tokenize`` posts to ``/v1/tokenize`` and, like any well-behaved Unix
filter, reads stdin when no text argument is given (``... | distllm
tokenize``). When the server is unreachable it falls back to local tiktoken
with the same cl100k_base encoding the API uses, so token counting works on
a laptop that has not started a cluster. No local tiktoken either means an
honest nonzero exit, never a fabricated count.
"""

from __future__ import annotations

import sys

import httpx
import typer
from rich.table import Table

from distllm.cli.http_client import client_for, format_http_error, make_console

console = make_console()


def _pull_model(
    model_id: str,
    download_dir: str | None,
    revision: str | None,
) -> bool:
    """Download *model_id* from HuggingFace. Returns False on any failure.

    No server required. ``download_dir`` None keeps the standard HF cache
    layout (resumable, shared between runs); an explicit directory is a
    plain snapshot, which is what ``system run --download-dir`` expects.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        console.print(
            "[red]Error:[/red] model pull needs the 'huggingface-hub' package.\n"
            "Install it with: [cyan]pip install 'distributed-llm[self-hosted]'[/cyan]"
        )
        return False

    kwargs: dict = {"repo_id": model_id}
    if revision:
        kwargs["revision"] = revision
    if download_dir:
        # local_dir semantics: files land exactly where the user asked, not
        # under models--org--name; the coordinator's cache_dir path consumes
        # this same directory.
        kwargs["local_dir"] = download_dir
    else:
        from distllm.cli.tune import _hub_cache_dirs

        roots = _hub_cache_dirs()
        if roots:
            kwargs["cache_dir"] = str(roots[0])

    dest = download_dir or kwargs.get("cache_dir", "(default HuggingFace cache)")
    console.print(f"Downloading [cyan]{model_id}[/cyan] to {dest} ...")
    try:
        path = snapshot_download(**kwargs)  # nosec B615 - kwargs built only from typed repo_id/revision/local_dir params above; no user-controlled keys reach the call
    except Exception as exc:
        # Offline / gated repo / typo all land here; name the model so the
        # message is actionable rather than a bare hub traceback.
        console.print(f"[red]Download failed for {model_id}:[/red] {exc}")
        return False

    console.print(f"[green]Downloaded:[/green] {model_id}")
    console.print(f"  Path: {path}")
    return True


def _warmup_model(host: str, port: int, model_id: str) -> bool:
    """POST the warmup route; nonzero exit on unreachable server or refusal."""
    try:
        with client_for(host, port, timeout=180.0) as client:
            resp = client.post(f"/v1/models/{model_id}/warmup")
            if resp.status_code != 200:
                console.print(f"[red]Warmup failed for {model_id}:[/red] HTTP {resp.status_code}")
                try:
                    detail = resp.json().get("detail") or resp.json().get("error", {})
                    if isinstance(detail, dict):
                        detail = detail.get("message", detail)
                    if detail:
                        console.print(f"  {detail}")
                except ValueError:
                    pass
                return False
            data = resp.json()
    except httpx.ConnectError:
        console.print(
            f"[red]Error:[/red] Could not connect to {host}:{port}.\n"
            "Warmup needs the API server running with a loaded model:\n"
            "  [cyan]distllm cluster start --model <model>[/cyan]"
        )
        return False
    except httpx.HTTPStatusError as exc:
        console.print(f"[red]Error:[/red] {format_http_error(exc)}")
        return False

    console.print(
        f"[green]Warmup OK:[/green] {data.get('model', model_id)} "
        f"({data.get('warmup_tokens', '?')} warmup tokens, "
        f"{data.get('length', '?')} chars generated)"
    )
    return True


def _tokenize_text(text: str, model: str, host: str, port: int, no_server: bool) -> int:
    """Count tokens for *text*. Returns the count; exits nonzero on failure.

    Server first (it uses the model's real tokenizer when available), then a
    local tiktoken fallback with the API's own cl100k_base encoding. The
    fallback is labelled so a user is never misled about which tokenizer
    produced the number.
    """
    if not no_server:
        try:
            with client_for(host, port, timeout=10.0, connect_timeout=0.75) as client:
                resp = client.post("/v1/tokenize", json={"model": model, "input": text})
                if resp.status_code == 200:
                    n = int(resp.json()["input_tokens"])
                    # --model is user input and may contain Rich markup
                    # characters (e.g. "[/dim]"), which would raise
                    # MarkupError or be silently swallowed as a tag.
                    from rich.markup import escape

                    console.print(
                        f"{n} tokens [dim](server: {escape(model)})[/dim]",
                        highlight=False,
                    )
                    return n
                if resp.status_code == 503:
                    pass  # server without tiktoken -> try local below
                else:
                    console.print(
                        f"[red]Tokenize failed:[/red] HTTP {resp.status_code}"
                    )
                    raise typer.Exit(1)
        except httpx.ConnectError:
            pass  # fall through to local
        except Exception as exc:
            console.print(f"[red]Error talking to {host}:{port}:[/red] {exc}")
            raise typer.Exit(1)

    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        n = len(enc.encode(text, disallowed_special=()))
        console.print(f"{n} tokens [dim](cl100k_base, local)[/dim]", highlight=False)
        return n
    except ImportError:
        console.print(
            "[red]Neither a reachable server nor the local 'tiktoken' package "
            "is available.[/red]\n"
            "Start the server ([cyan]distllm cluster start[/cyan]) or "
            "[cyan]pip install tiktoken[/cyan]."
        )
        raise typer.Exit(1)


# ── Typer registration ─────────────────────────────────────────────────────


def pull(
    model_id: str = typer.Argument(..., help="HuggingFace model id, e.g. HuggingFaceTB/SmolLM-135M"),
    download_dir: str | None = typer.Option(
        None, "--download-dir", "-d",
        help="Download into this directory instead of the default HuggingFace cache",
    ),
    revision: str | None = typer.Option(
        None, "--revision", "-r", help="Branch, tag, or commit to download"
    ),
) -> None:
    """Pre-download a model without a running server."""
    if not _pull_model(model_id, download_dir, revision):
        raise typer.Exit(1)


def warmup(
    model_id: str = typer.Argument(..., help="Model id as registered on the server"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
) -> None:
    """Warm a loaded model (one dummy generation) to cut first-token latency."""
    if not _warmup_model(host, port, model_id):
        raise typer.Exit(1)


def tokenize(
    text: str | None = typer.Argument(None, help="Text to tokenize (omit to read stdin)"),
    model: str = typer.Option("distributed-llm", "--model", "-m", help="Model id whose tokenizer to use"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    local: bool = typer.Option(False, "--local", help="Skip the server, tokenize locally with tiktoken"),
) -> None:
    """Count tokens for text or stdin."""
    if text is None:
        if sys.stdin is None or sys.stdin.isatty():
            console.print(
                "[red]No text given.[/red] Pass it as an argument or pipe it in:\n"
                "  [cyan]echo 'hello world' | distllm tokenize[/cyan]"
            )
            raise typer.Exit(1)
        text = sys.stdin.read()
    if not text:
        console.print("[red]Empty input — nothing to tokenize.[/red]")
        raise typer.Exit(1)
    _tokenize_text(text, model, host, port, no_server=local)


def register_model_ops(model_app: typer.Typer) -> None:
    """Attach pull/warmup to the ``model`` group."""
    model_app.command("pull")(pull)
    model_app.command("warmup")(warmup)


def register_tokenize(app: typer.Typer) -> None:
    """Attach the top-level ``tokenize`` command."""
    app.command("tokenize")(tokenize)