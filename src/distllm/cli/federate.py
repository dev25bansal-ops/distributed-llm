"""Commands for the `federate` group.

Extracted from cli/main.py (F-20): a self-contained command group that never
needed to live in the assembly module. Behaviour is unchanged.
"""

from __future__ import annotations

import os
import typer

from distllm.cli.http_client import auth_headers as _cli_auth_headers
from distllm.cli.http_client import make_console

console = make_console()


federate_app = typer.Typer(help="Federated fine-tuning: train, status")


@federate_app.command("train")
def federate_train(
    model: str = typer.Option(..., "--model", "-m", help="Base model name"),
    adapter: str = typer.Option(..., "--adapter", "-a", help="Adapter ID to fine-tune"),
    data: str = typer.Option(..., "--data", "-d", help="Path to local training data (JSONL)"),
    epochs: int = typer.Option(3, "--epochs", help="Training epochs per round"),
    lr: float = typer.Option(2e-4, "--lr", help="Learning rate"),
    rounds: int = typer.Option(1, "--rounds", help="Number of federated rounds"),
    host: str = typer.Option("localhost", "--host", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    signing_key: str = typer.Option(
        "",
        "--signing-key",
        envvar="DISTLLM_FEDERATED_SIGNING_KEY",
        help=(
            "Base64 Ed25519 private key seed used to sign adapter "
            "submissions (or DISTLLM_FEDERATED_SIGNING_KEY). When set, the "
            "submit request carries a `signature` over "
            "node_id|round_id|adapter_path|loss|dataset_size."
        ),
    ),
):
    """Run federated fine-tuning: train LoRA locally, submit to coordinator for merging."""
    import httpx

    console.print("\n[bold blue]Federated Fine-Tuning[/bold blue]")
    console.print(f"Model: {model}")
    console.print(f"Adapter: {adapter}")
    console.print(f"Data: {data}")
    console.print(f"Epochs: {epochs}, LR: {lr}, Rounds: {rounds}")
    console.print()

    base_url = f"http://{host}:{port}"

    for round_num in range(1, rounds + 1):
        console.print(f"[bold]Round {round_num}/{rounds}[/bold]")

        # 1. Start local training
        console.print("  Training locally...")
        try:
            from distllm.models.adapter import AdapterManager
            from distllm.models.partitioner import ModelPartitioner

            # Load model and adapter
            partitioner = ModelPartitioner(model_name=model)
            partitioner.load_full_model()

            mgr = AdapterManager()
            mgr.set_base_model(partitioner.full_model, partitioner.tokenizer)
            mgr.load_adapter(adapter, adapter)

            # Train
            result = mgr.start_federated_training(
                adapter_id=adapter,
                local_data_path=data,
                epochs=epochs,
                learning_rate=lr,
            )

            if "error" in result:
                console.print(f"  [red]Training failed:[/red] {result['error']}")
                raise typer.Exit(1)

            console.print(f"  Loss: {result['avg_loss']:.4f}, Steps: {result['steps']}")

        except Exception as e:
            console.print(f"  [red]Error:[/red] {e}")
            raise typer.Exit(1)

        # 2. Persist the trained weights where we submit them
        # start_federated_training returns the weights in memory; the submit
        # call below references a path, so write it or the coordinator is told
        # to read a file that does not exist.
        import torch

        weights = result.get("weights") or {}
        import tempfile as _tempfile

        adapter_dir = os.path.join(_tempfile.gettempdir(), "distllm-federated")
        os.makedirs(adapter_dir, exist_ok=True)
        adapter_path = os.path.join(adapter_dir, f"{adapter}.pt")
        if weights:
            torch.save(weights, adapter_path)
            console.print(f"  Saved adapter: {adapter_path}")
        else:
            console.print("  [yellow]No adapter weights produced[/yellow]")

        # 3. Submit to coordinator for merging
        console.print("  Submitting to coordinator...")
        round_ok = False
        node_id = f"cli-{adapter}"
        submit_body = {
            "node_id": node_id,
            "adapter_path": adapter_path,
            "loss": result["avg_loss"],
            "dataset_size": result["steps"],
        }
        try:
            with httpx.Client(timeout=30.0, headers=_cli_auth_headers()) as client:
                # The coordinator only accepts a submission from a node that
                # registered for the current round: register this CLI node
                # (idempotent — re-registering refreshes it) and start a
                # round if none is collecting, instead of always 400ing on a
                # fresh coordinator.
                node_body = {
                    "node_id": node_id,
                    "dataset_size": result["steps"],
                    "local_epochs": epochs,
                    "learning_rate": lr,
                }
                reg = client.post(f"{base_url}/v1/federated/nodes", json=node_body)
                if reg.status_code != 200:
                    console.print(
                        f"  [red]Node registration failed ({reg.status_code}):[/red] "
                        f"{reg.text[:160]}"
                    )
                    round_ok = False
                    raise typer.Exit(1)

                stats_resp = client.get(f"{base_url}/v1/federated/stats")
                stats = stats_resp.json() if stats_resp.status_code == 200 else {}
                if not stats.get("current_round_id") or stats.get("current_round_status") != "collecting":
                    start = client.post(f"{base_url}/v1/federated/rounds")
                    if start.status_code != 200:
                        console.print(
                            f"  [red]Could not start a federated round "
                            f"({start.status_code}):[/red] {start.text[:160]}"
                        )
                        round_ok = False
                        raise typer.Exit(1)
                    stats_resp = client.get(f"{base_url}/v1/federated/stats")
                    stats = stats_resp.json() if stats_resp.status_code == 200 else {}

                if signing_key:
                    # SECURITY (SEC-3): sign the canonical payload the
                    # coordinator verifies:
                    # node_id|round_id|adapter_path|loss|dataset_size.
                    # round_id comes from the live current round.
                    from distllm.cli.federate_signing import (
                        sign_adapter_submission,
                    )

                    round_id = stats.get("current_round_id")
                    if not round_id:
                        console.print(
                            "  [yellow]No active federated round; start one "
                            "at POST /v1/federated/rounds before submitting "
                            "a signed adapter[/yellow]"
                        )
                        round_ok = False
                        raise typer.Exit(1)
                    submit_body["signature"] = sign_adapter_submission(
                        signing_key,
                        node_id=node_id,
                        round_id=round_id,
                        adapter_path=adapter_path,
                        loss=result["avg_loss"],
                        dataset_size=result["steps"],
                    )
                resp = client.post(
                    f"{base_url}/v1/federated/rounds/submit",
                    json=submit_body,
                )
                if resp.status_code == 200:
                    console.print("  [green]Submitted successfully[/green]")
                    round_ok = True
                else:
                    console.print(
                        f"  [yellow]Submission returned {resp.status_code}: "
                        f"{resp.text[:120]}[/yellow]"
                    )
        except httpx.ConnectError:
            console.print("  [yellow]Coordinator not reachable[/yellow]")
        except httpx.HTTPStatusError as e:
            console.print(f"  [yellow]Submission failed: {e}[/yellow]")

        # 4. Trigger merge. A failure here must be reported — the previous
        # version swallowed it in a bare `pass` and then declared success.
        if round_ok:
            try:
                with httpx.Client(timeout=30.0, headers=_cli_auth_headers()) as client:
                    resp = client.post(f"{base_url}/v1/federated/rounds/merge")
                    if resp.status_code == 200:
                        data = resp.json()
                        console.print(f"  [green]Merged:[/green] {data.get('path', 'OK')}")
                    else:
                        console.print(
                            f"  [red]Merge failed ({resp.status_code}):[/red] "
                            f"{resp.text[:160]}"
                        )
                        round_ok = False
            except httpx.ConnectError:
                console.print("  [red]Merge failed:[/red] coordinator unreachable")
                round_ok = False
            except Exception as e:
                console.print(f"  [red]Merge failed:[/red] {e}")
                round_ok = False

        if not round_ok:
            succeeded_rounds = round_num - 1
            console.print(
                f"\n[red]Federated round {round_num} did not complete.[/red]"
            )
            if succeeded_rounds == 0:
                console.print(
                    "[red]No federated round completed — no adapter was merged.[/red]"
                )
                raise typer.Exit(1)
            console.print(
                f"[yellow]{succeeded_rounds}/{rounds} round(s) completed.[/yellow]"
            )
            raise typer.Exit(1)

    console.print(f"\n[green]Federated training complete[/green] ({rounds} round(s))")


@federate_app.command("register-key")
def federate_register_key(
    node_id: str = typer.Option(..., "--node-id", help="Node ID whose key is registered"),
    signing_key: str = typer.Option(
        "",
        "--signing-key",
        envvar="DISTLLM_FEDERATED_SIGNING_KEY",
        help=(
            "Base64 Ed25519 private key seed (or "
            "DISTLLM_FEDERATED_SIGNING_KEY); the matching public key is "
            "derived and registered."
        ),
    ),
    public_key: str = typer.Option(
        "", "--public-key", help="Register this base64 public key directly"
    ),
    host: str = typer.Option("localhost", "--host", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Register a node's Ed25519 public key for signed federated submissions."""
    import httpx

    key_b64 = public_key.strip()
    if not key_b64:
        if not signing_key:
            console.print(
                "[red]Provide --public-key or --signing-key "
                "(or DISTLLM_FEDERATED_SIGNING_KEY)[/red]"
            )
            raise typer.Exit(1)
        from distllm.cli.federate_signing import derive_public_key_b64

        key_b64 = derive_public_key_b64(signing_key)

    try:
        with httpx.Client(timeout=10.0, headers=_cli_auth_headers()) as client:
            # The public-key route 404s for an unregistered node by design
            # (a key must not outlive a node), so register the node first —
            # idempotent: if it already exists this just refreshes it.
            reg = client.post(
                f"http://{host}:{port}/v1/federated/nodes",
                json={"node_id": node_id},
            )
            if reg.status_code != 200:
                console.print(
                    f"[red]Node registration failed ({reg.status_code}):[/red] "
                    f"{reg.text[:160]}"
                )
                raise typer.Exit(1)
            resp = client.post(
                f"http://{host}:{port}/v1/federated/nodes/{node_id}/public-key",
                json={"public_key": key_b64},
            )
    except httpx.ConnectError:
        console.print("[red]Could not connect to coordinator[/red]")
        raise typer.Exit(1)

    if resp.status_code == 200:
        console.print(f"[green]Registered public key for {node_id}[/green]")
        return
    console.print(f"[red]Registration failed ({resp.status_code}):[/red] {resp.text[:160]}")
    raise typer.Exit(1)


@federate_app.command("status")
def federate_status(
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Show federated training status."""
    import httpx

    try:
        with httpx.Client(timeout=10.0, headers=_cli_auth_headers()) as client:
            resp = client.get(f"http://{host}:{port}/v1/federated/stats")
            resp.raise_for_status()
            stats = resp.json()

            console.print("\n[bold]Federated Training Status[/bold]")
            console.print(f"  Total rounds: {stats.get('total_rounds', 0)}")
            console.print(f"  Registered nodes: {stats.get('registered_nodes', 0)}")
            console.print(f"  Active nodes: {stats.get('active_nodes', 0)}")
            console.print(f"  Total versions: {stats.get('total_versions', 0)}")
            console.print(f"  Strategy: {stats.get('merge_strategy', 'N/A')}")
            if stats.get('current_round'):
                console.print(f"  Current round: {stats['current_round']} ({stats.get('current_round_status', '')})")
            if stats.get('avg_loss_last_round') is not None:
                console.print(f"  Avg loss (last round): {stats['avg_loss_last_round']:.4f}")
    except httpx.ConnectError:
        console.print("[red]Could not connect to coordinator[/red]")
        # Unreachable is a failed read: a script must not read exit 0 as success.
        raise typer.Exit(1)


# --- benchmark group ---



def register(model_app: typer.Typer) -> None:
    """Attach this group to the parent app."""
    model_app.add_typer(federate_app, name="federate")
