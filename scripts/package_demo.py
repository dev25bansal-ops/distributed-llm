"""Package a clean checkout with matching wheel/sdist and prebuilt browser assets."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import tarfile
import zipfile
from pathlib import Path


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", required=True, type=Path)
    parser.add_argument("--ui-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=root / ".distllm/deliverables")
    parser.add_argument("--recording", action="append", type=Path, default=[])
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip():
        parser.error("Commit the checkout before packaging an identified snapshot")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    wheels, sources = list(args.packages.glob("*.whl")), list(args.packages.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1 or not (args.ui_dir / "index.html").is_file():
        parser.error("Require one wheel, one source archive and a built browser index.html")
    package_manifest = []
    with zipfile.ZipFile(wheels[0]) as wheel, tarfile.open(sources[0]) as source:
        source_prefix = source.getmembers()[0].name.split("/")[0] + "/src/"
        names = sorted(
            n for n in wheel.namelist() if n.startswith("distllm/") and not n.endswith("/")
        )
        for relative in names:
            blobs = [
                wheel.read(relative),
                source.extractfile(source_prefix + relative).read(),
                (root / "src" / relative).read_bytes(),
            ]
            if Path(relative).suffix in (".py", ".proto"):
                blobs = [data.replace(b"\r\n", b"\n") for data in blobs]
            if not blobs[0] == blobs[1] == blobs[2]:
                raise ValueError(f"Wheel, sdist and checkout differ: {relative}")
            package_manifest.append(relative + " " + digest(blobs[0]))
    files: dict[str, bytes] = {}
    for path in [*wheels, *sources]:
        files["packages/" + path.name] = path.read_bytes()
    include = [
        "LICENSE",
        "scripts/run_demo.py",
        "scripts/verify_launch.py",
        "scripts/verify_launch_load.py",
        "scripts/verify_launch_resources.py",
        "scripts/verify_model_loading.py",
        "scripts/verify_key_persistence.py",
        "scripts/verify_team_persistence.py",
        "scripts/verify_launch_proxy.py",
        "scripts/verify_launch_ui.py",
        "scripts/launch_tls.py",
        "scripts/build_demo_ui.py",
        "scripts/package_demo.py",
        "tauri/scripts/verify-live.mjs",
        "tauri/scripts/verify-team.mjs",
        "tauri/package.json",
        "tauri/package-lock.json",
        "docs/LAUNCH_DEMO.md",
        "docs/LAUNCH_READINESS.md",
        "docs/TLS_DEPLOYMENT.md",
        "docs/YC_STARTUP_PACKAGE.md",
        "docs/demo-script.md",
        "docs/EVALUATION.md",
        "docs/API_KEYS.md",
        "docs/TEAM_ACCOUNTS.md",
        "docs/PRODUCT_ROADMAP.md",
        "docs/PRIVACY_MODEL.md",
        "docs/DistLLM-Pitch-Deck.pptx",
        "docs/DistLLM-Pitch-Deck.pdf",
        "examples/evaluation/support-triage.jsonl",
    ]
    include += [
        p.relative_to(root).as_posix()
        for p in sorted((root / "docs/validation").glob("launch-*.json"))
    ]
    for relative in include:
        files[relative] = (root / relative).read_bytes()
    for path in sorted(args.ui_dir.rglob("*")):
        if path.is_file():
            files["web/" + path.relative_to(args.ui_dir).as_posix()] = path.read_bytes()
    for index, path in enumerate(args.recording, 1):
        files[f"recordings/{index}-{path.name}"] = path.read_bytes()
    metadata = {
        "source_commit": commit,
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "engineering_snapshot": True,
        "package_version": "0.7.0",
        "artifacts": [
            {"name": p.name, "sha256": digest(p.read_bytes())} for p in [*wheels, *sources]
        ],
        "matching_wheel_sdist_checkout_files": len(names),
        "normalized_package_manifest_sha256": digest("\n".join(package_manifest).encode()),
        "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "model_revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "scope": "One computer, two CPU layer workers. No weights or credentials included.",
        "hosted_confirmation_at_creation": "See docs/validation records for their exact source commits; this snapshot is not a release.",
    }
    files["BUILD-METADATA.json"] = (json.dumps(metadata, indent=2) + "\n").encode()
    files["RUN_DEMO.md"] = b"""# Run this engineering preview

Use Python 3.11 in an isolated environment. From the extracted directory:

```sh
python -m venv .venv
# PowerShell: .venv/Scripts/Activate.ps1
# Bash: source .venv/bin/activate
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'packages/distributed_llm-0.7.0-py3-none-any.whl[cli,self-hosted]' transformers==5.13.1 torch==2.16.0
python -m pip check
python scripts/run_demo.py --built-ui web
```

First startup downloads the pinned small model. Cache it before an offline
presentation, then add --offline. No model weights or credentials are included.
Read the credential file printed by the launcher; enter it in Settings and
leave API Endpoint empty. In Chat, clear System Prompt, set Temperature to 0
and Max Tokens to 32. Ask: What is the capital of France? Answer in one sentence.
The recorded answer is: The capital of France is Paris. Inspect both worker
layer ranges in Cluster. Stop with Ctrl+C. The launcher removes its key.

For personal and shared chats, follow docs/TEAM_ACCOUNTS.md. Create your first
person as an Admin before personal sign-in removes the saved service key.
Use a second browser profile to demonstrate explicit viewer/editor sharing.
The demo deletes its isolated accounts and conversations when it stops.
Machine and identity administrators must be trusted; this preview does not
hide content from them. Member-owned scoped API keys remain planned.
The included pitch deck predates this account milestone; use the walkthrough
and validation record to present its current tested scope.

Use docs/EVALUATION.md for JSONL workloads and saved quality gates. The small
model scored 0/6 on the fictional support-triage example; that result remains
in docs/validation/launch-evaluation.json. This is an engineering demo, not
customer-quality, independent-machine, larger-model-capacity or cost evidence.

The launcher uses loopback HTTP/gRPC. See docs/TLS_DEPLOYMENT.md for the
separately tested HTTPS and worker-TLS flow. This archive is a local snapshot,
not a published release. Read BUILD-METADATA.json for its source and hashes.
"""
    files["SHA256SUMS"] = "".join(
        digest(data) + "  " + name + "\n" for name, data in sorted(files.items())
    ).encode()
    args.output.mkdir(parents=True, exist_ok=True)
    name = "distllm-demo-" + commit[:8]
    archive = args.output / (name + ".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as output:
        for relative, data in sorted(files.items()):
            output.writestr(name + "/" + relative, data)
    with zipfile.ZipFile(archive) as check:
        if check.testzip() is not None:
            raise ValueError("Archive failed CRC verification")
        for relative, data in files.items():
            if check.read(name + "/" + relative) != data:
                raise ValueError(f"Archive mismatch: {relative}")
    receipt = {
        "name": archive.name,
        "source_commit": commit,
        "files": len(files),
        "bytes": archive.stat().st_size,
        "sha256": digest(archive.read_bytes()),
    }
    archive.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
