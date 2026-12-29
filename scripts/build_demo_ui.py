"""Build the focused browser demo for serving at the API's /app/ URL."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path


def build_ui(frontend: Path, output: Path) -> None:
    vite = frontend / "node_modules/vite/bin/vite.js"
    if not shutil.which("node") or not vite.is_file():
        raise RuntimeError("Install Node.js and run npm ci --prefix tauri before building")
    env = {**os.environ, "VITE_DISTLLM_DEMO": "1"}
    subprocess.run(
        ["node", str(vite), "build", "--base", "/app/", "--outDir", str(output)],
        cwd=frontend, env=env, check=True, timeout=120,
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend-dir", type=Path, default=root / "tauri")
    parser.add_argument("--output", type=Path, default=root / "tauri/dist")
    args = parser.parse_args()
    build_ui(args.frontend_dir.resolve(), args.output.resolve())
    print(f"Built browser assets: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
