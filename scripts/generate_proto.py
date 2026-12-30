"""Regenerate the committed wire protocol with the pinned gRPC toolchain.

Run `python -m pip install grpcio-tools==1.85.1` first. Use --check in CI
to detect protocol drift without modifying the checkout.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

TOOL_VERSION = "1.85.1"
ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail when committed files need regeneration")
    args = parser.parse_args()
    if version("grpcio-tools") != TOOL_VERSION:
        parser.error(f"Install the pinned generator: python -m pip install grpcio-tools=={TOOL_VERSION}")

    with tempfile.TemporaryDirectory(prefix="distllm-proto-") as temp:
        out = Path(temp)
        subprocess.run(
            [sys.executable, "-m", "grpc_tools.protoc", "-I", str(ROOT / "proto"),
             f"--python_out={out}", f"--grpc_python_out={out}", str(ROOT / "proto/node.proto")],
            check=True,
        )
        grpc = out / "node_pb2_grpc.py"
        grpc.write_text(
            grpc.read_text(encoding="utf-8").replace(
                "import node_pb2 as node__pb2",
                "from distllm.dist import node_pb2 as node__pb2",
            ),
            encoding="utf-8", newline="\n",
        )
        expected = {name: (out / name).read_bytes() for name in ("node_pb2.py", "node_pb2_grpc.py")}
        expected["node.proto"] = (ROOT / "proto/node.proto").read_bytes()
        stale = []
        for name, content in expected.items():
            target = ROOT / "src/distllm/dist" / name
            # Git may check out text with CRLF on Windows. Compare logical
            # lines so --check has the same result on every supported OS.
            if not target.exists() or target.read_bytes().replace(b"\r\n", b"\n") != content.replace(b"\r\n", b"\n"):
                stale.append(name)
                if not args.check:
                    target.write_bytes(content)
        if stale and args.check:
            print("Protocol files are stale: " + ", ".join(stale), file=sys.stderr)
            print("Run python scripts/generate_proto.py and commit the results.", file=sys.stderr)
            return 1
    print("Protocol files are current." if args.check else "Protocol files generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
