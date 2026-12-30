"""Record isolated stage-loading memory, with optional full-extraction comparison.

Each stage runs in a fresh process, sequentially on one host. Whole-process
RSS high-water marks include imports and are not allocator-only measurements.
These observations do not establish concurrent capacity or a memory bound.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def measure(args):
    import psutil
    import torch

    from distllm.models.partitioner import ModelPartitioner

    process = psutil.Process()
    before = process.memory_info().rss
    cuda = args.device.startswith("cuda")
    if cuda:
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats()
    start, end = ((0, args.layers // 2 - 1) if args.stage == "first"
                  else (args.layers // 2, args.layers - 1))
    part = ModelPartitioner(args.model, device=args.device, dtype=args.dtype, cache_dir=args.cache_dir)
    attempted = []
    selective = part._try_load_selective

    def load(*values):
        if args.loader == "full-extract":
            return False
        success = selective(*values)
        attempted.append(success)
        if not success:
            raise RuntimeError("Selective loading failed; refusing a misleading fallback measurement")
        return True

    part._try_load_selective = load
    started = time.monotonic()
    part.load_layer_subset(start, end, args.layers)
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    modules = [part.layers, part.embed_tokens, part.position_embeds,
               part.final_norm, part.lm_head, part.rotary_emb]
    tensors = {}
    for module in modules:
        if module is not None:
            for tensor in (*module.parameters(), *module.buffers()):
                if tensor.is_meta:
                    raise AssertionError("A selected stage tensor is still on meta")
                storage = tensor.untyped_storage()
                tensors[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    memory = process.memory_info()
    peak = getattr(memory, "peak_wset", None)
    if peak is None:
        import resource

        native_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = native_peak if sys.platform == "darwin" else native_peak * 1024
    result = {
        "loader": args.loader, "stage": args.stage,
        "assigned_layers": part.assigned_layers,
        "selective_succeeded": attempted == [True],
        "load_elapsed_seconds": round(elapsed, 3),
        "rss_before_loading_bytes": before,
        "rss_after_loading_bytes": memory.rss,
        "process_peak_rss_bytes": peak,
        "retained_stage_storage_bytes": sum(tensors.values()),
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None,
        "gpu_name": torch.cuda.get_device_name() if cuda else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--dtype", choices=("float16", "float32", "bfloat16"), default="float32")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--cache-dir")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--compare-full-extraction", action="store_true",
                        help="Also measure the legacy full-load then extract path; needs full checkpoint capacity")
    parser.add_argument("--output", type=Path, default=Path(".distllm/validation/model-loading"))
    parser.add_argument("--stage", choices=("first", "last"), help=argparse.SUPPRESS)
    parser.add_argument("--loader", choices=("selective", "full-extract"), default="selective", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.layers < 2:
        parser.error("At least two layers are needed for a two-stage comparison")
    os.environ["DISTLLM_MODEL_REVISION"] = args.revision
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.offline:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if args.stage:
        return measure(args)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "observed_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "model": args.model, "revision": args.revision,
        "dtype": args.dtype, "device": args.device, "platform": sys.platform,
        "package_location": importlib.util.find_spec("distllm").origin,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("distributed-llm", "torch", "transformers", "safetensors", "accelerate")},
        "scope": "One fresh process per stage, sequential runs on one computer; loading only, no inference",
        "peak_rss_scope": "OS whole-process high-water RSS since process start, including imports",
        "limitations": ["Single observation per case, not a memory bound",
                        "No simultaneous workers, coordinator, saturation, or network-capacity measurement",
                        "Both paths retain the same stage; full-extract deliberately materializes the complete checkpoint first"],
        "results": [], "passed": False,
    }
    for loader in (("selective", "full-extract") if args.compare_full_extraction else ("selective",)):
        for stage in ("first", "last"):
            case = args.output / f"{loader}-{stage}.json"
            command = [sys.executable, str(Path(__file__).resolve()),
                       "--model", args.model, "--revision", args.revision,
                       "--layers", str(args.layers), "--dtype", args.dtype,
                       "--device", args.device, "--stage", stage, "--loader", loader, "--output", str(case)]
            if args.cache_dir:
                command += ["--cache-dir", args.cache_dir]
            if args.offline:
                command.append("--offline")
            with (args.output / f"{loader}-{stage}.log").open("w", encoding="utf-8") as log:
                try:
                    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=600, check=False)
                    if completed.returncode:
                        raise RuntimeError(f"Child exited {completed.returncode}")
                    report["results"].append(json.loads(case.read_text(encoding="utf-8")))
                except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as exc:
                    report["error"] = f"{loader}-{stage}: {exc}"
                    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                    print(report["error"], file=sys.stderr)
                    return 1
    report["passed"] = True
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Loading observations saved to {args.output / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
