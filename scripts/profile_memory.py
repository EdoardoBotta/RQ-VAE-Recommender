"""Measure process RSS and optionally sample MPS allocations for a training CLI."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import runpy
import sys
import threading
import time

import psutil
import torch

try:
    import resource
except ImportError:  # Windows: report sampled RSS instead of an OS high-water mark.
    resource = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mps", action="store_true", help="Also sample MPS allocator counters.")
    parser.add_argument("--interval", type=float, default=0.1, help="Sampling interval in seconds.")
    parser.add_argument("module", choices=["train_rqvae", "train_decoder"])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if not args.config.is_file():
        parser.error("config file does not exist")
    if args.mps and not torch.backends.mps.is_available():
        parser.error("--mps requires an available MPS device")

    process = psutil.Process()
    peaks = {"rss_bytes": 0, "mps_tensor_bytes": None, "mps_driver_bytes": None}
    sampling_errors = []
    stopped = threading.Event()

    def sample():
        peaks["rss_bytes"] = max(peaks["rss_bytes"], process.memory_info().rss)
        if args.mps:
            peaks["mps_tensor_bytes"] = max(
                peaks["mps_tensor_bytes"] or 0, torch.mps.current_allocated_memory()
            )
            peaks["mps_driver_bytes"] = max(
                peaks["mps_driver_bytes"] or 0, torch.mps.driver_allocated_memory()
            )

    def monitor():
        try:
            while not stopped.wait(args.interval):
                sample()
        except Exception as error:
            sampling_errors.append(f"{type(error).__name__}: {error}")

    sample()
    worker = threading.Thread(target=monitor, daemon=True)
    worker.start()
    original_argv = sys.argv
    started = time.monotonic()
    result = "failed"
    try:
        sys.argv = [args.module, str(args.config)]
        runpy.run_module(args.module, run_name="__main__")
        result = "completed"
    finally:
        stopped.set()
        worker.join()
        sys.argv = original_argv
        try:
            if args.mps:
                torch.mps.synchronize()
            sample()
        except Exception as error:
            sampling_errors.append(f"{type(error).__name__}: {error}")
        rss_kind = "sampled"
        if resource is not None:
            os_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            os_peak *= 1 if sys.platform == "darwin" else 1024
            peaks["rss_bytes"] = max(peaks["rss_bytes"], os_peak)
            rss_kind = "OS high-water mark"
        report = {
            "result": result,
            "module": args.module,
            "config": str(args.config),
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "config_text": args.config.read_text(),
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "physical_ram_bytes": psutil.virtual_memory().total,
            "versions": {name: importlib.metadata.version(name) for name in [
                "torch", "sentence-transformers", "transformers", "torch-geometric",
                "accelerate", "polars", "pandas",
            ]},
            "elapsed_seconds": round(time.monotonic() - started, 2),
            "sample_interval_seconds": args.interval,
            "rss_peak_kind": rss_kind,
            "peaks": peaks,
            "sampling_errors": sampling_errors,
            "notes": [
                "MPS peaks are sampled and may miss short-lived allocations.",
                "RSS and MPS counters can overlap; do not sum them into an exact unified-memory requirement.",
                "These per-process measurements are not a minimum system RAM requirement.",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Memory report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
