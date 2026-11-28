"""Exercise real text encoding and both training CLIs on synthetic P5-format data."""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

try:
    import resource
except ImportError:  # Windows has no resource module.
    resource = None


def prepare_fixture(root):
    """Write 32 fictional catalog items and 12 short user sequences."""
    root = Path(root) / "raw" / "beauty"
    root.mkdir(parents=True, exist_ok=True)
    mapping = {f"fixture-{i}": i + 1 for i in range(32)}
    (root / "datamaps.json").write_text(json.dumps({"item2id": mapping}))
    with gzip.open(root / "meta.json.gz", "wt", encoding="utf-8") as stream:
        for i, asin in enumerate(mapping):
            stream.write(repr({
                "asin": asin,
                "title": f"Example {['soap', 'shampoo', 'cream', 'brush'][i % 4]} {i}",
                "brand": f"Fictional brand {i % 3}",
                "categories": [["Beauty", "Synthetic example"]],
                "price": f"{i + 1}.00",
            }) + "\n")
    sequences = [
        " ".join(map(str, [u + 1] + [(u * 2 + j) % 32 + 1 for j in range(8)]))
        for u in range(12)
    ]
    (root / "sequential_data.txt").write_text("\n".join(sequences) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached model weights only.")
    args = parser.parse_args()
    root = Path("out/review-smoke")
    prepare_fixture(root / "dataset")
    env = dict(os.environ, ACCELERATE_USE_CPU="true", TORCHDYNAMO_DISABLE="1", WANDB_MODE="disabled")
    if args.offline:
        env["HF_HUB_OFFLINE"] = "1"
    runs = []
    for module, config in [
        ("train_rqvae", "configs/rqvae_amazon_smoke.gin"),
        ("train_decoder", "configs/decoder_amazon_smoke.gin"),
    ]:
        command = [sys.executable, "-m", module, config]
        started = time.monotonic()
        log = root / f"{module}.log"
        with log.open("w") as stream:
            result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
        runs.append({"command": command, "exit_code": result.returncode,
                     "seconds": round(time.monotonic() - started, 2), "log": str(log)})
        if result.returncode:
            print(log.read_text(), file=sys.stderr)
            raise SystemExit(result.returncode)
    # A zero exit code is insufficient: require both new checkpoints and metrics.
    for stage in ("rqvae", "decoder"):
        if not (root / stage / "checkpoint_1.pt").is_file():
            raise RuntimeError(f"Missing {stage} checkpoint")
    if "ndcg" not in (root / "train_decoder.log").read_text().lower():
        raise RuntimeError("Retrieval run did not report ranking metrics")
    peak_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss if resource else None
    report = {
        "fixture": "32 synthetic items, 12 synthetic users; not a ranking benchmark",
        "python": sys.version, "platform": platform.platform(),
        "machine": platform.machine(), "device": "cpu", "seed": 13,
        "compilation": "disabled for this short CPU verification",
        "peak_child_rss_mib": round(peak_rss / (1024 ** 2 if sys.platform == "darwin" else 1024), 2) if peak_rss is not None else None,
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "encoder_revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "configs_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [Path("configs/rqvae_amazon_smoke.gin"), Path("configs/decoder_amazon_smoke.gin")]},
        "versions": {name: importlib.metadata.version(name) for name in
                     ["torch", "torch-geometric", "sentence-transformers", "transformers", "polars", "pandas", "accelerate"]},
        "runs": runs,
    }
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
