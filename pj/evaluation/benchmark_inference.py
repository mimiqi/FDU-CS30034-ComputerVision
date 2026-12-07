"""Measure sequential FP32 inference on one GPU with identical RGB input sizes."""
import argparse
import gc
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sr.model import load_model, parameter_count
from sr.utils import environment, file_hash, get_device, seed_everything, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="label=/path/to/checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if min(args.size, args.repeats) < 1 or args.warmup < 0:
        raise ValueError("Invalid benchmark dimensions or repeat count")
    seed_everything(42)
    device = get_device(args.device)
    value = torch.rand(1, 3, args.size, args.size, device=device)
    rows = []
    for item in args.checkpoints:
        label, path = item.split("=", 1)
        model, state = load_model(path, device)
        with torch.inference_mode():
            for _ in range(args.warmup):
                prediction = model(value)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            elapsed = []
            for _ in range(args.repeats):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                prediction = model(value)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed.append((time.perf_counter() - start) * 1000)
        assert list(prediction.shape) == [1, 3, args.size * 2, args.size * 2]
        assert torch.isfinite(prediction).all()
        rows.append({"method": label, "parameters": parameter_count(model),
                     "checkpoint_sha256": file_hash(path), "checkpoint_step": state["step"],
                     "mean_ms": statistics.mean(elapsed), "median_ms": statistics.median(elapsed),
                     "p10_ms": float(np.quantile(elapsed, .1)), "p90_ms": float(np.quantile(elapsed, .9)),
                     "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
                     "raw_ms": elapsed})
        del model, state, prediction
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    write_json(args.output, {"created_utc": datetime.now(timezone.utc).isoformat(),
               "input_shape": list(value.shape), "warmup": args.warmup, "repeats": args.repeats,
               "scope": "synchronized full forward, including internal padding/mask generation; excludes input transfer, metrics and saving",
               "conditions": "sequential models on the same allocated GPU; existing known holder remains running",
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "environment": environment(device), "rows": rows})
    print(rows)


if __name__ == "__main__":
    main()
