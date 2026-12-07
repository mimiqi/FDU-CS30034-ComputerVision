"""Shared file handling and experiment provenance."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
from pathlib import Path

import numpy as np
import torch


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hash() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).parent
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            raise ValueError("NaN cannot be recorded as a valid result")
        return "Infinity" if value > 0 else "-Infinity"
    return value


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_save(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    # Unsupported nondeterministic operations fail instead of silently changing policy.
    torch.use_deterministic_algorithms(True)


def get_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("This initial implementation supports cpu or cuda only")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; install an appropriate PyTorch build or use cpu")
    return device


def environment(device: torch.device) -> dict:
    packages = {}
    for package in ("torch", "numpy", "Pillow", "scikit-image", "matplotlib", "timm"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not installed"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "cuda_runtime": torch.version.cuda,
        "source_sha256": source_hash(),
        "precision": {"dtype": "float32", "autocast": False,
                      "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                      "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                      "deterministic": torch.are_deterministic_algorithms_enabled()},
    }


def load_config(path: str | Path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    training = cfg["training"]
    for key in ("patch_size", "batch_size", "max_steps", "validate_every", "log_every"):
        if not isinstance(training[key], int) or training[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    if training["num_workers"] < 0 or not 0 <= training["seed"] < 2**32:
        raise ValueError("Invalid num_workers or seed")
    if not 0 <= training["min_learning_rate"] <= training["learning_rate"]:
        raise ValueError("Invalid learning-rate interval")
    if training["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive")
    validate_protocol(cfg["evaluation"])
    return cfg


def validate_protocol(protocol: dict) -> None:
    expected = {"border", "data_range", "ssim_win_size", "ssim_sigma"}
    if set(protocol) != expected:
        raise ValueError(f"Evaluation keys must be {sorted(expected)}")
    if not isinstance(protocol["border"], int) or protocol["border"] < 0:
        raise ValueError("border must be a nonnegative HR-pixel count")
    if protocol["data_range"] != 1.0:
        raise ValueError("Only RGB float images in [0, 1] are supported")
    if protocol["ssim_win_size"] != 11 or protocol["ssim_sigma"] != 1.5:
        raise ValueError("This implementation fixes Gaussian SSIM to window=11 and sigma=1.5")

