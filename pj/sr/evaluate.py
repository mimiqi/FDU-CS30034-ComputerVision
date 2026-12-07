"""Evaluate Bicubic or a saved model using a single RGB protocol."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from .data import PairedImages
from .engine import evaluate_pairs
from .metrics import metric_description
from .model import load_model, parameter_count
from .utils import environment, file_hash, get_device, load_config, seed_everything, write_json


def save_image(path: Path, tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    array = tensor.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    Image.fromarray(np.rint(array * 255).astype(np.uint8)).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--bicubic", action="store_true")
    choice.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"), help="Bicubic protocol; models use checkpoint protocol")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--save-images", action="store_true")
    parser.add_argument("--label", help="Result identity, e.g. imdn_pretrained or imdn_finetuned")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new evaluation directory: {args.output}")
    if args.warmup < 0 or args.repeats < 1:
        raise ValueError("warmup >= 0 and repeats >= 1 are required")
    seed_everything(0)
    device = get_device(args.device)
    pairs = PairedImages(args.manifest, args.split, args.data_root)
    checkpoint = None
    if args.bicubic:
        model, method, parameters = None, "bicubic", 0
        protocol = load_config(args.config)["evaluation"]
    else:
        model, checkpoint = load_model(args.checkpoint, device)
        if checkpoint["manifest_sha256"] != pairs.manifest_sha256:
            raise ValueError("Checkpoint and evaluation manifest differ; reuse the original split manifest")
        method, parameters = checkpoint["variant"], parameter_count(model)
        protocol = checkpoint["config"]["evaluation"]
    args.output.mkdir(parents=True)
    callback = (lambda sample_id, sr: save_image(args.output / "images" / (sample_id + ".png"), sr)) if args.save_images else None
    rows, scores = evaluate_pairs(model, pairs, device, protocol, args.warmup, args.repeats, callback)
    with (args.output / "per_image.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "status": "measured", "method": args.label or method, "variant": method, "split": args.split, **scores,
        "parameters": parameters, "manifest_sha256": pairs.manifest_sha256,
        "protocol": metric_description(protocol), "environment": environment(device),
        "seed": checkpoint["config"]["training"]["seed"] if checkpoint else None,
        "checkpoint_step": checkpoint["step"] if checkpoint else None,
        "checkpoint_sha256": file_hash(args.checkpoint) if checkpoint else None,
        "training_source_sha256": checkpoint["source_sha256"] if checkpoint else None,
        "training_policy": {key: value for key, value in checkpoint["config"]["training"].items() if key != "seed"} if checkpoint else None,
        "model_config": checkpoint["config"]["model"] if checkpoint else None,
        "initialization": checkpoint.get("initialization") if checkpoint else None,
        "inference": {"mode": "full-image", "self_ensemble": False,
                      "padding": ({
                          "swinir_light": "native reflect to window multiple then crop to original x2 extent",
                          "hat_l": "official reflect padding and crop; independent OCAB attention windows batched without spatial image tiling",
                          "atd_v2": "native flip-concatenation to window multiple then crop to original x2 extent",
                      }.get(checkpoint["variant"], "native convolution padding")
                          if checkpoint else "native convolution padding")},
        "timing": {"warmup_per_image": args.warmup, "repeats_per_image": args.repeats,
                   "scope": "full-image forward only; excludes transfers, clipping, metrics and saving",
                   "input_sizes": "per_image.csv; variable size, not an equal-resolution latency benchmark"},
    }
    write_json(args.output / "summary.json", summary)
    print(scores)


if __name__ == "__main__":
    main()

