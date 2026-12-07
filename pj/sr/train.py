"""Train an x2 backbone; validation alone selects checkpoints."""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .data import PairedImages, TrainingPatches
from .engine import evaluate_pairs
from .model import MODEL_VARIANTS, build_model, load_pretrained, parameter_count
from .utils import atomic_save, environment, get_device, load_config, seed_everything, source_hash, write_json


def append_csv(path, row):
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def rewind_log(path, step):
    if not path.exists():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = [row for row in reader if int(row["step"]) <= step]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--variant", choices=MODEL_VARIANTS, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true", help="Resume this run's last validation checkpoint")
    parser.add_argument("--pretrained", type=Path, help="Strict official-weight or parent-checkpoint initialization")
    parser.add_argument("--stop-after", type=int, help="Pause at this step without changing the configured schedule")
    args = parser.parse_args()
    if args.resume and args.pretrained:
        raise ValueError("Use --resume or --pretrained, not both")
    cfg = load_config(args.config)
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")
        cfg["training"]["seed"] = args.seed
    training = cfg["training"]
    stop_step = args.stop_after if args.stop_after is not None else training["max_steps"]
    if not 1 <= stop_step <= training["max_steps"]:
        raise ValueError("stop-after must be within the configured step budget")
    seed_everything(training["seed"])
    device = get_device(args.device)
    run = args.run_dir.resolve()
    if not args.resume and run.exists() and any(run.iterdir()):
        raise FileExistsError("Run directory is not empty; use a new directory or --resume")
    last_path = run / "checkpoints" / "last.pt"
    if args.resume and not last_path.is_file():
        raise FileNotFoundError(last_path)
    train_pairs = PairedImages(args.manifest, "train", args.data_root,
                              cache_images=training.get("cache_images", 0))
    validation = PairedImages(args.manifest, "val", args.data_root,
                             cache_images=training.get("validation_cache_images", 0))
    patches = TrainingPatches(train_pairs, training["patch_size"],
                              training["max_steps"] * training["batch_size"], training["seed"])
    model = build_model(cfg["model"], args.variant)
    initialization = load_pretrained(model, args.pretrained) if args.pretrained else {"type": "random"}
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"], betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=training["max_steps"], eta_min=training["min_learning_rate"])
    criterion = nn.L1Loss()
    start_step, best_step = 0, 0
    best_psnr, best_model = -math.inf, None
    log_sum, log_count, log_seconds = 0.0, 0, 0.0
    if args.resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state.get("format_version") != 1 or state["variant"] != args.variant or state["config"] != cfg:
            raise ValueError("Resume requires the identical model, variant and training/evaluation configuration")
        if state["manifest_sha256"] != train_pairs.manifest_sha256 or state["source_sha256"] != source_hash():
            raise ValueError("Manifest or source changed; resume is refused to preserve experiment identity")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_step, best_step = state["step"], state["best_step"]
        best_psnr, best_model = state["best_psnr"], state["best_model"]
        log_sum, log_count = state["log_sum"], state["log_count"]
        log_seconds = state.get("log_seconds", 0.0)
        initialization = state.get("initialization", {"type": "legacy"})
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        for filename in ("train.csv", "validation.csv"):
            rewind_log(run / filename, start_step)
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / "config.json", {**cfg, "variant": args.variant})
    write_json(run / ("resume_environment.json" if args.resume else "environment.json"), environment(device))
    (run / "manifest.json").write_bytes(args.manifest.read_bytes())
    if not args.resume:
        shutil.copytree(Path(__file__).parent, run / "source" / "sr",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    metadata = {
        "format_version": 1, "variant": args.variant, "config": cfg,
        "manifest_sha256": train_pairs.manifest_sha256,
        "source_sha256": source_hash(), "parameters": parameter_count(model),
        "initialization": initialization,
    }
    if best_model is not None:
        # last.pt includes the best weights, so an interrupted best.pt write is recoverable.
        atomic_save({**metadata, "model": best_model, "step": best_step,
                     "validation_psnr": best_psnr}, run / "checkpoints" / "best.pt")
    def save_checkpoint(step):
        state = {
            **metadata, "model": cpu_state(model), "step": step,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "best_psnr": best_psnr, "best_step": best_step, "best_model": best_model,
            "log_sum": log_sum, "log_count": log_count, "log_seconds": log_seconds,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        atomic_save(state, last_path)
        atomic_save({**metadata, "model": best_model, "step": best_step,
                     "validation_psnr": best_psnr}, run / "checkpoints" / "best.pt")

    if start_step == 0 and best_model is None and training.get("validate_initial", False):
        _, scores = evaluate_pairs(model, validation, device, cfg["evaluation"])
        append_csv(run / "validation.csv", {"step": 0, **scores})
        best_psnr, best_model = scores["psnr_rgb_db"], cpu_state(model)
        save_checkpoint(0)
        shutil.copyfile(run / "checkpoints" / "best.pt", run / "checkpoints" / "initial.pt")
        print(f"initial validation RGB PSNR={best_psnr:.4f} SSIM={scores['ssim_rgb']:.6f}")
    if start_step >= stop_step:
        print("Run already reached the requested stopping step")
        return
    remaining = Subset(patches, range(start_step * training["batch_size"], stop_step * training["batch_size"]))
    loader = DataLoader(
        remaining, batch_size=training["batch_size"], shuffle=False, drop_last=True,
        num_workers=training["num_workers"], pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(training["seed"]),
        persistent_workers=training["num_workers"] > 0,
    )
    print(f"Training {args.variant}: {metadata['parameters']} parameters, {len(train_pairs)} train pairs, {len(validation)} val pairs")
    model.train()
    previous_step_end = time.perf_counter()
    for step, (lr, hr) in enumerate(loader, start=start_step + 1):
        lr, hr = lr.to(device, non_blocking=True), hr.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(lr)
        loss = criterion(prediction, hr)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        # Non-finite gradients must not silently contaminate a saved model.
        finite_gradients = [torch.isfinite(parameter.grad).all() for parameter in model.parameters()
                            if parameter.grad is not None]
        if not finite_gradients or not torch.stack(finite_gradients).all():
            raise FloatingPointError(f"Non-finite gradient at step {step}")
        lr_used = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        log_sum += loss.item()
        log_count += 1
        log_seconds += time.perf_counter() - previous_step_end
        if step % training["log_every"] == 0 or step == stop_step:
            row = {"step": step, "l1": log_sum / log_count, "learning_rate": lr_used,
                   "seconds_per_step": log_seconds / log_count}
            append_csv(run / "train.csv", row)
            print(f"step={step} L1={row['l1']:.6f} seconds/step={row['seconds_per_step']:.3f}")
            log_sum, log_count, log_seconds = 0.0, 0, 0.0
        if step % training["validate_every"] == 0 or step == stop_step:
            # Release training activations before full-image validation.
            del prediction, loss, lr, hr
            _, scores = evaluate_pairs(model, validation, device, cfg["evaluation"])
            append_csv(run / "validation.csv", {"step": step, **scores})
            if best_model is None or scores["psnr_rgb_db"] > best_psnr:
                best_psnr, best_step, best_model = scores["psnr_rgb_db"], step, cpu_state(model)
            save_checkpoint(step)
            print(f"validation step={step} RGB PSNR={scores['psnr_rgb_db']:.4f} SSIM={scores['ssim_rgb']:.6f}")
            model.train()
        previous_step_end = time.perf_counter()
    print(f"Stopped at step={stop_step}/{training['max_steps']}; best validation step={best_step}. Test evaluation is a separate command.")


if __name__ == "__main__":
    main()

