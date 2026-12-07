"""Summarize measured records and render paired, reproducible whole/crop figures."""
import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sr.utils import file_hash, write_json


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def image(path):
    with Image.open(path) as source:
        return np.asarray(source.convert("RGB")).copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", nargs="+", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs", nargs="*", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures-per-camera", type=int, default=3)
    parser.add_argument("--case-ids", nargs="+", help="Explicit diagnostic image IDs, recorded separately from random sampling")
    parser.add_argument("--display-methods", nargs="+", help="Methods to show in image panels; all supplied methods remain in quantitative tables")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    summaries, data, paths = {}, {}, {}
    first = None
    for folder in args.evaluations:
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["status"] == "measured"
        if first is None:
            first = summary
        assert all(summary[key] == first[key] for key in ("split", "protocol", "manifest_sha256", "image_count"))
        name = summary["method"]
        assert name not in summaries
        rows = read_csv(folder / "per_image.csv")
        assert len(rows) == len({r["id"] for r in rows}) == summary["image_count"]
        summaries[name], data[name], paths[name] = summary, {r["id"]: r for r in rows}, folder
    assert first["manifest_sha256"] == file_hash(args.manifest)
    ids = sorted(next(iter(data.values())))
    assert all(set(rows) == set(ids) for rows in data.values())
    args.output.mkdir(parents=True)
    comparisons = []
    for name, summary in summaries.items():
        policy = summary.get("training_policy") or {}
        initialization = summary.get("initialization") or {}
        row = {"method": name, "parameters": summary["parameters"],
               "seed": summary.get("seed"),
               "initialization": "random" if initialization.get("type") == "random" else "pretrained" if initialization.get("path") else "none",
               "real_sr_budget_steps": 0 if name.endswith("_pretrained") or not policy else policy["max_steps"],
               "selected_step": summary["checkpoint_step"],
               "learning_rate": policy.get("learning_rate") if not name.endswith("_pretrained") else None,
               "lr_patch_size": policy.get("patch_size") if not name.endswith("_pretrained") else None,
               "batch_size": policy.get("batch_size") if not name.endswith("_pretrained") else None,
               "psnr_rgb_db": summary["psnr_rgb_db"], "ssim_rgb": summary["ssim_rgb"]}
        if "bicubic" in summaries:
            row["psnr_gain_over_bicubic_db"] = row["psnr_rgb_db"] - summaries["bicubic"]["psnr_rgb_db"]
            row["psnr_wins_over_bicubic"] = sum(float(data[name][i]["psnr_rgb_db"]) > float(data["bicubic"][i]["psnr_rgb_db"]) for i in ids)
        comparisons.append(row)
    write_csv(args.output / "comparison.csv", comparisons)
    paired = []
    for identity in ids:
        row = {"id": identity, "camera": data[next(iter(data))][identity]["camera"]}
        for name in summaries:
            for metric in ("psnr_rgb_db", "ssim_rgb"):
                row[name + "_" + metric] = float(data[name][identity][metric])
        paired.append(row)
    write_csv(args.output / "paired_scores.csv", paired)
    cameras = sorted({row["camera"] for row in paired})
    by_camera = []
    for camera in cameras:
        members = [r for r in paired if r["camera"] == camera]
        for name in summaries:
            by_camera.append({"camera": camera, "method": name, "image_count": len(members),
                **{metric: statistics.mean(r[name + "_" + metric] for r in members) for metric in ("psnr_rgb_db", "ssim_rgb")}})
    write_csv(args.output / "by_camera.csv", by_camera)
    if args.runs:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        initial = []
        names = {"base": "EDSR scratch", "imdn_scratch": "IMDN scratch",
                 "imdn": "IMDN fine-tuned", "swinir_light": "SwinIR-light fine-tuned",
                 "hat_l": "HAT-L fine-tuned", "atd_v2": "ATD v2 fine-tuned"}
        for run in args.runs:
            training, validation = read_csv(run / "train.csv"), read_csv(run / "validation.csv")
            initial.extend({"run": run.name, **r} for r in validation if int(r["step"]) == 0)
            validation = [r for r in validation if int(r["step"]) > 0]
            label = names.get(run.name, run.name)
            axes[0].plot([int(r["step"]) for r in training], [float(r["l1"]) for r in training], label=label, linewidth=1)
            axes[1].plot([int(r["step"]) for r in validation], [float(r["psnr_rgb_db"]) for r in validation], "o-", label=label, markersize=3)
        for ax in axes:
            ax.set_xlabel("Optimizer step")
            maximum = max(int(r["step"]) for run in args.runs for r in read_csv(run / "train.csv"))
            ax.set_xticks(np.linspace(0, maximum, 5))
            ax.grid(alpha=.25)
            ax.legend()
        axes[0].set_ylabel("Mean L1 over training log interval")
        axes[0].set_yscale("log")
        axes[1].set_ylabel("Validation RGB PSNR (dB), step > 0")
        fig.savefig(args.output / "training_curves.png", dpi=180)
        fig.savefig(args.output / "training_curves.pdf")
        plt.close(fig)
        if initial:
            write_csv(args.output / "initial_validation.csv", initial)
    manifest = json.loads(args.manifest.read_text())
    samples = {row["id"]: row for row in manifest["samples"]}
    display = [name for name in ("bicubic", "edsr_retrained", "imdn_finetuned", "swinir_light_finetuned") if name in paths]
    if args.display_methods:
        assert len(set(args.display_methods)) == len(args.display_methods)
        assert set(args.display_methods) <= set(paths)
        display = args.display_methods
    if args.case_ids:
        assert len(set(args.case_ids)) == len(args.case_ids) and set(args.case_ids) <= set(ids)
        selected = args.case_ids
        selection = "explicit diagnostic IDs provided with --case-ids; not a random sample"
    else:
        selected = []
        rng = random.Random(42)
        for camera in cameras:
            candidates = [i for i in ids if data[next(iter(data))][i]["camera"] == camera]
            rng.shuffle(candidates)
            selected.extend(candidates[:args.figures_per_camera])
        selection = "seed42, stratified by camera, independent of model scores"
    crops = []
    for identity in selected:
        row = samples[identity]
        hr = image(args.data_root / row["hr"])
        lr = image(args.data_root / row["lr"])
        views = [lr.repeat(2, 0).repeat(2, 1)]
        labels = ["LR (nearest display)"]
        for name in display:
            views.append(image(paths[name] / "images" / (identity + ".png")))
            labels.append(name.replace("_finetuned", ""))
        views.append(hr)
        labels.append("HR")
        assert all(v.shape == hr.shape for v in views)
        height, width = hr.shape[:2]
        side = min(128, height, width)
        center = (max(0, (width - side) // 2), max(0, (height - side) // 2))
        gray = hr.astype(np.float32).mean(2)
        candidates = [(x, y) for y in range(0, height-side+1, side) for x in range(0, width-side+1, side)]
        def texture(pos):
            x, y = pos
            patch = gray[y:y+side, x:x+side]
            return float(np.abs(np.diff(patch, axis=0)).mean() + np.abs(np.diff(patch, axis=1)).mean())
        detail = max(candidates, key=texture)
        fig, axes = plt.subplots(3, len(views), figsize=(3 * len(views), 8), squeeze=False)
        for column, (view, label) in enumerate(zip(views, labels)):
            axes[0, column].imshow(view)
            axes[0, column].set_title(label, fontsize=10)
            for r, (x, y) in enumerate((center, detail), 1):
                axes[r, column].imshow(view[y:y+side, x:x+side], interpolation="nearest")
        for ax in axes.flat:
            ax.axis("off")
        fig.suptitle(identity + " | center crop and HR-selected texture crop", fontsize=10)
        fig.tight_layout()
        filename = identity.replace("/", "__") + ".png"
        fig.savefig(args.output / filename, dpi=160)
        plt.close(fig)
        crops.append({"id": identity, "figure": filename, "hr_crop_size": side,
                      "hr_center_xy": center, "hr_texture_xy": detail})
    write_json(args.output / "report.json", {"split": first["split"],
        "manifest_sha256": first["manifest_sha256"], "protocol": first["protocol"],
        "comparison": comparisons, "evaluation_sources": {k: str(v.resolve()) for k, v in paths.items()},
        "figure_selection": selection + "; texture crop maximizes HR gradient on a fixed grid",
        "curve_display": "Training loss uses a logarithmic axis. Step-zero validation is in initial_validation.csv and the raw run CSVs; the validation curve shows optimizer steps > 0.",
        "crops": crops, "note": "PNG files are for display; all reported metrics come from float predictions before image quantization. Single training seed; no multi-seed uncertainty claim."})
    print(comparisons)


if __name__ == "__main__":
    main()
