"""Verify measured backbone runs and publish small, reviewable research records."""
import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sr.utils import file_hash, write_json


RUNS = {
    "edsr_retrained": "base",
    "imdn_scratch": "imdn_scratch",
    "imdn_finetuned": "imdn",
    "swinir_light_finetuned": "swinir_light",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def checked_summary(folder, split, manifest, manifest_hash):
    summary = json.loads((folder / "summary.json").read_text())
    rows = read_csv(folder / "per_image.csv")
    expected = {r["id"] for r in manifest["samples"] if r["split"] == split}
    assert summary["status"] == "measured" and summary["split"] == split
    assert summary["manifest_sha256"] == manifest_hash
    assert len(rows) == len({r["id"] for r in rows}) == len(expected) == summary["image_count"]
    assert {r["id"] for r in rows} == expected
    for key in ("psnr_rgb_db", "ssim_rgb"):
        numbers = [float(r[key]) for r in rows]
        assert all(math.isfinite(v) for v in numbers)
        assert math.isclose(statistics.mean(numbers), summary[key], abs_tol=1e-9, rel_tol=0)
    assert sum(1 for _ in (folder / "images").rglob("*.png")) == len(expected)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--cpu-results", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    exp, cpu = args.experiment.resolve(), args.cpu_results.resolve()
    manifest_path = exp / "manifests/realsr_v3_x2_seed42.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_hash = file_hash(manifest_path)
    sources = {}
    records = {}
    reference_protocol = None
    for split in ("val", "test"):
        sources[split] = {"bicubic": cpu / "evaluations" / ("bicubic_val" if split == "val" else "bicubic")}
        sources[split].update({method: exp / "evaluations" / split / method for method in RUNS})
        sources[split].update({name + "_pretrained": exp / "evaluations" / split / (name + "_pretrained")
                               for name in ("imdn", "swinir_light")})
        records[split] = {}
        for method, folder in sources[split].items():
            summary = checked_summary(folder, split, manifest, manifest_hash)
            assert summary["method"] == method
            if reference_protocol is None:
                reference_protocol = summary["protocol"]
            assert summary["protocol"] == reference_protocol
            records[split][method] = summary
    source_hashes = set()
    policy = None
    for method, run_name in RUNS.items():
        run = exp / "runs" / run_name
        status = json.loads((exp / "status" / (run_name + ".json")).read_text())
        assert status["status"] == "phase_complete" and status["stop_after"] == 20000
        training, validation = read_csv(run / "train.csv"), read_csv(run / "validation.csv")
        assert [int(r["step"]) for r in training] == list(range(100, 20001, 100))
        assert [int(r["step"]) for r in validation] == list(range(0, 20001, 1000))
        best = max(validation, key=lambda r: float(r["psnr_rgb_db"]))
        for split in ("val", "test"):
            s = records[split][method]
            assert s["checkpoint_step"] == int(best["step"])
            assert s["checkpoint_sha256"] == file_hash(run / "checkpoints/best.pt")
            source_hashes.add(s["training_source_sha256"])
            assert s["environment"]["source_sha256"] == s["training_source_sha256"]
            assert s["environment"]["precision"] == {"dtype": "float32", "autocast": False,
                "cudnn_allow_tf32": False, "matmul_allow_tf32": False, "deterministic": True}
            if policy is None:
                policy = s["training_policy"]
            assert s["training_policy"] == policy
        for metric in ("psnr_rgb_db", "ssim_rgb"):
            assert math.isclose(records["val"][method][metric], float(best[metric]), abs_tol=1e-9, rel_tol=0)
        if run_name in ("imdn", "swinir_light"):
            for split in ("val", "test"):
                s = records[split][run_name + "_pretrained"]
                assert s["checkpoint_step"] == 0
                assert s["checkpoint_sha256"] == file_hash(run / "checkpoints/initial.pt")
            for metric in ("psnr_rgb_db", "ssim_rgb"):
                assert math.isclose(records["val"][run_name + "_pretrained"][metric], float(validation[0][metric]), abs_tol=1e-9, rel_tol=0)
    assert len(source_hashes) == 1
    benchmark = json.loads((exp / "fixed256_inference.json").read_text())
    assert benchmark["input_shape"] == [1, 3, 256, 256]
    assert benchmark["repeats"] == 30 and benchmark["warmup"] == 5
    for row in benchmark["rows"]:
        method = "edsr_retrained" if row["method"] == "base" else row["method"] + "_finetuned"
        assert row["checkpoint_sha256"] == records["test"][method]["checkpoint_sha256"]
    for variant in ("imdn", "swinir_light"):
        proof = json.loads((cpu / ("single_image_" + variant + ".json")).read_text())
        assert proof["status"] == "verified" and proof["png_equals_evaluation"]
        assert proof["method"] == variant + "_finetuned" and Path(proof["output"]).is_file()
    args.output.mkdir(parents=True)
    shutil.copy2(manifest_path, args.output / "manifest.json")
    for name in ("experiment_plan.json", "data_audit.json", "implementation_provenance.json",
                 "implementation_pre_results.patch", "validation_observations.json",
                 "validation_backbone_analysis.json",
                 "pair_alignment.png", "alignment_samples.json"):
        shutil.copy2(cpu / name, args.output / name)
    shutil.copy2(cpu.parent / "pretrained/verified_weights.json", args.output / "verified_weights.json")
    workspace = Path(__file__).resolve().parents[3]
    shutil.copy2(workspace / "logs/zhongym2024/realsr_contracts_20261202.log", args.output / "contract_tests.log")
    shutil.copy2(exp / "fixed256_inference.json", args.output / "fixed256_inference.json")
    for variant in ("imdn", "swinir_light"):
        name = "single_image_" + variant + ".json"
        shutil.copy2(cpu / name, args.output / name)
    reporting_sources = {}
    destination = args.output / "reporting_source"
    destination.mkdir()
    for name in ("report_backbones.py", "benchmark_inference.py", "package_backbones.py"):
        source = Path(__file__).with_name(name)
        shutil.copy2(source, destination / name)
        reporting_sources[name] = file_hash(source)
    for run_name in RUNS.values():
        destination = args.output / "runs" / run_name
        destination.mkdir(parents=True)
        run = exp / "runs" / run_name
        for name in ("config.json", "environment.json", "resume_environment.json", "train.csv", "validation.csv"):
            if (run / name).exists():
                shutil.copy2(run / name, destination / name)
        shutil.copy2(exp / "status" / (run_name + ".json"), destination / "status.json")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    for split in ("val", "test"):
        for method, folder in sources[split].items():
            destination = args.output / split / method
            destination.mkdir(parents=True)
            for name in ("summary.json", "per_image.csv"):
                shutil.copy2(folder / name, destination / name)
        command = [sys.executable, "-B", str(Path(__file__).with_name("report_backbones.py")),
            "--evaluations", *map(str, sources[split].values()), "--manifest", str(manifest_path),
            "--data-root", str(args.data_root), "--runs", *[str(exp / "runs" / name) for name in RUNS.values()],
            "--output", str(args.output / (split + "_report"))]
        subprocess.run(command, env=env, check=True, timeout=1800)
    imdn_rows = read_csv(sources["val"]["imdn_finetuned"] / "per_image.csv")
    bicubic_rows = {r["id"]: r for r in read_csv(sources["val"]["bicubic"] / "per_image.csv")}
    cases = {
        "lowest_imdn_validation_psnr": min(imdn_rows, key=lambda r: float(r["psnr_rgb_db"]))["id"],
        "lowest_imdn_validation_ssim": min(imdn_rows, key=lambda r: float(r["ssim_rgb"]))["id"],
        "lowest_imdn_validation_gain_over_bicubic": min(imdn_rows, key=lambda r:
            float(r["psnr_rgb_db"]) - float(bicubic_rows[r["id"]]["psnr_rgb_db"]))["id"],
    }
    diagnostics = args.output / "validation_diagnostics"
    command = [sys.executable, "-B", str(Path(__file__).with_name("report_backbones.py")),
        "--evaluations", *map(str, sources["val"].values()), "--manifest", str(manifest_path),
        "--data-root", str(args.data_root), "--case-ids", *dict.fromkeys(cases.values()),
        "--output", str(diagnostics)]
    subprocess.run(command, env=env, check=True, timeout=1800)
    write_json(diagnostics / "selection.json", {"criteria": cases,
        "note": "Selected using IMDN validation performance for diagnosis; random examples and full-population averages are reported separately."})
    write_json(args.output / "verification.json", {"status": "verified", "manifest_sha256": manifest_hash,
        "source_sha256": next(iter(source_hashes)), "images": {"train": 365, "val": 41, "test": 100},
        "checks": ["exact split IDs and PNG counts", "recomputed CSV means", "validation-only checkpoint selection",
            "checkpoint file SHA-256", "common training and metric policy", "FP32/TF32-off settings", "all 20,000 steps logged",
            "both independent single-image CLI outputs equal evaluated PNGs"],
        "raw_experiment": str(exp), "cpu_results": str(cpu),
        "reporting_source_sha256": reporting_sources,
        "checkpoint_files": {method: str(exp / "runs" / name / "checkpoints/best.pt") for method, name in RUNS.items()},
        "limitations": "Single seed, 20k optimizer steps. Pretrained and random starts are identified separately; no claim of converged architecture ceilings."})
    print("Verified and published:", args.output.resolve())


if __name__ == "__main__":
    main()
