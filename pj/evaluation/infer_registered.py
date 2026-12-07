#!/usr/bin/env python3
"""Infer with a registered checkpoint and its exact source version from Git."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

PJ = Path(__file__).resolve().parents[1]
REGISTRY = PJ / "evaluation/reported/realsr_v3_x2_handoff_20261207/metadata/run_registry.json"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hash(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def source_hash(root, packages):
    if len(packages) == 1:
        return tree_hash(root / packages[0])
    digest = hashlib.sha256()
    for name in packages:
        digest.update(name.encode())
        digest.update(tree_hash(root / name).encode())
    return digest.hexdigest()


@contextmanager
def exact_source(version):
    packages = version["packages"]
    if source_hash(PJ, packages) == version["sha256"]:
        yield PJ
        return
    ref = version["git_ref"]
    if not ref.startswith("realsr-source-"):
        raise ValueError("Unexpected source reference")
    archived = subprocess.run(
        ["git", "archive", "--format=tar", ref, "--", *["pj/" + name for name in packages]],
        cwd=PJ.parent, check=True, capture_output=True,
    ).stdout
    with tempfile.TemporaryDirectory(prefix="realsr-source-") as directory:
        root = Path(directory)
        with tarfile.open(fileobj=io.BytesIO(archived), mode="r:") as archive:
            for member in archive.getmembers():
                path = Path(member.name)
                if not member.isfile() or path.suffix != ".py":
                    continue
                if path.is_absolute() or ".." in path.parts or len(path.parts) < 3:
                    raise ValueError("Unexpected archive path")
                if path.parts[0] != "pj" or path.parts[1] not in packages:
                    raise ValueError("Unexpected package in archive")
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream:
                    target.write_bytes(stream.read())
        source = root / "pj"
        if source_hash(source, packages) != version["sha256"]:
            raise ValueError("Archived source fingerprint mismatch")
        yield source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List the registered runs without loading weights")
    parser.add_argument("--run", help="A run_name from the registry")
    parser.add_argument("--checkpoint", type=Path, help="Override the original HPC path after obtaining the weights")
    parser.add_argument("--input", type=Path, help="RGB LR image")
    parser.add_argument("--output", type=Path, help="New output PNG")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Fixed 16x16 CPU interface check; no benchmark")
    args = parser.parse_args()
    rows = json.loads(REGISTRY.read_text())
    if args.list:
        for row in rows:
            print(row["run_name"], row["snapshot"], row["selected_step"], row["checkpoint_sha256"])
        return
    row = next((row for row in rows if row["run_name"] == args.run), None)
    if row is None:
        parser.error("Choose --run from --list")
    checkpoint = args.checkpoint or Path(row["checkpoint"])
    if file_hash(checkpoint) != row["checkpoint_sha256"]:
        raise ValueError("Checkpoint fingerprint mismatch")
    if args.device == "cuda" and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        parser.error("Set CUDA_VISIBLE_DEVICES to an allocated idle GPU")
    if args.smoke and args.device != "cpu":
        parser.error("The smoke check is CPU-only")
    versions = json.loads((PJ / "reproduction/source_versions.json").read_text())["versions"]
    version = versions[row["snapshot"]]
    if version["sha256"] != row["source_sha256"]:
        raise ValueError("Source registry mismatch")
    with exact_source(version) as source:
        sys.path.insert(0, str(source))
        import numpy as np
        from PIL import Image
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(0)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["step"] != row["selected_step"] or state["manifest_sha256"] != row["manifest_sha256"]:
            raise ValueError("Checkpoint provenance mismatch")
        if row["model_factory"] == "lineage":
            from sr_lineage.models import build
        elif row["model_factory"] == "refine":
            from sr_refine.models import build
        else:
            from sr.model import build_model as build
        model = build(state["config"]["model"], state["variant"])
        model.load_state_dict(state["model"], strict=True)
        if sum(p.numel() for p in model.parameters() if p.requires_grad) != row["parameters"]:
            raise ValueError("Model parameter count mismatch")
        model = model.eval().to(args.device)
        if args.smoke:
            lr = torch.rand(1, 3, 16, 16)
        else:
            if args.input is None or args.output is None:
                parser.error("Inference requires --input and --output")
            if args.output.exists() or args.output.suffix.lower() != ".png":
                parser.error("Choose a new output PNG")
            with Image.open(args.input) as image:
                if image.mode != "RGB":
                    parser.error("Input must be RGB")
                lr = torch.from_numpy(np.asarray(image, dtype=np.float32).copy() / 255).permute(2, 0, 1)[None]
        with torch.inference_mode():
            sr = model(lr.to(args.device))
        if sr.shape != (1, 3, 2 * lr.shape[2], 2 * lr.shape[3]) or not torch.isfinite(sr).all():
            raise ValueError("Invalid RGB x2 prediction")
        if not args.smoke:
            array = sr[0].clamp(0, 1).mul(255).round().byte().cpu().permute(1, 2, 0).numpy()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(array).save(args.output)
        print(json.dumps({"run": args.run, "status": "passed", "output_shape": list(sr.shape),
                          "source_ref": version["git_ref"], "source_sha256": version["sha256"],
                          "mode": "CPU 16x16 smoke" if args.smoke else "RGB x2 inference"}))


if __name__ == "__main__":
    main()
