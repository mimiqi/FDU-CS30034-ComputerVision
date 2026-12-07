"""Strict manifest loading and deterministic paired image crops."""
from __future__ import annotations

import json
import random
from collections import OrderedDict
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .utils import file_hash


def safe_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Manifest path escapes data root: {relative}")
    return path


def read_rgb(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Expected 8-bit RGB, found {image.mode}: {path}")
        array = np.array(image, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def validate_manifest(manifest: dict) -> None:
    if manifest.get("format_version") != 1 or manifest.get("scale") != 2:
        raise ValueError("Expected a version-1 x2 manifest")
    samples = manifest["samples"]
    ids, paths = set(), set()
    groups = {split: set() for split in ("train", "val", "test")}
    counts = {split: 0 for split in groups}
    for row in samples:
        split = row["split"]
        if split not in groups:
            raise ValueError(f"Unknown split: {split}")
        official = row["official_split"]
        if official not in {"train", "test"} or (official == "test") != (split == "test"):
            raise ValueError("Official Test images must stay in test; Train images belong to train or val")
        for key in ("id", "lr", "hr"):
            relative = PurePosixPath(row[key])
            if relative.is_absolute() or ".." in relative.parts or "\\" in row[key] or ":" in row[key]:
                raise ValueError(f"Expected a safe relative POSIX path: {row[key]}")
        if not row["group"]:
            raise ValueError("Scene group cannot be empty")
        if row["id"] in ids:
            raise ValueError(f"Duplicate sample id: {row['id']}")
        ids.add(row["id"])
        for kind in ("lr", "hr"):
            if row[kind] in paths:
                raise ValueError(f"Image appears in multiple pairs: {row[kind]}")
            paths.add(row[kind])
            if not isinstance(row[kind + "_sha256"], str) or len(row[kind + "_sha256"]) != 64:
                raise ValueError("Missing SHA-256 fingerprint")
        if row["hr_size"] != [2 * value for value in row["lr_size"]]:
            raise ValueError(f"Not a genuine x2 pair: {row['id']}")
        groups[split].add(row["group"])
        counts[split] += 1
    if any(count == 0 for count in counts.values()):
        raise ValueError(f"Every split must be nonempty: {counts}")
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = groups[left] & groups[right]
        if overlap:
            raise ValueError(f"Scene groups overlap between {left} and {right}: {sorted(overlap)[:5]}")
    # Detect byte-identical HR references even if paths or group labels differ.
    hashes = {}
    for row in samples:
        key = row["hr_sha256"]
        if key in hashes and hashes[key] != row["group"]:
            raise ValueError(f"Duplicate HR content assigned to different scene groups: {row['id']}")
        hashes[key] = row["group"]


class PairedImages(Dataset):
    def __init__(self, manifest_path, split, data_root=None, verify_hashes=True, cache_images=0):
        if not isinstance(cache_images, int) or cache_images < 0:
            raise ValueError("cache_images must be a nonnegative integer")
        self.cache_images, self._cache = cache_images, OrderedDict()
        manifest_path = Path(manifest_path).resolve()
        self.manifest_sha256 = file_hash(manifest_path)
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_manifest(self.manifest)
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split}")
        self.root = Path(data_root or self.manifest["data_root"]).resolve()
        self.samples = [row for row in self.manifest["samples"] if row["split"] == split]
        for row in self.samples:
            for kind in ("lr", "hr"):
                path = safe_path(self.root, row[kind])
                if not path.is_file():
                    raise FileNotFoundError(path)
                if verify_hashes and file_hash(path) != row[kind + "_sha256"]:
                    raise ValueError(f"Image changed since manifest preparation: {path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        row = self.samples[index]
        lr = read_rgb(safe_path(self.root, row["lr"]))
        hr = read_rgb(safe_path(self.root, row["hr"]))
        if list(lr.shape[-2:][::-1]) != row["lr_size"] or list(hr.shape[-2:][::-1]) != row["hr_size"]:
            raise ValueError(f"Image dimensions changed: {row['id']}")
        if hr.shape[-2:] != (2 * lr.shape[-2], 2 * lr.shape[-1]):
            raise ValueError(f"LR/HR dimensions do not match x2: {row['id']}")
        result = lr, hr, row["id"]
        if self.cache_images:
            self._cache[index] = result
            if len(self._cache) > self.cache_images:
                self._cache.popitem(last=False)
        return result


class TrainingPatches(Dataset):
    """Each sample index deterministically chooses a pair, crop and augmentation.

    Resume uses the same sample indices, independently of worker scheduling.
    Sampling is with replacement; a training 'step' is the reporting unit.
    """
    def __init__(self, pairs, patch_size, sample_count, seed):
        self.pairs, self.patch_size = pairs, patch_size
        self.sample_count, self.seed = sample_count, seed
        for row in pairs.samples:
            if min(row["lr_size"]) < patch_size:
                raise ValueError(f"LR image smaller than patch size: {row['id']}")

    def __len__(self):
        return self.sample_count

    def __getitem__(self, index):
        rng = random.Random(self.seed * 1000000007 + index)
        lr, hr, _ = self.pairs[rng.randrange(len(self.pairs))]
        patch = self.patch_size
        top = rng.randrange(lr.shape[-2] - patch + 1)
        left = rng.randrange(lr.shape[-1] - patch + 1)
        lr = lr[:, top:top + patch, left:left + patch]
        hr = hr[:, 2 * top:2 * (top + patch), 2 * left:2 * (left + patch)]
        if rng.random() < 0.5:
            lr, hr = lr.flip(-1), hr.flip(-1)
        turns = rng.randrange(4)
        return torch.rot90(lr, turns, (-2, -1)).contiguous(), torch.rot90(hr, turns, (-2, -1)).contiguous()

