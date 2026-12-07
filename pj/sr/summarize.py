"""Combine measured evaluation records and seed variation into a CSV."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .utils import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", nargs="+", type=Path, required=True, help="Directories containing summary.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for combined results")
    parser.add_argument("--cross-architecture", action="store_true",
                        help="Allow different model configurations; data, metric and training policies must still match")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    results = [json.loads((path / "summary.json").read_text(encoding="utf-8")) for path in args.evaluations]
    first = results[0]
    for result in results:
        if result.get("status") != "measured":
            raise ValueError("Only measured evaluation results may be aggregated")
        for key in ("manifest_sha256", "split", "protocol", "image_count"):
            if result[key] != first[key]:
                raise ValueError(f"Cannot compare mismatched {key}")
    learned = [result for result in results if result["method"] != "bicubic"]
    if learned:
        for result in learned:
            for key in ("training_policy", "model_config", "training_source_sha256"):
                if key == "model_config" and args.cross_architecture:
                    continue
                if result[key] != learned[0][key]:
                    raise ValueError(f"Learned models differ in {key}; use separate summaries")
    groups, identities = defaultdict(list), set()
    for result in results:
        identity = (result["method"], result["seed"])
        if identity in identities:
            raise ValueError(f"Duplicate method/seed, not independent evidence: {identity}")
        identities.add(identity)
        groups[result["method"]].append(result)
    timing_comparable = all(
        result["environment"] == first["environment"] and result["timing"] == first["timing"]
        for result in results)
    rows = []
    for method, members in sorted(groups.items()):
        row = {"method": method, "runs": len(members), "seeds": ",".join(str(r["seed"]) for r in members),
               "parameters": members[0]["parameters"]}
        if any(r["parameters"] != row["parameters"] for r in members):
            raise ValueError(f"Parameter count changed within method {method}")
        for metric in ("psnr_rgb_db", "ssim_rgb"):
            values = [float(r[metric]) for r in members]
            row[metric + "_mean"] = statistics.mean(values)
            row[metric + "_sample_std"] = (statistics.stdev(values)
                if len(values) > 1 and all(math.isfinite(v) for v in values) else None)
        row["mean_forward_ms"] = statistics.mean(r["mean_forward_ms"] for r in members) if timing_comparable else None
        rows.append(row)
    args.output.mkdir(parents=True)
    with (args.output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / "comparison.json", {
        "rows": rows, "manifest_sha256": first["manifest_sha256"], "split": first["split"],
        "protocol": first["protocol"], "timing_comparable": timing_comparable,
        "cross_architecture": args.cross_architecture,
        "sources": [str(path.resolve()) for path in args.evaluations],
        "note": "A blank std means fewer than two independent seeds or a non-finite PSNR; it does not mean zero variability.",
    })


if __name__ == "__main__":
    main()

