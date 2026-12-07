"""Download the author's RealSR V3 archive in resumable, checked HTTP ranges."""

import argparse
import gzip
import hashlib
import os
import shutil
import subprocess
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath


URL = "https://drive.usercontent.google.com/download?id=17ZMjo-zwFouxnm_aFM6CUHBwgRrLZqIM&export=download&confirm=t"
SIZE = 3955657064
CHUNK = 2 * 1024 * 1024
WORKERS = 12


def fetch_part(directory: Path, start: int, chunk: int = CHUNK, cancel=None) -> Path:
    end = min(start + chunk, SIZE) - 1
    path = directory / f"{start:012d}.bin"
    if path.is_file() and path.stat().st_size == end - start + 1:
        return path
    prefix = path.with_suffix(".verified.part")
    temporary = path.with_suffix(".request.part")
    headers = path.with_suffix(".headers")
    # Older attempts requested this whole range; a TLS-verified response prefix
    # is usable even when the HTTP body was interrupted before its final byte.
    legacy = path.with_suffix(".part")
    if not prefix.exists() and legacy.is_file() and headers.is_file():
        ranges = [line.split(":", 1)[1].strip() for line in headers.read_text().splitlines()
                  if line.lower().startswith("content-range:")]
        if ranges and ranges[-1] == f"bytes {start}-{end}/{SIZE}" and legacy.stat().st_size <= end-start+1:
            legacy.replace(prefix)
    received = prefix.stat().st_size if prefix.exists() else 0
    if received > end - start + 1:
        raise ValueError(f"Partial file exceeds its HTTP range: {prefix}")
    failures = 0
    while start + received <= end:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Download cancelled")
        cursor = start + received
        request_end = min(end, cursor + 2 * 1024 * 1024 - 1)
        count = request_end - cursor + 1
        temporary.unlink(missing_ok=True)
        headers.unlink(missing_ok=True)
        try:
            result = subprocess.run(
                [shutil.which("curl.exe" if os.name == "nt" else "curl") or "curl", "--http1.1", "--silent", "--show-error", "--fail", "--location",
                 "--connect-timeout", "12", "--max-time", "120", "--range", f"{cursor}-{request_end}",
                 "--max-filesize", str(count), "--output", str(temporary),
                 "--dump-header", str(headers), "--write-out", "%{http_code}", URL],
                capture_output=True, text=True,
                **({"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}),
            )
            ranges = [line.split(":", 1)[1].strip() for line in headers.read_text().splitlines()
                      if line.lower().startswith("content-range:")] if headers.exists() else []
            length = temporary.stat().st_size if temporary.exists() else 0
            if result.stdout.strip() != "206" or not ranges or ranges[-1] != f"bytes {cursor}-{request_end}/{SIZE}" or not 0 < length <= count:
                raise ValueError(f"Range {start}-{end} failed: {result.stderr.strip() or result.stdout.strip()}")
            with prefix.open("ab") as handle:
                handle.write(temporary.read_bytes())
            received += length
            failures = 0
            if result.returncode or length != count:
                print(f"Preserved range {start} prefix: {received}/{end-start+1} bytes", flush=True)
        except (OSError, ValueError) as error:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("Download cancelled") from error
            failures += 1
            if failures == 8:
                raise
            print(f"Retry range {start}-{end}: {str(error)[:180]}", flush=True)
            time.sleep(min(2 ** (failures-1), 15))
    prefix.replace(path)
    temporary.unlink(missing_ok=True)
    return path


def download(directory: Path, chunk: int = CHUNK, workers: int = WORKERS) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "RealSR(V3).tar.gz"
    if archive.exists():
        with archive.open("rb") as handle:
            valid_header = handle.read(2) == b"\x1f\x8b"
        if archive.stat().st_size != SIZE or not valid_header:
            raise ValueError(f"Existing archive failed length or header check: {archive}")
        print(f"Archive already present: {archive}", flush=True)
        return archive
    parts = directory / f"download_parts_{chunk}b"
    parts.mkdir(exist_ok=True)
    starts = range(0, SIZE, chunk)
    pool = ThreadPoolExecutor(max_workers=workers)
    cancel = threading.Event()
    try:
        futures = [pool.submit(fetch_part, parts, start, chunk, cancel) for start in starts]
        for count, future in enumerate(as_completed(futures), 1):
            future.result()
            if count == 1 or count % 12 == 0 or count == len(futures):
                print(f"Verified ranges: {count}/{len(futures)} ({count / len(futures):.1%})", flush=True)
    except BaseException:
        cancel.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    digest = hashlib.sha256()
    partial = directory / "RealSR(V3).assembled.part"
    with partial.open("wb") as handle:
        for start in starts:
            with (parts / f"{start:012d}.bin").open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    handle.write(block)
                    digest.update(block)
    with partial.open("rb") as handle:
        valid_header = handle.read(2) == b"\x1f\x8b"
    if partial.stat().st_size != SIZE or not valid_header:
        raise ValueError("Assembled archive failed length or gzip header check")
    partial.rename(archive)
    (directory / "RealSR_V3.sha256").write_text(f"{digest.hexdigest()}  {archive.name}\n", encoding="utf-8")
    print(f"Archive ready: {archive}", flush=True)
    return archive


def extract_x2(archive: Path, destination: Path) -> None:
    if destination.is_dir():
        print(f"Extracted dataset already present: {destination}", flush=True)
        return
    staging = destination.with_name(f"{destination.name}.extracting-{time.time_ns()}")
    staging.mkdir()
    counts = {split: {camera: 0 for camera in ("canon", "nikon")} for split in ("train", "test")}
    with gzip.open(archive, "rb") as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if not member.isfile() or path.suffix.lower() != ".png" or path.parent.name.lower() not in {"x2", "2"}:
                    continue
                parents = {part.lower() for part in path.parts[:-1]}
                splits = parents & counts.keys()
                cameras = parents & {"canon", "nikon"}
                if len(splits) != 1 or len(cameras) != 1:
                    continue
                tar.extract(member, path=staging, filter="data")
                counts[splits.pop()][cameras.pop()] += 1
        # Reach gzip EOF so Python checks the archive's CRC and uncompressed length.
        while stream.read(1024 * 1024):
            pass
    if not all(all(cameras.values()) for cameras in counts.values()):
        raise ValueError(f"Missing expected train or test images: {counts}")
    staging.rename(destination)
    print(f"Extracted x2 PNG files: {counts}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--chunk-mib", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_mib < 1:
        parser.error("workers and chunk-mib must be positive")
    directory = args.directory.resolve()
    archive = download(directory, args.chunk_mib * 1024 * 1024, args.workers)
    extract_x2(archive, directory / "RealSR_V3_x2")


if __name__ == "__main__":
    main()
