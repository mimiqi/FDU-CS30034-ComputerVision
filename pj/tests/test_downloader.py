"""Interrupted HTTP bodies must resume at the correct byte, never duplicate data."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import fetch_realsr


class RangeDownload(unittest.TestCase):
    def test_partial_body_is_preserved_and_resumed(self):
        calls = []
        def run(command, **kwargs):
            value = command[command.index("--range") + 1]
            calls.append(value)
            body = Path(command[command.index("--output") + 1])
            headers = Path(command[command.index("--dump-header") + 1])
            headers.write_text(f"HTTP/1.1 206 Partial Content\nContent-Range: bytes {value}/10\n")
            body.write_bytes(b"abc" if len(calls) == 1 else b"defghij")
            return subprocess.CompletedProcess(command, 18 if len(calls) == 1 else 0, "206", "interrupted")
        with tempfile.TemporaryDirectory() as directory, patch.object(fetch_realsr, "SIZE", 10), patch.object(fetch_realsr.subprocess, "run", run):
            result = fetch_realsr.fetch_part(Path(directory), 0, 10)
            self.assertEqual(result.read_bytes(), b"abcdefghij")
            self.assertEqual(calls, ["0-9", "3-9"])

    def test_wrong_content_range_cannot_be_promoted(self):
        def run(command, **kwargs):
            Path(command[command.index("--output") + 1]).write_bytes(b"abcdefghij")
            Path(command[command.index("--dump-header") + 1]).write_text("Content-Range: bytes 20-29/30\n")
            return subprocess.CompletedProcess(command, 0, "206", "")
        with tempfile.TemporaryDirectory() as directory, patch.object(fetch_realsr, "SIZE", 10), patch.object(fetch_realsr.subprocess, "run", run), patch.object(fetch_realsr.time, "sleep"):
            with self.assertRaises(ValueError):
                fetch_realsr.fetch_part(Path(directory), 0, 10)
            self.assertFalse((Path(directory) / "000000000000.bin").exists())


if __name__ == "__main__":
    unittest.main()
