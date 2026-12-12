"""Fetch only the reported ChessReD2K images from the 4TU archive (requires curl)."""

import argparse
import csv
import hashlib
import json
import subprocess
import zlib
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZipFile

ROOT = "https://data.4tu.nl/file/99b5c721-280b-450b-b058-b2900b69a90f/"
ARCHIVE = ROOT + "410e41c7-dde5-413f-8722-3e112363a1a2"
LABELS = ROOT + "3cae6364-daca-4967-b426-1e4b68cdb64c"
# 4TU's 2023 release. Fail closed if the archive or labels change.
ARCHIVE_SIZE = 4680150747
LABELS_MD5 = "d34bca5ad46ec7a8df96a1d3c36784f3"


def fetch(url: str, start: int, end: int) -> bytes:
    """Read [start, end) and prevent accidental downloads of the full archive."""
    data = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-filesize",
            str(end - start),
            "--range",
            f"{start}-{end - 1}",
            url,
        ]
    )
    if len(data) != end - start:
        raise OSError("Unexpected download size. Check 4TU byte-range support.")
    return data


def download(folder: Path, names: set[str]) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    labels = folder / "annotations.json"
    raw = labels.read_bytes() if labels.exists() else fetch(LABELS, 0, 22204010)
    if hashlib.md5(raw, usedforsecurity=False).hexdigest() != LABELS_MD5:
        raise ValueError("Unexpected annotations.json checksum")
    if not labels.exists():
        labels.write_bytes(raw)
    entries = {r["file_name"]: r["path"] for r in json.loads(raw)["images"]}
    # Sparse temporary file lets zipfile parse ZIP64 offsets and check each CRC.
    with TemporaryFile() as tmp:
        start = ARCHIVE_SIZE - 500000
        tmp.seek(start)
        tmp.write(fetch(ARCHIVE, start, ARCHIVE_SIZE))
        with ZipFile(tmp) as archive:
            for name in sorted(names):
                if Path(name).name != name or name not in entries:
                    raise ValueError(f"Unexpected image name {name}")
                info = archive.getinfo(entries[name])
                path = folder / name
                if path.exists():
                    if zlib.crc32(path.read_bytes()) != info.CRC:
                        raise ValueError(f"Checksum mismatch for {path}")
                    continue
                start = info.header_offset
                # Include the local header and extra fields before the compressed data.
                end = min(start + info.compress_size + 1024, ARCHIVE_SIZE)
                tmp.seek(start)
                tmp.write(fetch(ARCHIVE, start, end))
                tmp.flush()
                path.write_bytes(archive.read(info))
                print(f"Verified {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort", choices=["baseline", "fresh", "validation", "all"], default="fresh"
    )
    args = parser.parse_args()
    with (Path(__file__).parent / "reports/phase3.csv").open() as f:
        names = {
            r["image"] for r in csv.DictReader(f) if args.cohort in ("all", r["cohort"])
        }
    download(Path("data/chessred2k"), names)
