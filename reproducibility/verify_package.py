import argparse
import csv
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Verify file lengths and SHA-256 checksums.")
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    root = parser.parse_args().root.resolve()
    count = 0
    failures = []
    with (root / "FILE_MANIFEST.csv").open(encoding="utf-8-sig", newline="") as manifest:
        for row in csv.DictReader(manifest):
            count += 1
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                failures.append(f"Missing or invalid path {row['path']}")
                continue
            if path.stat().st_size != int(row["bytes"]):
                failures.append(f"Unexpected size {row['path']}")
                continue
            with path.open("rb") as file:
                checksum = hashlib.file_digest(file, "sha256").hexdigest()
            if checksum != row["sha256"]:
                failures.append(f"Unexpected SHA-256 {row['path']}")
    for failure in failures:
        print(failure)
    print(f"{count - len(failures)}/{count} files verified")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
