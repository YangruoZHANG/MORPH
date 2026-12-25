"""Verify the frozen Table 6 input bundle against its SHA-256 manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "INPUT_SHA256.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors = []
    for record in records:
        path = ROOT / Path(record["path"])
        if not path.is_file():
            errors.append(f"missing: {record['path']}")
            continue
        if path.stat().st_size != record["bytes"]:
            errors.append(f"size mismatch: {record['path']}")
        elif sha256(path) != record["sha256"]:
            errors.append(f"SHA-256 mismatch: {record['path']}")
    if errors:
        print("Input verification failed:")
        print("\n".join(errors))
        return 1
    print(f"Verified {len(records)} frozen benchmark files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
