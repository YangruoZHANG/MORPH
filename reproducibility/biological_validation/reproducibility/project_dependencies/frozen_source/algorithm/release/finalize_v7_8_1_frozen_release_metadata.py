from __future__ import annotations

import hashlib
import shutil
import stat
from pathlib import Path

import pandas as pd


RELEASE_NAME = "v7_8_1_exact_mapping_generic_relation_layer_FROZEN"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_writable(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IWRITE | stat.S_IREAD)


def set_read_only(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IREAD)


def write_manifest(release: Path) -> None:
    files = sorted(
        [
            path
            for path in release.rglob("*")
            if path.is_file() and path.name != "FROZEN_MANIFEST_SHA256.csv"
        ],
        key=lambda path: str(path.relative_to(release)).lower(),
    )
    pd.DataFrame(
        [
            {
                "relative_path": str(path.relative_to(release)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in files
        ]
    ).to_csv(release / "FROZEN_MANIFEST_SHA256.csv", index=False)


def validate_manifest(release: Path) -> None:
    manifest = pd.read_csv(release / "FROZEN_MANIFEST_SHA256.csv")
    for row in manifest.itertuples(index=False):
        path = release / row.relative_path
        if (
            not path.exists()
            or path.stat().st_size != int(row.bytes)
            or sha256(path) != row.sha256
        ):
            raise RuntimeError(f"Manifest mismatch: {row.relative_path}")


def normalize(release: Path, project: Path) -> None:
    supported_path = release / "FINAL_SUPPORTED_RELATION_EDGES.csv"
    supported = pd.read_csv(supported_path)
    supported["candidate_not_frozen"] = False
    if "release_status" not in supported.columns:
        supported.insert(0, "release_status", "FROZEN_SUPPORTED_GENERIC_RELATION")
    else:
        supported["release_status"] = "FROZEN_SUPPORTED_GENERIC_RELATION"
    supported.to_csv(supported_path, index=False)

    latent_path = release / "FINAL_LATENT_OR_REDUNDANT_RELATIONS.csv"
    latent = pd.read_csv(latent_path)
    if "candidate_not_frozen" in latent.columns:
        latent = latent.rename(
            columns={"candidate_not_frozen": "source_candidate_not_frozen"}
        )
    latent["release_status"] = "LATENT_NOT_IN_FORMAL_COUPLED_GRAPH"
    latent["formal_release_relation"] = False
    latent["branch_prior_applied"] = False
    latent.to_csv(latent_path, index=False)

    source_builder = (
        project
        / "algorithm"
        / "release"
        / "freeze_v7_8_1_exact_mapping_generic_relation_layer.py"
    )
    shutil.copy2(source_builder, release / "code" / source_builder.name)

    source_finalizer = Path(__file__).resolve()
    shutil.copy2(source_finalizer, release / "code" / source_finalizer.name)

    write_manifest(release)
    validate_manifest(release)


def main() -> None:
    project = Path(__file__).resolve().parents[2]
    release = project / "outputs" / RELEASE_NAME
    bundle = (
        project
        / "NicheForest_v7_4_6_all7_reproduction_bundle"
        / "formal_relation_layer_v7_8_1_FROZEN"
    )
    if not release.exists() or not bundle.exists():
        raise FileNotFoundError("Frozen release or synchronized bundle is missing")

    set_writable(release)
    set_writable(bundle)
    normalize(release, project)

    for source in release.rglob("*"):
        if source.is_file():
            relative = source.relative_to(release)
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    validate_manifest(bundle)

    set_read_only(release)
    set_read_only(bundle)
    print("FROZEN_RELEASE_METADATA_NORMALIZED")


if __name__ == "__main__":
    main()
