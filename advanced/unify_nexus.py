#!/usr/bin/env python3
"""
Create a unified NEXUS directory with organized outputs.
"""

from pathlib import Path
import shutil
import sys


ROOT = Path("/Users/amar/Codes/Neurotrack")
NEXUS_DIR = ROOT / "NEXUS"

OPUS_DIR = ROOT / "primary"
OPUS_ADV_DIR = ROOT / "advanced"

PRIMARY_PRED_DIR = OPUS_DIR / "predictions"
ADV_PRED_DIR = OPUS_ADV_DIR / "predictions_challenge"
VIZ_DIR = OPUS_DIR / "visualizations"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    ensure_dir(dst.parent)
    with src.open("rb") as f_src, dst.open("wb") as f_dst:
        f_dst.write(f_src.read())


def copy_dir_files(src_dir: Path, dst_dir: Path, pattern: str) -> int:
    count = 0
    if not src_dir.exists():
        return count
    ensure_dir(dst_dir)
    for f in sorted(src_dir.glob(pattern)):
        copy_file(f, dst_dir / f.name)
        count += 1
    return count


def main() -> None:
    ensure_dir(NEXUS_DIR)

    # Primary outputs
    primary_out = NEXUS_DIR / "primary" / "predictions"
    primary_count = copy_dir_files(PRIMARY_PRED_DIR, primary_out, "y_pred_*.npy")
    copy_file(PRIMARY_PRED_DIR / "submission.zip", primary_out / "submission.zip")

    # Advanced outputs (if present)
    advanced_out = NEXUS_DIR / "advanced" / "predictions"
    advanced_count = copy_dir_files(ADV_PRED_DIR, advanced_out, "y_pred_challenge_*.npy")
    copy_file(ADV_PRED_DIR / "submission_challenge.zip", advanced_out / "submission_challenge.zip")

    # Visualizations
    viz_out = NEXUS_DIR / "visualizations"
    viz_count = copy_dir_files(VIZ_DIR, viz_out, "*.png")

    # README snapshot
    readme_src = OPUS_DIR / "README.md"
    readme_dst = NEXUS_DIR / "README.md"
    copy_file(readme_src, readme_dst)

    summary = NEXUS_DIR / "SUMMARY.txt"
    summary.write_text(
        "\n".join(
            [
                "NEXUS unified directory created.",
                f"Primary predictions: {primary_count} files",
                f"Advanced predictions: {advanced_count} files",
                f"Visualizations: {viz_count} files",
                f"Primary submission: {primary_out / 'submission.zip'}",
                f"Advanced submission: {advanced_out / 'submission_challenge.zip'}",
            ]
        )
        + "\n"
    )

    print("Unified NEXUS directory created at:", NEXUS_DIR)


if __name__ == "__main__":
    main()

