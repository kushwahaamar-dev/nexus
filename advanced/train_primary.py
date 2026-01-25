#!/usr/bin/env python3
"""
Primary challenge training (4-class limb classification).

This is a wrapper that runs the proven 76.66% pipeline
from the main primary codebase.
"""

from pathlib import Path
import subprocess
import sys


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    primary_dir = project_root / "primary"
    script = primary_dir / "train_final_push.py"

    if not script.exists():
        raise FileNotFoundError(f"Missing training script: {script}")

    python = sys.executable
    cmd = [python, str(script)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

