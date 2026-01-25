#!/usr/bin/env python3
"""
Generate primary challenge predictions (submission.zip).
"""

from pathlib import Path
import subprocess
import sys


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    primary_dir = project_root / "primary"
    script = primary_dir / "generate_predictions.py"

    if not script.exists():
        raise FileNotFoundError(f"Missing prediction script: {script}")

    python = sys.executable
    cmd = [python, str(script)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

