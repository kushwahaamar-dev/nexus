#!/usr/bin/env python3
"""
Shared paths and helpers for advanced (primary + advanced).
"""

from pathlib import Path
import os

DEFAULT_DATA_ROOT = Path(
    "/Users/amar/Codes/Neurotrack/NEXUS/[Public] Dataset + Challenge Statement/Dataset"
)


def get_data_root() -> Path:
    """
    Resolve dataset root. Override with NEXUS_DATA_ROOT if needed.
    """
    env_root = os.environ.get("NEXUS_DATA_ROOT")
    if env_root:
        return Path(env_root)
    return DEFAULT_DATA_ROOT


def ensure_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found at: {path}")

