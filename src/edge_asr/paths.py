"""Repository path helpers independent of current working directory."""

from __future__ import annotations

from pathlib import Path


def get_project_root() -> Path:
    """Return the root directory of the edge-streaming-asr-winter-2026 repository."""
    return Path(__file__).resolve().parents[2]


def get_native_dir() -> Path:
    return get_project_root() / "native"


def get_android_dir() -> Path:
    return get_project_root() / "android"


def get_models_dir() -> Path:
    return get_project_root() / "models"
