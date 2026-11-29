"""Shared constants, helpers and ``train/config.toml`` loading for the training stages."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from data_generation.common import Config as _BaseConfig
from data_generation.common import (DIAGNOSTICS, PROBES, ROOT, SPLITS, TARGETS, digest, normalized,
                                    write_json)

TRAIN_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = TRAIN_DIR / "config.toml"

__all__ = ["Config", "DEFAULT_CONFIG", "DIAGNOSTICS", "PROBES", "ROOT", "SPLITS", "TARGETS", "TRAIN_DIR", "digest", "normalized",
           "run_tool", "tool", "write_json"]


def run_tool(args: list[str], log: Path | None = None, include_stderr: bool = False) -> str:
    result = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            encoding="utf-8", errors="replace", check=False)
    diagnostics = result.stdout + result.stderr
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"\nCOMMAND: {args!r}\n{diagnostics}\n")
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {args!r}\n{diagnostics[-5000:]}")
    return diagnostics if include_stderr else result.stdout


def tool(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise RuntimeError(f"Missing {name}. Install Tesseract 5 with training tools and add it to PATH.")
    return found


class Config(_BaseConfig):
    """Loads ``train/config.toml`` by default; command-line flags take priority."""
    default_path = DEFAULT_CONFIG
