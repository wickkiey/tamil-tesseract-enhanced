"""Command-line entry point: ``python -m train <stage>``. Values come from config.toml.

Data is produced by ``python -m data_generation`` (setup, synthetic, label, split); the split
dataset folder is passed here with ``--dataset``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import zipfile

from data_generation.cli import split_with_config
from data_generation.common import Config as DataConfig

from .common import Config, DEFAULT_CONFIG
from .evaluation import evaluate
from .improve import improve
from .promote import promote
from .training import train


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="python -m train",
        description="Native Tesseract fine-tuning and held-out evaluation on a dataset built by "
                    "`python -m data_generation split`. Defaults come from the config file; flags override it.")
    cli.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                     help=f"TOML config file (default: {DEFAULT_CONFIG})")
    sub = cli.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train", help="Fine-tune the base model on a split dataset")
    tr.add_argument("--dataset", type=Path, help="Folder created by `python -m data_generation split`")
    tr.add_argument("--output", type=Path)
    full = sub.add_parser("run", help="Split data/, train, then compare baseline and fine-tuned model")
    full.add_argument("--output", type=Path, help="Holds dataset/, model/, evaluation/ (must be new or empty)")
    for p in (tr, full):
        p.add_argument("--base", type=Path)
        p.add_argument("--model-name")
        p.add_argument("--iterations", type=int)
        p.add_argument("--learning-rate", type=float)
    ev = sub.add_parser("evaluate", help="Compare baseline and fine-tuned model on held-out lines")
    ev.add_argument("--dataset", type=Path)
    ev.add_argument("--base", type=Path)
    ev.add_argument("--model", type=Path)
    ev.add_argument("--output", type=Path)
    ev.add_argument("--split", choices=("val", "test"))
    ev.add_argument("--name", help="Save results to <models_dir>/<name>/ (default: the model file name)")
    loop = sub.add_parser("improve", help="Loop: re-split data/ when l_* labels change, fine-tune, compare accuracy")
    loop.add_argument("--data", type=Path, help="Data folder with s_* and l_* lines (default: data_generation config)")
    loop.add_argument("--output", type=Path)
    loop.add_argument("--base", type=Path)
    loop.add_argument("--model-name")
    loop.add_argument("--iterations", type=int)
    loop.add_argument("--learning-rate", type=float)
    loop.add_argument("--split", choices=("val", "test"))
    loop.add_argument("--margin", type=float)
    loop.add_argument("--max-iterations", type=int)
    loop.add_argument("--wait-seconds", type=float)
    loop.add_argument("--timeout", type=float)
    loop.add_argument("--once", action="store_true", help="Run one iteration and return without waiting for labels")
    prom = sub.add_parser("promote", help="Copy the best iteration model to a release folder and point the labeller at it")
    prom.add_argument("--history", type=Path)
    prom.add_argument("--output", type=Path)
    prom.add_argument("--metric", choices=("cer", "wer", "grapheme_error_rate", "character_accuracy",
                                           "grapheme_accuracy", "exact_line_accuracy"))
    prom.add_argument("--split", choices=("val", "test"))
    prom.add_argument("--labeling-config", type=Path)
    prom.add_argument("--force", action="store_true", help="Overwrite an existing release folder")
    prom.add_argument("--no-update-config", action="store_true", help="Do not update labeling_config.json")
    return cli


def _train(cfg: Config, args: argparse.Namespace, dataset: Path, output: Path) -> Path:
    return train(dataset, output,
                 cfg.path("paths", "base_model", args.base),
                 cfg.get("train", "model_name", args.model_name),
                 cfg.get("train", "iterations", args.iterations),
                 cfg.get("train", "learning_rate", args.learning_rate),
                 lstm_config=cfg.path("paths", "lstm_config"),
                 target_error_rate=float(cfg.get("train", "target_error_rate")),
                 psm=int(cfg.get("train", "psm")))


def _release_dir(cfg: Config, name: str) -> Path:
    return cfg.path("paths", "models_dir") / name


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        cfg = Config.load(args.config)
        if args.command == "train":
            _train(cfg, args, cfg.path("train", "dataset", args.dataset), cfg.path("train", "output", args.output))
        elif args.command == "evaluate":
            evaluate(cfg.path("evaluate", "dataset", args.dataset),
                     cfg.path("paths", "base_model", args.base),
                     cfg.path("evaluate", "model", args.model),
                     cfg.path("evaluate", "output", args.output),
                     cfg.get("evaluate", "split", args.split),
                     psm=int(cfg.get("evaluate", "psm")),
                     release_dir=_release_dir(cfg, cfg.get("evaluate", "name", args.name)
                                              or cfg.path("evaluate", "model", args.model).stem))
        elif args.command == "improve":
            improve(cfg, args)
        elif args.command == "promote":
            promote(cfg, args)
        elif args.command == "run":
            output = cfg.path("run", "output", args.output)
            if output.exists() and any(output.iterdir()):
                raise ValueError("Run output is nonempty. Choose a new --output path.")
            dataset, _ = split_with_config(DataConfig.load(cfg.path("paths", "data_config")),
                                           output=output / "dataset")
            model = _train(cfg, args, dataset, output / "model")
            evaluate(dataset, cfg.path("paths", "base_model", args.base), model, output / "evaluation",
                     psm=int(cfg.get("evaluate", "psm")),
                     release_dir=_release_dir(cfg, cfg.get("train", "model_name", args.model_name)))
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0
