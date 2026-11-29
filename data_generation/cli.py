"""Command-line entry point: ``python -m data_generation <command>``. Values come from config.toml."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import zipfile

from .common import PACKAGE_DIR, DEFAULT_CONFIG, Config, setup
from .split_dataset import KINDS, Sample, import_labels, split_dataset
from .synthetic import generate


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="python -m data_generation",
        description="Create Tamil OCR line data in data/ (s_* synthetic, l_* labelled) and split it for training. "
                    "Defaults come from the config file; flags override it.")
    cli.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                     help=f"TOML config file (default: {DEFAULT_CONFIG})")
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="Download licensed fonts and the floating-point Tamil base model")
    syn = sub.add_parser("synthetic", help="Render shaped synthetic lines into data/ as s_*.png + s_*.gt.txt")
    syn.add_argument("--data", type=Path, help="Data folder (default: [paths] data_dir)")
    syn.add_argument("--corpus", type=Path)
    syn.add_argument("--profiles", type=Path)
    syn.add_argument("--lines", type=int)
    syn.add_argument("--variants", type=int)
    syn.add_argument("--seed", type=int)
    syn.add_argument("--overwrite", action="store_true", help="Replace existing s_* files (l_* files are kept)")
    sub.add_parser("label", help="Open the Streamlit PDF labeller (saves l_* files into data/)")
    imp = sub.add_parser("import-labels", help="Copy external NAME.png|tif + NAME.gt.txt pairs into data/ as l_*")
    imp.add_argument("--directory", type=Path)
    imp.add_argument("--source-id", help="Letters, digits and hyphens, e.g. book002")
    imp.add_argument("--data", type=Path)
    imp.add_argument("--overwrite", action="store_true")
    spl = sub.add_parser("split", help="Build the train/val/test dataset that `python -m train` consumes")
    spl.add_argument("--data", type=Path)
    spl.add_argument("--output", type=Path, help="Dataset folder to create (default: [split] output)")
    spl.add_argument("--val-ratio", type=float)
    spl.add_argument("--test-ratio", type=float)
    spl.add_argument("--seed", type=int)
    spl.add_argument("--include", nargs="+", choices=KINDS, help="Which line kinds to use (default: both)")
    spl.add_argument("--overwrite", action="store_true", help="Replace an existing split dataset")
    return cli


def split_with_config(cfg: Config, output: Path | None = None, data: Path | None = None,
                      val_ratio: float | None = None, test_ratio: float | None = None,
                      seed: int | None = None, include: list[str] | None = None,
                      overwrite: bool = False) -> tuple[Path, list[Sample]]:
    """Run ``split_dataset`` with [paths]/[split] config values; used by ``python -m train`` too."""
    dataset = cfg.path("split", "output", output)
    samples = split_dataset(cfg.path("paths", "data_dir", data), dataset,
                            float(cfg.get("split", "val_ratio", val_ratio)),
                            float(cfg.get("split", "test_ratio", test_ratio)),
                            int(cfg.get("split", "seed", seed)),
                            tuple(cfg.get("split", "include", include)),
                            cfg.optional_path("paths", "profiles"),
                            overwrite)
    return dataset, samples


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        cfg = Config.load(args.config)
        if args.command == "setup":
            setup(cfg.path("paths", "assets_dir"))
        elif args.command == "synthetic":
            sizes = cfg.get("synthetic", "font_sizes")
            generate(cfg.path("paths", "data_dir", args.data),
                     cfg.optional_path("synthetic", "corpus", args.corpus),
                     cfg.path("paths", "profiles", args.profiles),
                     int(cfg.get("synthetic", "lines", args.lines)),
                     int(cfg.get("synthetic", "variants", args.variants)),
                     int(cfg.get("synthetic", "seed", args.seed)),
                     font_sizes=tuple(int(s) for s in sizes),
                     rotation_deg=float(cfg.get("augment", "rotation_deg")),
                     blur_range=(float(cfg.get("augment", "blur_min")), float(cfg.get("augment", "blur_max"))),
                     overwrite=args.overwrite)
        elif args.command == "label":
            return subprocess.call([sys.executable, "-m", "streamlit", "run", str(PACKAGE_DIR / "label_pdf.py")])
        elif args.command == "import-labels":
            import_labels(cfg.path("import_labels", "directory", args.directory),
                          cfg.path("paths", "data_dir", args.data),
                          cfg.get("import_labels", "source_id", args.source_id),
                          overwrite=args.overwrite)
        elif args.command == "split":
            split_with_config(cfg, args.output, args.data, args.val_ratio, args.test_ratio, args.seed,
                              args.include, args.overwrite)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0
