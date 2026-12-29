"""Stage 3 - train: native Tesseract LSTM fine-tuning from a base traineddata."""

from __future__ import annotations

import math
from pathlib import Path
import random
import re
import unicodedata

from PIL import Image

from data_generation.split_dataset import Sample, load_manifest

from .common import SPLITS, TRAIN_DIR, digest, normalized, run_tool, tool, write_json

DEFAULT_LSTM_CONFIG = TRAIN_DIR / "lstm.train"
KEEP_CHECKPOINTS = 5
PUNCTUATION_REPLACEMENTS = {
    "\u2013": "-", "\u2014": "-",
    "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"',
}


def keep_best_checkpoints(ranked: list[tuple[float, Path]], output: Path, name: str) -> list[tuple[float, Path]]:
    """Delete all but the best KEEP_CHECKPOINTS; best becomes <name>_checkpoint, others <name>_1, _2, ..."""
    for _, path in ranked[KEEP_CHECKPOINTS:]:
        path.unlink()
    kept = ranked[:KEEP_CHECKPOINTS]
    # Move to temporary names first so renames cannot collide with each other.
    temps = []
    for index, (_, path) in enumerate(kept):
        temp = output / f".rank_{index}.tmp"
        path.rename(temp)
        temps.append(temp)
    targets = [output / f"{name}_checkpoint"] + [output / f"{name}_{rank}" for rank in range(1, KEEP_CHECKPOINTS)]
    final = []
    for (score, _), temp, target in zip(kept, temps, targets):
        temp.rename(target)
        final.append((score, target))
    return final


def line_box(text: str, width: int, height: int) -> str:
    # LSTM line boxes repeat whole-line bounds; the tab marks end of line.
    units: list[str] = []
    for char in text:
        if unicodedata.combining(char) and units:
            units[-1] += char
        else:
            units.append(char)
    return "".join(f"{unit} 0 0 {width} {height} 0\n" for unit in units + ["\t"])


def prepare_labels(dataset: Path, samples: list[Sample], supported: set[str]) -> tuple[dict[str, str], list[dict]]:
    labels: dict[str, str] = {}
    changes: list[dict] = []
    text_splits: dict[str, str] = {}
    for sample in samples:
        text = normalized((dataset / sample.gt).read_text(encoding="utf-8-sig"))
        cleaned = "".join(
            PUNCTUATION_REPLACEMENTS[char]
            if char not in supported and PUNCTUATION_REPLACEMENTS.get(char) in supported else char
            for char in text
        )
        missing = sorted(set(cleaned) - supported)
        if missing:
            if sample.split != "test":
                changes.append({"sample_id": sample.sample_id, "split": sample.split,
                                "action": "skipped", "unsupported": missing})
            continue
        previous = text_splits.setdefault(cleaned, sample.split)
        if previous != sample.split:
            raise ValueError(f"Charset normalization would cause text leakage between {previous} and "
                             f"{sample.split} for {sample.sample_id}; rebuild the split after reviewing labels.")
        if sample.split == "test":
            continue
        labels[sample.sample_id] = cleaned
        if cleaned != text:
            changes.append({"sample_id": sample.sample_id, "split": sample.split,
                            "action": "normalized",
                            "replacements": {char: PUNCTUATION_REPLACEMENTS[char]
                                             for char in sorted(set(text) - supported)}})
    return labels, changes


def train(dataset: Path, output: Path, base: Path, name: str, iterations: int,
          learning_rate: float, lstm_config: Path = DEFAULT_LSTM_CONFIG,
          target_error_rate: float = 0.01, psm: int = 13) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9_]+", name) or iterations < 1:
        raise ValueError("Invalid model name or iteration count.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if not lstm_config.is_file():
        raise FileNotFoundError(f"Tesseract LSTM training config missing: {lstm_config}")
    samples = load_manifest(dataset)
    if any(sample.sample_id.startswith("llm_") for sample in samples):
        raise ValueError("Dataset contains unreviewed llm_ lines. Approve them in the LLM review app "
                         "and create a new split using only synthetic and labelled data.")
    if any(not any(s.split == split for s in samples) for split in SPLITS):
        raise ValueError("Train, validation, and untouched test samples are all required.")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Training output is nonempty; choose a new directory: {output}")
    if not base.is_file():
        raise FileNotFoundError(f"Base model missing: {base}. Run `python -m data_generation setup`.")
    tesseract, trainer, combine, evaluator = (
        tool(t) for t in ("tesseract", "lstmtraining", "combine_tessdata", "lstmeval"))
    output.mkdir(parents=True, exist_ok=True)
    log = output / "training.log"
    prefix = output.resolve() / "base."
    run_tool([combine, "-u", str(base.resolve()), str(prefix)], log)
    network = output / "base.lstm"
    charset = output / "base.lstm-unicharset"
    if not network.is_file() or not charset.is_file():
        raise RuntimeError("Base model must contain an LSTM network and LSTM unicharset.")
    supported = {c for line in charset.read_text(encoding="utf-8").splitlines()[1:]
                 for c in line.split(" ", 1)[0]} | {" "}
    labels, changes = prepare_labels(dataset, samples, supported)
    write_json(output / "charset_cleaning.json", {"base_model": str(base.resolve()), "changes": changes})
    for split in ("train", "val"):
        retained = sum(sample.split == split and sample.sample_id in labels for sample in samples)
        skipped = sum(change["split"] == split and change["action"] == "skipped" for change in changes)
        changed = sum(change["split"] == split and change["action"] == "normalized" for change in changes)
        print(f"Charset cleaning ({split}): {retained} usable, {changed} normalized, {skipped} skipped.")
        if not retained:
            raise ValueError(f"No {split} samples remain after charset cleaning; review charset_cleaning.json.")
    lists: dict[str, list[str]] = {"train": [], "val": []}
    for sample in samples:
        if sample.sample_id not in labels:
            continue
        image_path = (dataset / sample.image).resolve()
        text = labels[sample.sample_id]
        with Image.open(image_path) as image:
            width, height = image.size
        image_path.with_suffix(".box").write_text(line_box(text, width, height), encoding="utf-8", newline="\n")
        run_tool([tesseract, str(image_path), str(image_path.with_suffix("")), "--psm", str(psm),
                  "--tessdata-dir", str(base.resolve().parent), "-l", base.stem,
                  str(lstm_config.resolve())], log)
        lstmf = image_path.with_suffix(".lstmf")
        if not lstmf.is_file() or not lstmf.stat().st_size:
            raise RuntimeError(f"Tesseract did not produce training data for {sample.sample_id}")
        lists[sample.split].append(str(lstmf))
    for split, paths in lists.items():
        random.Random(42).shuffle(paths)
        # Native lstmtraining treats a CR in a list entry as part of the filename.
        (output / f"{split}.list").write_text("\n".join(paths) + "\n", encoding="utf-8", newline="\n")
    model_prefix = output.resolve() / name
    print(f"Fine-tuning {len(lists['train'])} lines, validating on {len(lists['val'])}; max_iterations={iterations}")
    run_tool([trainer, "--continue_from", str(network.resolve()), "--traineddata", str(base.resolve()),
              "--model_output", str(model_prefix), "--train_listfile", str((output / "train.list").resolve()),
              "--eval_listfile", str((output / "val.list").resolve()), "--max_iterations", str(iterations),
              "--learning_rate", str(learning_rate), "--reset_learning_rate",
              "--target_error_rate", str(target_error_rate), "--debug_interval", "0"], log)
    checkpoint = Path(str(model_prefix) + "_checkpoint")
    candidates = sorted(output.glob(name + "_*.checkpoint"))
    if checkpoint.is_file():
        candidates.append(checkpoint)
    if not candidates:
        raise RuntimeError(f"No checkpoint produced. See {log}.")
    scores: list[tuple[float, Path]] = []
    for candidate in candidates:
        result = run_tool([evaluator, "--model", str(candidate.resolve()), "--traineddata", str(base.resolve()),
                           "--eval_listfile", str((output / "val.list").resolve()), "--verbosity", "0"],
                          log, include_stderr=True)
        match = re.search(r"BCER eval=([0-9]+(?:\.[0-9]+)?)", result)
        if match is None:
            raise RuntimeError(f"Could not parse validation score for {candidate}:\n{result}")
        scores.append((float(match.group(1)), candidate))
    ranked = sorted(scores, key=lambda item: (item[0], str(item[1])))
    score, checkpoint = ranked[0]
    print(f"Selected checkpoint by validation BCER: {score:.3f}% (not test accuracy)")
    model = output / f"{name}.traineddata"
    run_tool([trainer, "--stop_training", "--continue_from", str(checkpoint),
              "--traineddata", str(base.resolve()), "--model_output", str(model.resolve())], log)
    if not model.is_file() or not model.stat().st_size:
        raise RuntimeError("Training did not export a runtime model.")
    kept = keep_best_checkpoints(ranked, output, name)
    score, checkpoint = kept[0]
    write_json(output / "training.json", {"base": str(base.resolve()), "base_sha256": digest(base.read_bytes()),
                                        "dataset": str(dataset.resolve()), "model": str(model.resolve()),
                                        "manifest_sha256": digest((dataset / "manifest.json").read_bytes()),
                                        "tesseract_version": run_tool([tesseract, "--version"], include_stderr=True).strip(),
                                        "iterations_requested": iterations, "learning_rate": learning_rate,
                                        "target_error_rate": target_error_rate, "psm": psm,
                                        "selection": "Minimum lstmeval BCER on validation lines; ties use filename",
                                        "selected_checkpoint": str(checkpoint.resolve()),
                                        "validation_bcer_percent": score,
                                        "checkpoint_scores": {str(p.resolve()): v for v, p in kept},
                                        "test_used_for_training": False})
    print(f"Model exported: {model}")
    return model
