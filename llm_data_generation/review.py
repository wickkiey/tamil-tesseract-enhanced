"""Review pending LLM line pairs and record approval or rejection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from data_generation.common import IMAGE_SUFFIXES, Config, digest, image_for, normalized
from data_generation.split_dataset import parse_label_stem
from llm_data_generation import batch_config

REVIEW_DIR = ".reviewed"


@dataclass(frozen=True)
class ReviewItem:
    stem: str
    image: Path
    text: Path
    image_hash: str
    text_hash: str
    transcription: str


def review_paths() -> tuple[Path, Path, Path]:
    root = Config.load().path("paths", "data_dir")
    return batch_config.OUTPUT_FOLDER, root / "labelled", root / "rejected"


def review_record_path(pending: Path, stem: str) -> Path:
    if not stem.startswith("llm_") or Path(stem).name != stem:
        raise ValueError(f"Invalid LLM line ID: {stem}")
    return pending / REVIEW_DIR / f"{stem}.json"


def read_review_record(pending: Path, stem: str) -> dict | None:
    path = review_record_path(pending, stem)
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("stem") != stem
            or record.get("action") not in ("approved", "rejected")
            or not isinstance(record.get("image_sha256"), str)):
        raise ValueError(f"Invalid review record: {path}")
    return record


def pending_items(pending: Path) -> list[ReviewItem]:
    if not pending.is_dir():
        raise FileNotFoundError(f"LLM review folder not found: {pending}")
    items = []
    for gt in sorted(pending.glob("llm_*.gt.txt")):
        stem = gt.name.removesuffix(".gt.txt")
        parse_label_stem(stem)
        if read_review_record(pending, stem) is not None:
            raise ValueError(f"Reviewed line still exists in the pending folder: {stem}; resolve the duplicate.")
        image = image_for(gt)
        text_bytes = gt.read_bytes()
        items.append(ReviewItem(stem, image, gt, digest(image.read_bytes()), digest(text_bytes),
                                text_bytes.decode("utf-8-sig").strip()))
    for image in sorted(pending.glob("llm_*")):
        if image.is_file() and image.suffix.lower() in (".png", ".tif"):
            if not image.with_name(image.stem + ".gt.txt").is_file():
                raise ValueError(f"LLM image is missing its transcription: {image}")
    return items


def review_page_counts(pending: Path, items: list[ReviewItem]) -> dict[str, dict[str, int]]:
    pages: dict[str, dict[str, int]] = {}

    def counts(stem: str) -> dict[str, int]:
        _, page = parse_label_stem(stem)
        return pages.setdefault(page, {"pending": 0, "approved": 0, "rejected": 0})

    for item in items:
        counts(item.stem)["pending"] += 1
    folder = pending / REVIEW_DIR
    if folder.is_dir():
        for path in folder.glob("llm_*.json"):
            record = read_review_record(pending, path.stem)
            if record:
                counts(path.stem)[record["action"]] += 1
    return dict(sorted(pages.items()))


def review_counts(pending: Path) -> tuple[int, int]:
    pages = review_page_counts(pending, [])
    return (sum(page["approved"] for page in pages.values()),
            sum(page["rejected"] for page in pages.values()))


def review_batch(pending: Path, labelled: Path, rejected: Path,
                 items: list[ReviewItem], edits: dict[str, str], deletions: set[str]) -> tuple[int, int]:
    if not items or len(items) > 10 or len({item.stem for item in items}) != len(items):
        raise ValueError("A review batch must contain between 1 and 10 distinct lines.")
    if set(edits) != {item.stem for item in items} or not deletions <= set(edits):
        raise ValueError("Review decisions do not match the displayed lines.")
    resolved = [pending.resolve(), labelled.resolve(), rejected.resolve()]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Pending, labelled, and rejected folders must be different.")

    planned = []
    for item in items:
        if item.image.parent.resolve() != resolved[0] or item.text.parent.resolve() != resolved[0]:
            raise ValueError(f"Line is outside the pending folder: {item.stem}")
        if not item.image.is_file() or not item.text.is_file():
            raise ValueError(f"Line changed since it was loaded: {item.stem}; refresh the page.")
        image_bytes, text_bytes = item.image.read_bytes(), item.text.read_bytes()
        if digest(image_bytes) != item.image_hash or digest(text_bytes) != item.text_hash:
            raise ValueError(f"Line changed since it was loaded: {item.stem}; refresh the page.")
        if read_review_record(pending, item.stem) is not None:
            raise ValueError(f"Line was already reviewed: {item.stem}")
        is_rejected = item.stem in deletions
        text = text_bytes if is_rejected else (normalized(edits[item.stem]) + "\n").encode("utf-8")
        target = rejected if is_rejected else labelled
        target_stem = item.stem if is_rejected else "l_" + item.stem.removeprefix("llm_")
        parse_label_stem(target_stem)
        image_dest = target / (target_stem + item.image.suffix)
        gt_dest = target / (target_stem + ".gt.txt")
        if gt_dest.exists() or any((target / (target_stem + ext)).exists() for ext in IMAGE_SUFFIXES):
            raise FileExistsError(f"Review destination already exists for {item.stem}: {target}")
        planned.append((item, is_rejected, text, image_bytes, target, image_dest, gt_dest))

    completed = []
    for item, is_rejected, text, image_bytes, target, image_dest, gt_dest in planned:
        target.mkdir(parents=True, exist_ok=True)
        marker = review_record_path(pending, item.stem)
        marker.parent.mkdir(parents=True, exist_ok=True)
        created: list[Path] = []
        try:
            with image_dest.open("xb") as handle:
                created.append(image_dest)
                handle.write(image_bytes)
            with gt_dest.open("xb") as handle:
                created.append(gt_dest)
                handle.write(text)
            record = {"stem": item.stem, "action": "rejected" if is_rejected else "approved",
                      "image_sha256": item.image_hash, "destination": str(image_dest.resolve()),
                      "reviewed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            with marker.open("x", encoding="utf-8", newline="\n") as handle:
                created.append(marker)
                json.dump(record, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            if (not item.image.is_file() or not item.text.is_file()
                    or digest(item.image.read_bytes()) != item.image_hash
                    or digest(item.text.read_bytes()) != item.text_hash):
                raise OSError("Pending files changed while the review was being saved.")
        except OSError as exc:
            for path in reversed(created):
                path.unlink()
            raise OSError(f"Could not review {item.stem}; completed earlier: {completed}. {exc}") from exc
        try:
            item.image.unlink()
            item.text.unlink()
        except OSError as exc:
            raise OSError(f"Copied {item.stem} and recorded the review, but could not remove the "
                          f"pending pair; resolve it manually. Completed earlier: {completed}. {exc}") from exc
        completed.append(item.stem)
    return len(items) - len(deletions), len(deletions)
