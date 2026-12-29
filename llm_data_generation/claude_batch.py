"""Prepare line images and process Claude Message Batch results."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import random
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Iterator

import pymupdf
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from data_generation.common import normalized, write_json
from data_generation.label_helpers import extract_lines, otsu_threshold, parse_confidence
from data_generation.split_dataset import source_id
from llm_data_generation.generate import Line
from llm_data_generation.review import REVIEW_DIR, read_review_record

API_URL = "https://api.anthropic.com/v1/messages/batches"
PROMPT = (
    "Transcribe this Tamil line exactly as printed. Preserve punctuation and spacing. "
    "Return only the transcription on a single line, without commentary. Do not invent missing text."
)
def _merged_prompt(line_count: int, numbered_lines: bool) -> str:
    if numbered_lines:
        return (
            f"The image contains exactly {line_count} Tamil text lines. Each has a separate "
            "number on the left identifying its crop; do not include that number in the "
            "transcription. Transcribe every line exactly as printed. Preserve punctuation "
            f"and spacing. Call the record_transcription tool with one entry for every "
            f"numbered ID 1 through {line_count}. Use an empty text string for any line "
            "you cannot read. Do not invent missing text."
        )
    return (
        f"The image contains exactly {line_count} Tamil text lines, ordered from top to "
        "bottom. Transcribe every line exactly as printed. Preserve punctuation and spacing. "
        f"Call the record_transcription tool with IDs 1 through {line_count} in top-to-bottom "
        "order. Use an empty text string for any line you cannot read. Do not invent missing text."
    )


LEGACY_MERGED_PROMPT = _merged_prompt(10, numbered_lines=False)
MERGED_PROMPT = _merged_prompt(10, numbered_lines=True)
MERGED_TOOL = {
    "name": "record_transcription",
    "description": "Record the transcription of each numbered Tamil line.",
    "input_schema": {
        "type": "object",
        "properties": {
            "lines": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "text": {"type": "string"},
                    },
                    "required": ["id", "text"],
                },
            }
        },
        "required": ["lines"],
    },
}

_SOURCE_LINE = re.compile(
    r"^llm_.+-([0-9a-f]{12})-(\d+)dpi_p(\d+)_(.+)$"
)
_CROP_LINE = re.compile(r"ocr_c(\d+)$")
MIN_LINE_CONFIDENCE = 40.0
PageKey = tuple[str, int]
ExistingLines = dict[PageKey, set[tuple[int, int]] | None]


def _record_existing_line(existing: ExistingLines, stem: str, origin: Path) -> None:
    match = _SOURCE_LINE.fullmatch(stem)
    if not match:
        raise ValueError(f"Cannot identify PDF and page for existing line {stem} in {origin}")
    pdf_hash, dpi, page, suffix = match.groups()
    key = (pdf_hash, int(page))
    crop = _CROP_LINE.fullmatch(suffix)
    if crop is None:
        existing[key] = None
    elif key not in existing:
        existing[key] = {(int(dpi), int(crop.group(1)))}
    elif existing[key] is not None:
        existing[key].add((int(dpi), int(crop.group(1))))


def existing_batch_lines(run_dir: Path, output: Path | None) -> ExistingLines:
    """Index locally prepared sibling batches and the configured output dataset."""
    existing: ExistingLines = {}
    for folder in sorted(run_dir.parent.iterdir()):
        if folder == run_dir or not folder.is_dir():
            continue
        manifest_path = folder / "merged_batch.json"
        if not manifest_path.is_file():
            if (folder / "groups").is_dir():
                raise ValueError(f"Batch has a groups folder but no manifest: {folder}")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for group in manifest["groups"]:
            for line in group["lines"]:
                _record_existing_line(existing, line["stem"], manifest_path)

    if output is not None and output.exists():
        if not output.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {output}")
        for path in output.iterdir():
            if not path.is_file() or not path.name.startswith("llm_"):
                continue
            if path.name.endswith(".gt.txt"):
                stem = path.name.removesuffix(".gt.txt")
            elif path.suffix == ".png":
                stem = path.stem
            else:
                continue
            _record_existing_line(existing, stem, output)
        history = output / REVIEW_DIR
        if history.is_dir():
            for record in history.glob("llm_*.json"):
                read_review_record(output, record.stem)
                _record_existing_line(existing, record.stem, record)
    return existing


def pdf_lines(folder: Path, dpi: int = 300, start_page: int = 1) -> Iterator[Line]:
    """Yield grayscale line crops starting at the given 1-based page of each PDF."""
    if not folder.is_dir():
        raise FileNotFoundError(f"PDF folder not found: {folder}")
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    if not isinstance(start_page, int) or isinstance(start_page, bool) or start_page < 1:
        raise ValueError("start_page must be a positive whole number")
    pdfs = sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf")
    if not pdfs:
        raise ValueError(f"No PDF files found in {folder}")
    for path in pdfs:
        pdf_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        source = f"{source_id(path.stem)[:40]}-{pdf_hash}-{dpi}dpi"
        print(f"Reading {path}")
        with pymupdf.open(path) as document:
            if start_page > len(document):
                print(f"Warning: {path} has {len(document)} pages; start page {start_page} is out of range")
                continue
            for page_index in range(start_page - 1, len(document)):
                page = document[page_index]
                pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
                page_image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                crops = extract_lines(page_image)
                if not crops:
                    print(f"Warning: no lines detected in {path}, page {page_index + 1}")
                for line_index, image in enumerate(crops, 1):
                    yield Line(f"llm_{source}_p{page_index + 1:03d}_l{line_index:03d}", image)


@dataclass
class BatchGroup:
    stem: str
    source_pdf: Path
    page_number: int
    lines: list[Line]


def _validate_max_line_height(max_line_height: int | None) -> None:
    if max_line_height is not None and (
        not isinstance(max_line_height, int) or isinstance(max_line_height, bool) or max_line_height < 1
    ):
        raise ValueError("max_line_height must be a positive whole number or None")


def merge_line_images(lines: list[Line], padding: int = 8,
                      max_line_height: int | None = None) -> Image.Image:
    """Create a numbered, top-to-bottom image while retaining every source line."""
    if not lines:
        raise ValueError("A batch group must contain at least one line")
    if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
        raise ValueError("padding must be a nonnegative whole number")
    _validate_max_line_height(max_line_height)
    images = [line.image.convert("L") for line in lines]
    if max_line_height is not None:
        for image in images:
            image.thumbnail((image.width, max_line_height), Image.Resampling.LANCZOS)
    width = max(image.width for image in images)
    font = ImageFont.load_default(size=max(24, round(width * 0.025)))
    margin = max(8, round(font.size * 0.15))
    label_width = round(font.getlength("10")) + margin * 2
    row_heights = [max(image.height, font.size + 2 * margin) for image in images]
    height = sum(row_heights) + padding * (len(images) - 1)
    merged = Image.new("L", (width + label_width, height), 255)
    draw = ImageDraw.Draw(merged)
    y = 0
    for index, (image, row_height) in enumerate(zip(images, row_heights), 1):
        x = label_width + (width - image.width) // 2
        merged.paste(image, (x, y + (row_height - image.height) // 2))
        top, bottom = font.getbbox(str(index))[1::2]
        draw.text((margin, y + (row_height - (bottom - top)) // 2 - top),
                  str(index), fill=0, font=font)
        y += row_height + padding
    return merged


def tesseract_has_text(image: Image.Image) -> bool:
    """Use Tamil Tesseract automatic segmentation to reject crops with no detected text."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "tam", "--psm", "3"],
        input=buffer.getvalue(), capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip() or "Tesseract failed")
    return bool(result.stdout.decode("utf-8", errors="replace").strip())


def tesseract_line_confidence(image: Image.Image) -> float | None:
    """Return confidence only when Tesseract detects exactly one Tamil text line."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "tam", "--psm", "3", "tsv"],
        input=buffer.getvalue(), capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip() or "Tesseract failed")
    tsv = result.stdout.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t")
    required = {"level", "block_num", "par_num", "line_num", "text"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError("Tesseract returned invalid TSV confidence data")
    rows = list(reader)
    detected_lines = {
        (row["block_num"], row["par_num"], row["line_num"])
        for row in rows
        if row["level"] == "5" and (row.get("text") or "").strip()
    }
    if len(detected_lines) != 1:
        return None
    return parse_confidence(tsv)


def otsu_line_crops(image: Image.Image, dpi: int) -> list[Image.Image]:
    """Normalize uneven paper, binarize it, and detect line boxes with Tesseract."""
    gray = image.convert("L")
    pixels = np.asarray(gray, dtype=np.float32)
    background = np.asarray(gray.filter(ImageFilter.GaussianBlur(radius=max(1, dpi * 0.05))),
                            dtype=np.float32)
    normalized = np.clip(pixels * 255 / np.maximum(background, 1), 0, 255).astype(np.uint8)
    threshold = otsu_threshold(normalized)
    binary = Image.fromarray(np.where(normalized <= threshold, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    binary.save(buffer, format="PNG")
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "tam", "--psm", "3", "tsv"],
        input=buffer.getvalue(), capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip() or "Tesseract failed")
    reader = csv.DictReader(io.StringIO(result.stdout.decode("utf-8", errors="replace")),
                            delimiter="\t")
    required = {"level", "left", "top", "width", "height"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        raise ValueError("Tesseract returned invalid TSV line data")
    boxes: list[tuple[int, int, int, int]] = []
    for row in reader:
        if row["level"] != "4":
            continue
        x, y, width, height = (int(row[key]) for key in ("left", "top", "width", "height"))
        if width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > binary.width or y + height > binary.height:
            raise ValueError("Tesseract returned an invalid line box")
        box = (x, y, x + width, y + height)
        if any(
            max(0, min(box[2], old[2]) - max(box[0], old[0]))
            * max(0, min(box[3], old[3]) - max(box[1], old[1]))
            > 0.5 * min(width * height, (old[2] - old[0]) * (old[3] - old[1]))
            for old in boxes
        ):
            continue
        boxes.append(box)
    boxes.sort(key=lambda box: (box[1], box[0]))
    crops = []
    for x1, y1, x2, y2 in boxes:
        center = (y1 + y2) / 2
        top, bottom = max(0, y1 - 4), min(binary.height, y2 + 4)
        for left, other_top, right, other_bottom in boxes:
            if left >= x2 or right <= x1:
                continue
            other_center = (other_top + other_bottom) / 2
            midpoint = int((center + other_center) / 2)
            if other_center < center:
                top = max(top, midpoint)
            elif other_center > center:
                bottom = min(bottom, midpoint)
        if bottom <= top:
            raise ValueError("Tesseract returned overlapping line boxes with no usable height")
        crops.append(binary.crop((max(0, x1 - 4), top, min(binary.width, x2 + 4), bottom)))
    return crops


def random_page_groups(folder: Path, dpi: int = 300, group_count: int = 10,
                       lines_per_group: int = 10, seed: int | None = None,
                       existing: ExistingLines | None = None) -> Iterator[BatchGroup]:
    """Randomly choose eligible PDFs and pages, always starting at PDF page 10 or later."""
    if not folder.is_dir():
        raise FileExistsError(f"PDF folder not found: {folder}")
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    if not isinstance(group_count, int) or isinstance(group_count, bool) or group_count < 1:
        raise ValueError("group_count must be a positive whole number")
    _validate_lines_per_group(lines_per_group)

    pdfs = sorted(path for path in folder.rglob("*")
                  if path.is_file() and path.suffix.lower() == ".pdf")
    if not pdfs:
        raise ValueError(f"No PDF files found in {folder}")
    rng = random.Random(seed)
    eligible: list[tuple[Path, int, str]] = []
    for path in pdfs:
        with pymupdf.open(path) as document:
            page_count = len(document)
        if page_count >= 10:
            pdf_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
            eligible.append((path, page_count, pdf_hash))
    if not eligible:
        raise ValueError("No PDFs with at least 10 pages found")

    produced = 0
    pages = [(path, page_number, pdf_hash)
             for path, page_count, pdf_hash in eligible
             for page_number in range(10, page_count + 1)]
    rng.shuffle(pages)
    existing = {key: None if value is None else value.copy()
                for key, value in (existing or {}).items()}
    while produced < group_count:
        seen_pages: set[PageKey] = set()
        produced_before_pass = produced
        for path, page_number, pdf_hash in pages:
            page_key = (pdf_hash, page_number)
            if page_key in seen_pages:
                continue
            seen_pages.add(page_key)
            used = existing.get(page_key, set())
            if used is None or any(previous_dpi != dpi for previous_dpi, _ in used):
                continue
            source = f"{source_id(path.stem)[:40]}-{pdf_hash}-{dpi}dpi"
            with pymupdf.open(path) as document:
                page = document[page_number - 1]
                pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
                page_image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                crops = extract_lines(page_image)
            selected: list[tuple[int, Image.Image]] = []
            rejected = 0
            for crop_number, crop in enumerate(crops, 1):
                if (dpi, crop_number) in used:
                    continue
                confidence = tesseract_line_confidence(crop)
                if confidence is not None and confidence >= MIN_LINE_CONFIDENCE:
                    selected.append((crop_number, crop))
                    if len(selected) == lines_per_group:
                        break
                else:
                    rejected += 1
            if rejected:
                print(
                    f"Rejected {rejected} crop(s) for low confidence "
                    f"(<{MIN_LINE_CONFIDENCE:g}), no text, or multiple detected lines "
                    f"in {source}, page {page_number}"
                )
            fallback = False
            if (len(selected) < max(1, (lines_per_group * 2 + 4) // 5)
                    or rejected * 5 > lines_per_group * 3):
                if used:
                    print(f"Skipping black-and-white retry for {source}, page {page_number}: "
                          "existing crops prevent safe deduplication")
                else:
                    print(f"Retrying {source}, page {page_number} with black-and-white line detection")
                    fallback_selected = []
                    for crop_number, crop in enumerate(otsu_line_crops(page_image, dpi), 1):
                        confidence = tesseract_line_confidence(crop)
                        if confidence is not None and confidence >= MIN_LINE_CONFIDENCE:
                            fallback_selected.append((crop_number, crop))
                            if len(fallback_selected) == lines_per_group:
                                break
                    if len(fallback_selected) == lines_per_group:
                        selected = fallback_selected
                        fallback = True
                    else:
                        print(f"Black-and-white retry found only {len(fallback_selected)} usable crops "
                              f"in {source}, page {page_number}")
            if len(selected) < lines_per_group:
                print(
                    f"Skipping {source}, page {page_number}: only {len(selected)} crops "
                    f"with one detected line and Tesseract confidence "
                    f"at or above {MIN_LINE_CONFIDENCE:g}"
                )
                continue
            if fallback:
                existing[page_key] = None
            else:
                used.update((dpi, crop_number) for crop_number, _ in selected)
                existing[page_key] = used
            group_number = produced + 1
            stem_lines = [
                Line(
                    f"llm_{source}_p{page_number:03d}_ocr_{'bw_' if fallback else ''}c{crop_number:03d}",
                    image,
                )
                for crop_number, image in selected
            ]
            stem = (
                f"llm_{source}_p{page_number:03d}_ocr_g{group_number:03d}_"
                f"{lines_per_group}lines"
            )
            produced += 1
            yield BatchGroup(stem=stem, source_pdf=path, page_number=page_number, lines=stem_lines)
            if produced == group_count:
                break
        if produced == produced_before_pass:
            break
    if produced < group_count:
        raise ValueError(
            f"Could only find {produced} new groups with {lines_per_group} lines "
            f"from PDFs with at least 10 pages; existing batches and dataset lines were excluded"
        )


def available_run_dir(run_dir: Path) -> Path:
    """Keep existing runs intact by choosing a new directory when one is in use."""
    if not run_dir.exists() or (run_dir.is_dir() and not any(run_dir.iterdir())):
        return run_dir
    if not run_dir.is_dir():
        raise NotADirectoryError(f"Run path is not a directory: {run_dir}")
    return Path(tempfile.mkdtemp(prefix=f"{run_dir.name}_", dir=run_dir.parent))


def prepare_images(pdf_folder: Path, run_dir: Path, dpi: int = 300, start_page: int = 1,
                   max_images: int | None = None, output: Path | None = None) -> int:
    """Extract up to max_images new crops, skipping complete pairs in output."""
    if max_images is not None and (not isinstance(max_images, int) or isinstance(max_images, bool)
                                   or max_images < 1):
        raise ValueError("max_images must be a positive whole number or None")
    run_dir.mkdir(parents=True, exist_ok=True)
    images = run_dir / "images"
    images.mkdir(exist_ok=False)
    count = skipped = 0
    for line in pdf_lines(pdf_folder, dpi=dpi, start_page=start_page):
        if output is not None:
            if read_review_record(output, line.stem) is not None:
                skipped += 1
                continue
            image_exists = (output / f"{line.stem}.png").exists()
            text_exists = (output / f"{line.stem}.gt.txt").exists()
            if image_exists != text_exists:
                raise FileExistsError(f"Incomplete pair for {line.stem}; resolve it before retrying")
            if image_exists:
                skipped += 1
                continue
        path = images / f"{line.stem}.png"
        with path.open("xb") as handle:
            line.image.save(handle, format="PNG", dpi=(dpi, dpi))
        count += 1
        if count == max_images:
            break
    if skipped:
        print(f"Skipped {skipped} existing complete pair(s) in {output}")
    if not count and not skipped:
        raise ValueError(f"No line images detected in {pdf_folder}")
    if not count:
        print("No new images to submit")
    return count


def prepare_random_groups(pdf_folder: Path, run_dir: Path, dpi: int = 300,
                          group_count: int = 10, lines_per_group: int = 10,
                          seed: int | None = None, output: Path | None = None,
                          line_gap: int = 8, max_line_height: int | None = None,
                          report_image_max_dimension: int = 1568,
                          report_image_max_height: int | None = None,
                          report_prompt_tokens: int = 686, report_output_tokens: int = 276) -> dict:
    """Create source folders and merged PNGs for Claude review."""
    from llm_data_generation.claude_batch_report import write_batch_report

    _validate_lines_per_group(lines_per_group)
    if not isinstance(line_gap, int) or isinstance(line_gap, bool) or line_gap < 0:
        raise ValueError("line_gap must be a nonnegative whole number")
    _validate_max_line_height(max_line_height)
    run_dir.mkdir(parents=True, exist_ok=True)
    existing_manifest = run_dir / "merged_batch.json"
    existing_groups = run_dir / "groups"
    if existing_manifest.is_file() and existing_groups.is_dir():
        manifest = json.loads(existing_manifest.read_text(encoding="utf-8"))
        existing_count = _validate_lines_per_group(manifest.get("lines_per_group", 10))
        if existing_count != lines_per_group:
            raise ValueError(
                f"Existing run uses {existing_count} lines per group; use a new run directory "
                f"to prepare {lines_per_group}-line groups"
            )
        existing_gap = manifest.get("line_gap", 8)
        if existing_gap != line_gap:
            raise ValueError(
                f"Existing run uses a {existing_gap}-pixel line gap; use a new run directory "
                f"to prepare images with a {line_gap}-pixel gap"
            )
        existing_max_height = manifest.get("max_line_height")
        if existing_max_height != max_line_height:
            raise ValueError(
                f"Existing run uses max_line_height={existing_max_height}; use a new run directory "
                f"to prepare images with max_line_height={max_line_height}"
            )
        report_path = write_batch_report(
            run_dir, manifest, report_image_max_dimension, report_image_max_height,
            report_prompt_tokens, report_output_tokens,
        )
        print(f"Reusing existing run: {run_dir}")
        print(f"Groups: {len(manifest.get('groups', []))}")
        print(f"Estimate report: {report_path}")
        return manifest
    if existing_manifest.exists() or existing_groups.exists():
        raise FileExistsError(f"Incomplete run; inspect and resolve it before retrying: {run_dir}")
    existing = existing_batch_lines(run_dir, output)
    manifest = {
        "dpi": dpi,
        "lines_per_group": lines_per_group,
        "numbered_lines": True,
        "seed": seed,
        "line_gap": line_gap,
        "max_line_height": max_line_height,
        "groups": [],
    }
    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=run_dir) as temporary:
        staging = Path(temporary)
        groups_dir = staging / "groups"
        groups_dir.mkdir()
        for group in random_page_groups(
            pdf_folder, dpi=dpi, group_count=group_count,
            lines_per_group=lines_per_group, seed=seed, existing=existing,
        ):
            individual_paths: list[dict] = []
            folder = groups_dir / group.stem
            folder.mkdir(exist_ok=False)
            line_folder = folder / "lines"
            line_folder.mkdir()
            for line_number, line in enumerate(group.lines, 1):
                line_path = line_folder / f"{line_number:02d}_{line.stem}.png"
                line.image.save(line_path, format="PNG", dpi=(dpi, dpi))
                individual_paths.append({
                    "id": line_number,
                    "stem": line.stem,
                    "path": str(line_path.relative_to(staging)),
                    "sha256": hashlib.sha256(line_path.read_bytes()).hexdigest(),
                })

            merged_path = folder / f"{group.stem}.png"
            merge_line_images(group.lines, padding=line_gap, max_line_height=max_line_height).save(
                merged_path, format="PNG", dpi=(dpi, dpi)
            )
            manifest["groups"].append({
                "stem": group.stem,
                "source_pdf": str(group.source_pdf),
                "page_number": group.page_number,
                "main_image": str(merged_path.relative_to(staging)),
                "main_sha256": hashlib.sha256(merged_path.read_bytes()).hexdigest(),
                "lines": individual_paths,
            })

        write_json(staging / "merged_batch.json", manifest)
        groups_dir.rename(existing_groups)
        (staging / "merged_batch.json").rename(existing_manifest)
    print(f"Generated {len(manifest['groups'])} group(s), excluding existing batch and dataset lines")
    manifest_path = existing_manifest
    print(f"Manifest: {manifest_path}")
    report_path = write_batch_report(
        run_dir, manifest, report_image_max_dimension, report_image_max_height,
        report_prompt_tokens, report_output_tokens,
    )
    print(f"Estimate report: {report_path}")
    return manifest


def _headers(api_key: str, workspace_id: str | None = None) -> dict[str, str]:
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is required")
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    if workspace_id:
        headers["anthropic-workspace-id"] = workspace_id
    return headers


def _validate_image_options(max_dimension: int | None, padding: int) -> None:
    if not isinstance(padding, int) or isinstance(padding, bool) or padding < 0:
        raise ValueError("padding must be a nonnegative whole number")
    if max_dimension is not None and (
        not isinstance(max_dimension, int) or isinstance(max_dimension, bool)
        or max_dimension <= 2 * padding
    ):
        raise ValueError("max_dimension must be a whole number larger than twice the padding")


def _validate_lines_per_group(line_count: object) -> int:
    if not isinstance(line_count, int) or isinstance(line_count, bool) or line_count < 1:
        raise ValueError("lines_per_group must be a positive whole number")
    return line_count


def claude_image(path: Path, max_dimension: int | None, padding: int,
                 max_height: int | None = None) -> Image.Image:
    """Prepare a separate, proportionally resized image with a white border."""
    _validate_image_options(max_dimension, padding)
    if max_height is not None and (
        not isinstance(max_height, int) or isinstance(max_height, bool) or max_height <= 2 * padding
    ):
        raise ValueError("max_height must be a whole number larger than twice the padding")
    with Image.open(path) as source:
        image = source.convert("L")
    if max_dimension is not None or max_height is not None:
        max_width = max_dimension - 2 * padding if max_dimension is not None else image.width
        height_limit = max_height - 2 * padding if max_height is not None else image.height
        if max_dimension is not None:
            height_limit = min(height_limit, max_dimension - 2 * padding)
        image.thumbnail((max_width, height_limit), Image.Resampling.LANCZOS)
    return ImageOps.expand(image, border=padding, fill="white")


def submit_batch(run_dir: Path, api_key: str, model: str, max_tokens: int = 1024,
                 workspace_id: str | None = None, image_max_dimension: int | None = None,
                 image_padding: int = 0) -> str:
    """Submit one request per image, recording the mapping before the billable call."""
    manifest_path = run_dir / "batch.json"
    if manifest_path.exists():
        raise FileExistsError("A batch is already recorded for this run; do not resubmit it")
    headers = _headers(api_key, workspace_id)
    if not model or max_tokens < 1:
        raise ValueError("model and positive max_tokens are required")
    _validate_image_options(image_max_dimension, image_padding)
    images = sorted((run_dir / "images").glob("llm_*.png"))
    if not images:
        raise ValueError("No prepared images found")
    if len(images) > 100_000:
        raise ValueError("Claude batches allow at most 100,000 requests")
    items = {}
    batch_requests = []
    estimated_bytes = 0
    for index, image in enumerate(images):
        data = image.read_bytes()
        identifier = f"line_{index:06d}"
        items[identifier] = {"stem": image.stem, "sha256": hashlib.sha256(data).hexdigest()}
        if image_max_dimension is not None or image_padding != 0:
            prepared = claude_image(image, image_max_dimension, image_padding)
            buffer = io.BytesIO()
            prepared.save(buffer, format="PNG")
            data = buffer.getvalue()
            items[identifier]["claude_sha256"] = hashlib.sha256(data).hexdigest()
        encoded = base64.b64encode(data).decode("ascii")
        estimated_bytes += len(encoded) + 1024
        if estimated_bytes > 250_000_000:
            raise ValueError("Batch is too large; prepare fewer images in a separate run")
        batch_requests.append({
            "custom_id": identifier,
            "params": {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": encoded,
                    }},
                    {"type": "text", "text": PROMPT},
                ]}],
            },
        })
    payload = json.dumps({"requests": batch_requests}).encode("utf-8")
    if len(payload) > 256_000_000:
        raise ValueError("Batch exceeds the API's 256 MB request limit")
    # A failed or interrupted POST may still have created a billable batch.
    manifest = {"batch_id": None, "model": model, "items": items,
                "image_preprocessing": {"max_dimension": image_max_dimension, "padding": image_padding}}
    write_json(manifest_path, manifest)
    response = requests.post(API_URL, headers={**headers, "content-type": "application/json"},
                             data=payload, timeout=120)
    response.raise_for_status()
    batch_id = response.json()["id"]
    if not isinstance(batch_id, str) or not re.fullmatch(r"msgbatch_[A-Za-z0-9_-]+", batch_id):
        raise ValueError("Invalid batch ID in Claude response; check the Claude Console")
    manifest["batch_id"] = batch_id
    write_json(manifest_path, manifest)
    return batch_id


def submit_merged_batch(run_dir: Path, api_key: str, model: str, max_tokens: int = 1024,
                        workspace_id: str | None = None, image_max_dimension: int = 1568,
                        image_max_height: int | None = None) -> str:
    """Submit one request per merged image, applying the configured image size limits."""
    _validate_image_options(image_max_dimension, 0)
    if image_max_height is not None and (
        not isinstance(image_max_height, int) or isinstance(image_max_height, bool) or image_max_height < 1
    ):
        raise ValueError("image_max_height must be a positive whole number")
    manifest_path = run_dir / "merged_batch.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Merged batch manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    line_count = _validate_lines_per_group(manifest.get("lines_per_group", 10))
    if manifest.get("batch_id"):
        raise FileExistsError("This merged batch is already submitted; do not resubmit it")
    if not manifest.get("groups"):
        raise ValueError("No generated batch groups found")
    if len(manifest["groups"]) > 100_000:
        raise ValueError("Claude batches allow at most 100,000 requests")

    batch_requests = []
    estimated_bytes = 0
    for index, group in enumerate(manifest["groups"], 1):
        main_path = run_dir / group["main_image"]
        if not main_path.is_file():
            raise FileNotFoundError(f"Merged image not found: {main_path}")
        if hashlib.sha256(main_path.read_bytes()).hexdigest() != group["main_sha256"]:
            raise ValueError(f"Merged image changed since preparation: {main_path}")
        image = claude_image(main_path, max_dimension=image_max_dimension, padding=0,
                             max_height=image_max_height)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        estimated_bytes += len(encoded) + 1024
        if estimated_bytes > 250_000_000:
            raise ValueError("Batch is too large; prepare fewer groups")
        batch_requests.append({
            "custom_id": f"group_{index:06d}",
            "params": {
                "model": model,
                "max_tokens": max_tokens,
                "tools": [MERGED_TOOL],
                "tool_choice": {"type": "tool", "name": MERGED_TOOL["name"]},
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": "image/png", "data": encoded,
                    }},
                    {"type": "text", "text": (
                        _merged_prompt(line_count, numbered_lines=manifest.get("numbered_lines") is True)
                    )},
                ]}],
            },
        })

    payload = json.dumps({"requests": batch_requests}).encode("utf-8")
    if len(payload) > 256_000_000:
        raise ValueError("Batch exceeds the API's 256 MB request limit")
    manifest["image_preprocessing"] = {"max_dimension": image_max_dimension, "padding": 0}
    if image_max_height is not None:
        manifest["image_preprocessing"]["max_height"] = image_max_height
    manifest["batch_id"] = None
    write_json(manifest_path, manifest)
    response = requests.post(
        API_URL,
        headers={**_headers(api_key, workspace_id), "content-type": "application/json"},
        data=payload,
        timeout=120,
    )
    response.raise_for_status()
    batch_id = response.json()["id"]
    if not isinstance(batch_id, str) or not re.fullmatch(r"msgbatch_[A-Za-z0-9_-]+", batch_id):
        raise ValueError("Invalid batch ID in Claude response; check the Claude Console")
    manifest["batch_id"] = batch_id
    write_json(manifest_path, manifest)
    return batch_id


def _load_batch(run_dir: Path) -> tuple[str, dict]:
    manifest = json.loads((run_dir / "batch.json").read_text(encoding="utf-8"))
    batch_id = manifest["batch_id"]
    if not isinstance(batch_id, str) or not re.fullmatch(r"msgbatch_[A-Za-z0-9_-]+", batch_id):
        raise ValueError("No valid batch ID recorded; check the Claude Console before retrying")
    return batch_id, manifest["items"]


def batch_status(run_dir: Path, api_key: str, workspace_id: str | None = None) -> dict:
    batch_id, _ = _load_batch(run_dir)
    response = requests.get(f"{API_URL}/{batch_id}", headers=_headers(api_key, workspace_id), timeout=120)
    response.raise_for_status()
    return response.json()


def _load_merged_batch(run_dir: Path) -> tuple[str, dict]:
    manifest_path = run_dir / "merged_batch.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    batch_id = manifest.get("batch_id")
    if not isinstance(batch_id, str) or not re.fullmatch(r"msgbatch_[A-Za-z0-9_-]+", batch_id):
        raise ValueError("No valid batch ID recorded; check the Claude Console")
    return batch_id, manifest


def merged_batch_status(run_dir: Path, api_key: str, workspace_id: str | None = None) -> dict:
    batch_id, _ = _load_merged_batch(run_dir)
    response = requests.get(f"{API_URL}/{batch_id}", headers=_headers(api_key, workspace_id), timeout=120)
    response.raise_for_status()
    return response.json()


def download_merged_results(run_dir: Path, api_key: str, workspace_id: str | None = None) -> Path:
    batch_id, _ = _load_merged_batch(run_dir)
    status = merged_batch_status(run_dir, api_key, workspace_id)
    if status["processing_status"] != "ended":
        raise ValueError(f"Batch is not finished: {status['processing_status']}")
    destination = run_dir / "merged_results.jsonl"
    temporary = run_dir / "merged_results.jsonl.part"
    with requests.get(f"{API_URL}/{batch_id}/results", headers=_headers(api_key, workspace_id),
                      timeout=120, stream=True) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=65536):
                handle.write(chunk)
    temporary.replace(destination)
    return destination


def download_results(run_dir: Path, api_key: str, workspace_id: str | None = None) -> Path:
    """Download completed JSONL results, retaining them for repeatable imports."""
    batch_id, _ = _load_batch(run_dir)
    status = batch_status(run_dir, api_key, workspace_id)
    if status["processing_status"] != "ended":
        raise ValueError(f"Batch is not finished: {status['processing_status']}")
    destination = run_dir / "results.jsonl"
    temporary = run_dir / "results.jsonl.part"
    with requests.get(f"{API_URL}/{batch_id}/results", headers=_headers(api_key, workspace_id),
                      timeout=120, stream=True) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=65536):
                handle.write(chunk)
    temporary.replace(destination)
    return destination


def token_usage(results_path: Path) -> tuple[int, int, int, int]:
    """Total reported non-cached input and output tokens, including rejected transcriptions."""
    input_tokens = output_tokens = reported = missing = 0
    with results_path.open(encoding="utf-8") as handle:
        for line in handle:
            result = json.loads(line)["result"]
            usage = result.get("message", {}).get("usage", {})
            input_count = usage.get("input_tokens")
            output_count = usage.get("output_tokens")
            if (not isinstance(input_count, int) or isinstance(input_count, bool) or input_count < 0
                    or not isinstance(output_count, int) or isinstance(output_count, bool) or output_count < 0):
                missing += 1
                continue
            input_tokens += input_count
            output_tokens += output_count
            reported += 1
    return input_tokens, output_tokens, reported, missing


def import_results(run_dir: Path, output: Path) -> tuple[int, list[str]]:
    """Import validated successes; return errors for failed or invalid requests."""
    _, items = _load_batch(run_dir)
    results = {}
    with (run_dir / "results.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            result = json.loads(line)
            identifier = result["custom_id"]
            if identifier not in items or identifier in results:
                raise ValueError(f"Unexpected or duplicate result ID: {identifier}")
            results[identifier] = result["result"]
    if results.keys() != items.keys():
        raise ValueError(f"Missing result IDs: {sorted(items.keys() - results.keys())}")
    saved = 0
    errors = []
    output.mkdir(parents=True, exist_ok=True)
    for identifier, item in items.items():
        result = results[identifier]
        if result["type"] != "succeeded":
            errors.append(f"{identifier} ({item['stem']}): {result}")
            continue
        message = result["message"]
        if message.get("stop_reason") != "end_turn":
            errors.append(f"{identifier} ({item['stem']}): stop reason {message.get('stop_reason')}")
            continue
        blocks = [block["text"] for block in message["content"] if block["type"] == "text"]
        try:
            if len(blocks) != 1:
                raise ValueError("Expected exactly one text block")
            text = normalized(blocks[0])
        except ValueError as exc:
            errors.append(f"{identifier} ({item['stem']}): {exc}")
            continue
        image = run_dir / "images" / f"{item['stem']}.png"
        data = image.read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError(f"Prepared image changed since submission: {image}")
        record = read_review_record(output, item["stem"])
        if record is not None:
            if record["image_sha256"] != item["sha256"]:
                raise ValueError(f"Reviewed image differs from submitted image: {item['stem']}")
            continue
        image_path = output / image.name
        text_path = output / f"{item['stem']}.gt.txt"
        if image_path.exists() or text_path.exists():
            if (image_path.is_file() and text_path.is_file() and image_path.read_bytes() == data
                    and text_path.read_text(encoding="utf-8") == text + "\n"):
                continue
            raise FileExistsError(f"Existing or incomplete pair differs: {item['stem']}")
        with image_path.open("xb") as handle:
            handle.write(data)
        with text_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text + "\n")
        saved += 1
    return saved, errors


def _parse_merged_lines(text: str, line_count: int = 10) -> tuple[dict[int, str], list[str]]:
    """Parse identifiable lines, reporting invalid or missing transcriptions."""
    raw = text.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Response is not valid JSON: {exc}") from exc
    return _validate_merged_payload(payload, line_count)


def _validate_merged_payload(payload: object, line_count: int = 10) -> tuple[dict[int, str], list[str]]:
    entries = payload.get("lines") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("Response must contain a lines array")
    result: dict[int, str] = {}
    errors: list[str] = []
    seen: set[int] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Every line must be a JSON object")
        identifier = entry.get("id")
        text_value = entry.get("text")
        if not isinstance(identifier, int) or isinstance(identifier, bool):
            raise ValueError("Every line must have an integer id")
        if identifier < 1 or identifier > line_count or identifier in seen:
            raise ValueError(f"Unexpected or duplicate line ID: {identifier}")
        seen.add(identifier)
        if not isinstance(text_value, str):
            errors.append(f"Invalid transcription for line {identifier}: text must be a string")
            continue
        try:
            result[identifier] = normalized(text_value)
        except ValueError as exc:
            errors.append(f"Invalid transcription for line {identifier}: {exc}")
    errors.extend(
        f"Missing transcription for line {identifier}"
        for identifier in sorted(set(range(1, line_count + 1)) - seen)
    )
    return result, errors


def parse_merged_response(text: str) -> dict[int, str]:
    """Parse and validate all 10 lines of a legacy unnumbered image."""
    result, errors = _parse_merged_lines(text)
    if errors:
        raise ValueError(errors[0])
    return result


def import_merged_results(run_dir: Path, output: Path) -> tuple[int, list[str]]:
    """Import transcriptions from each merged Claude result as Tesseract pairs."""
    _, manifest = _load_merged_batch(run_dir)
    line_count = _validate_lines_per_group(manifest.get("lines_per_group", 10))
    results: dict[str, dict] = {}
    results_path = run_dir / "merged_results.jsonl"
    if not results_path.is_file():
        raise FileNotFoundError(f"Merged results not found: {results_path}")
    with results_path.open(encoding="utf-8") as handle:
        for line in handle:
            result = json.loads(line)
            identifier = result["custom_id"]
            if identifier in results:
                raise ValueError(f"Duplicate result ID: {identifier}")
            results[identifier] = result["result"]

    expected = {f"group_{index:06d}" for index in range(1, len(manifest["groups"]) + 1)}
    unexpected = set(results) - expected
    if unexpected:
        raise ValueError(f"Unexpected result IDs: {sorted(unexpected)}")

    saved = 0
    errors = [f"{identifier}: missing batch result" for identifier in sorted(expected - set(results))]
    output.mkdir(parents=True, exist_ok=True)
    for index, group in enumerate(manifest["groups"], 1):
        identifier = f"group_{index:06d}"
        stem = group["stem"]
        if identifier not in results:
            continue
        result = results[identifier]
        if result["type"] != "succeeded":
            errors.append(f"{identifier} ({stem}): {result}")
            continue
        message = result["message"]
        if message.get("stop_reason") not in {"end_turn", "tool_use"}:
            errors.append(f"{identifier} ({stem}): stop reason {message.get('stop_reason')}")
            continue
        try:
            tool_blocks = [
                block for block in message["content"]
                if block["type"] == "tool_use" and block.get("name") == MERGED_TOOL["name"]
            ]
            text_blocks = [block["text"] for block in message["content"] if block["type"] == "text"]
            if len(tool_blocks) == 1 and not text_blocks:
                payload = tool_blocks[0].get("input")
            elif not tool_blocks and len(text_blocks) == 1:
                payload = json.loads(text_blocks[0])
            else:
                raise ValueError("Expected exactly one transcription tool-use or JSON text block")
            if manifest.get("numbered_lines") is True:
                transcriptions, line_errors = _validate_merged_payload(payload, line_count)
                errors.extend(f"{identifier} ({stem}): {error}" for error in line_errors)
            else:
                if tool_blocks:
                    transcriptions, line_errors = _validate_merged_payload(payload, line_count)
                    if line_errors:
                        raise ValueError(line_errors[0])
                else:
                    transcriptions, line_errors = _parse_merged_lines(text_blocks[0], line_count)
                    if line_errors:
                        raise ValueError(line_errors[0])
        except ValueError as exc:
            errors.append(f"{identifier} ({stem}): {exc}")
            continue

        for line_info in group["lines"]:
            line_id = line_info["id"]
            if line_id not in transcriptions:
                continue
            line_path = run_dir / line_info["path"]
            if not line_path.is_file():
                raise FileNotFoundError(f"Prepared line image not found: {line_path}")
            if hashlib.sha256(line_path.read_bytes()).hexdigest() != line_info["sha256"]:
                raise ValueError(f"Prepared line image changed: {line_path}")
            record = read_review_record(output, line_info["stem"])
            if record is not None:
                if record["image_sha256"] != line_info["sha256"]:
                    raise ValueError(f"Reviewed image differs from submitted image: {line_info['stem']}")
                continue
            image_path = output / f"{line_info['stem']}.png"
            text_path = output / f"{line_info['stem']}.gt.txt"
            text = transcriptions[line_id]
            if image_path.exists() or text_path.exists():
                if (image_path.is_file() and text_path.is_file()
                        and image_path.read_bytes() == line_path.read_bytes()
                        and text_path.read_text(encoding="utf-8") == text + "\n"):
                    continue
                raise FileExistsError(f"Existing or incomplete pair differs: {line_info['stem']}")
            with image_path.open("xb") as handle:
                handle.write(line_path.read_bytes())
            with text_path.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(text + "\n")
            saved += 1
    return saved, errors
