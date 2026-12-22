"""Prepare line images and process Claude Message Batch results."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile

import requests
from PIL import Image, ImageOps

from data_generation.common import normalized, write_json
import pymupdf
from openai import OpenAI
from PIL import Image

from data_generation.common import normalized
from data_generation.label_helpers import extract_lines
from data_generation.split_dataset import source_id



API_URL = "https://api.anthropic.com/v1/messages/batches"
PROMPT = (
    "Transcribe this Tamil line exactly as printed. Preserve punctuation and spacing. "
    "Return only the transcription on a single line, without commentary. Do not invent missing text."
)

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


def claude_image(path: Path, max_dimension: int | None, padding: int) -> Image.Image:
    """Prepare a separate, proportionally resized image with a white border."""
    _validate_image_options(max_dimension, padding)
    with Image.open(path) as source:
        image = source.convert("L")
    if max_dimension is not None:
        inner = max_dimension - 2 * padding
        image.thumbnail((inner, inner), Image.Resampling.LANCZOS)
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
