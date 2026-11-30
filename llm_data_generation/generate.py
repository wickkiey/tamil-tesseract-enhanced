"""PDF line extraction and batched vision transcription for the notebook."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from typing import Iterator

import pymupdf
from openai import OpenAI
from PIL import Image

from data_generation.common import normalized
from data_generation.label_helpers import extract_lines
from data_generation.split_dataset import source_id


@dataclass
class Line:
    stem: str
    image: Image.Image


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


def transcribe(client: OpenAI, model: str, lines: list[Line]) -> dict[str, str]:
    """Send multiple line images in one request; validate every returned ID and text."""
    if not lines:
        raise ValueError("At least one line image is required")
    if len({line.stem for line in lines}) != len(lines):
        raise ValueError("Line IDs must be unique")
    content = [{
        "type": "text",
        "text": (
            "Transcribe each Tamil line image exactly as printed. Preserve punctuation and spacing. "
            'Return only JSON: {"lines":[{"id":"the image ID","text":"transcription"}]}. '
            "Return one item per image, using its exact ID. Do not invent missing text."
        ),
    }]
    for line in lines:
        buffer = io.BytesIO()
        line.image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        content.extend([
            {"type": "text", "text": f"Image ID: {line.stem}"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
        ])
    response = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": content}], temperature=1
    )
    usage = response.usage
    if usage is None:
        print("Token usage unavailable from this provider")
    else:
        print(f"Input tokens: {usage.prompt_tokens}; output tokens: {usage.completion_tokens}")
    if not response.choices:
        raise ValueError("The model returned no choices")
    choice = response.choices[0]
    if choice.finish_reason != "stop":
        raise ValueError(f"The model did not complete its response: {choice.finish_reason}")
    raw = choice.message.content
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("The model returned no text")
    raw = raw.strip()
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model response is not valid JSON: {exc}") from exc
    entries = parsed.get("lines") if isinstance(parsed, dict) else None
    if not isinstance(entries, list):
        raise ValueError("Model response must contain a 'lines' array")
    expected = {line.stem for line in lines}
    result: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not isinstance(entry.get("text"), str):
            raise ValueError("Every response item must have string id and text fields")
        identifier = entry["id"]
        if identifier not in expected or identifier in result:
            raise ValueError(f"Unexpected or duplicate response ID: {identifier}")
        try:
            result[identifier] = normalized(entry["text"])
        except ValueError as exc:
            raise ValueError(f"Invalid transcription for {identifier}: {exc}") from exc
    if result.keys() != expected:
        raise ValueError(f"Missing response IDs: {sorted(expected - result.keys())}")
    return result


def save_batch(lines: list[Line], texts: dict[str, str], output: Path, dpi: int = 300) -> None:
    """Save new pairs only; existing files are never replaced."""
    output.mkdir(parents=True, exist_ok=True)
    for line in lines:
        image_path = output / f"{line.stem}.png"
        text_path = output / f"{line.stem}.gt.txt"
        if image_path.exists() or text_path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing or incomplete pair: {line.stem}")
    for line in lines:
        image_path = output / f"{line.stem}.png"
        text_path = output / f"{line.stem}.gt.txt"
        with image_path.open("xb") as image_file:
            line.image.save(image_file, format="PNG", dpi=(dpi, dpi))
        with text_path.open("x", encoding="utf-8", newline="\n") as text_file:
            text_file.write(texts[line.stem] + "\n")


def generate_dataset(client: OpenAI, model: str, pdf_folder: Path, output: Path,
                     batch_size: int = 4, dpi: int = 300, start_page: int = 1) -> None:
    """Transcribe new crops in batches and skip existing complete pairs."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    batch: list[Line] = []
    seen: set[str] = set()
    saved = skipped = 0
    for line in pdf_lines(pdf_folder, dpi, start_page):
        if line.stem in seen:
            skipped += 1
            continue
        seen.add(line.stem)
        image_exists = (output / f"{line.stem}.png").exists()
        text_exists = (output / f"{line.stem}.gt.txt").exists()
        if image_exists != text_exists:
            raise FileExistsError(f"Incomplete pair for {line.stem}; resolve it before retrying")
        if image_exists:
            skipped += 1
            continue
        batch.append(line)
        if len(batch) == batch_size:
            save_batch(batch, transcribe(client, model, batch), output, dpi)
            saved += len(batch)
            print(f"Saved {saved} line(s)")
            batch = []
    if batch:
        save_batch(batch, transcribe(client, model, batch), output, dpi)
        saved += len(batch)
    if not saved and not skipped:
        raise ValueError(f"No line images detected in PDFs in {pdf_folder}")
    print(f"Finished: {saved} saved, {skipped} existing pairs skipped")
