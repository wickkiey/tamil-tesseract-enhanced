"""Generate a local image-size and sample Haiku 5.5 batch cost report."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from PIL import Image

from llm_data_generation.claude_batch import claude_image

REPORT_NAME = "batch_report.xlsx"
PRICE_SOURCE = "https://platform.claude.com/docs/en/models/haiku-5-5/overview"
VISION_SOURCE = "https://platform.claude.com/docs/en/build-with-claude/vision-coordinates"


def _visual_tokens(width: int, height: int) -> int:
    return ((width + 27) // 28) * ((height + 27) // 28)


def _haiku_image_size(width: int, height: int) -> tuple[int, int]:
    """Estimate Haiku 5.5's high-resolution-tier server-side resize."""
    def fits(w: int, h: int) -> bool:
        return (w + 27) // 28 * 28 <= 2576 and (h + 27) // 28 * 28 <= 2576 and _visual_tokens(w, h) <= 4784

    if fits(width, height):
        return width, height
    if height > width:
        h, w = _haiku_image_size(height, width)
        return w, h
    low, high = 1, width
    while low + 1 < high:
        middle = (low + high) // 2
        short = max(round(middle * height / width), 1)
        if fits(middle, short):
            low = middle
        else:
            high = middle
    return low, max(round(low * height / width), 1)


def write_batch_report(run_dir: Path, manifest: dict, image_max_dimension: int,
                       image_max_height: int | None, prompt_tokens: int,
                       output_tokens: int) -> Path:
    """Write estimated submitted dimensions and an illustrative Haiku batch cost."""
    for name, value in (("prompt_tokens", prompt_tokens), ("output_tokens", output_tokens)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a nonnegative whole number")

    preprocessing = manifest.get("image_preprocessing")
    if preprocessing is not None:
        image_max_dimension = preprocessing["max_dimension"]
        image_max_height = preprocessing.get("max_height")

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Batch estimate"
    sheet.append([
        "Group ID", "Merged image path", "Source width", "Source height",
        "API width", "API height", "Est. Claude width", "Est. Claude height",
        "Est. image tokens", "Est. input tokens", "Sample output tokens",
    ])
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    sheet.freeze_panes = "C2"
    total_image = 0
    input_cost = 0.0
    output_cost = 0.0
    for index, group in enumerate(manifest["groups"], 1):
        path = run_dir / group["main_image"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != group["main_sha256"]:
            raise ValueError(f"Merged image changed since preparation: {path}")
        with Image.open(path) as source:
            source_width, source_height = source.size
        image = claude_image(path, image_max_dimension, 0, max_height=image_max_height)
        width, height = image.size
        claude_width, claude_height = _haiku_image_size(width, height)
        tokens = _visual_tokens(claude_width, claude_height)
        total_image += tokens
        rate_input, rate_output = (0.25, 1.25) if tokens + prompt_tokens > 100_000 else (0.05, 0.25)
        input_cost += (tokens + prompt_tokens) * rate_input / 1_000_000
        output_cost += output_tokens * rate_output / 1_000_000
        sheet.append([
            f"group_{index:06d}", str(path.resolve()), source_width, source_height,
            width, height, claude_width, claude_height, tokens, tokens + prompt_tokens, output_tokens,
        ])

    count = len(manifest["groups"])
    total_input = total_image + count * prompt_tokens
    total_output = count * output_tokens
    sheet.append([])
    for label, value in [
        ("Estimated image tokens", total_image),
        ("Estimated total input tokens", total_input),
        ("Sample total output tokens", total_output),
        ("Estimated input cost (USD)", input_cost),
        ("Sample output cost (USD)", output_cost),
        ("Sample total batch cost (USD)", input_cost + output_cost),
        ("Model", "Claude Haiku 5.5, direct Claude API, Batch, global"),
        ("Assumed prompt/tool tokens per request", prompt_tokens),
        ("Assumed output tokens per request (includes thinking)", output_tokens),
        ("Batch input rate (USD per million)", 0.05),
        ("Batch output rate (USD per million)", 0.25),
        ("Higher tier batch rates", ">100,000 input tokens/request: $0.25 input, $1.25 output per million"),
        ("Rate assumptions", "50% batch discount; no caching"),
        ("Image token estimate", "28x28 patches after estimated Haiku server-side resize"),
        ("Resize settings", f"Max dimension: {image_max_dimension}; max height: {image_max_height}"),
        ("Disclaimer", "Estimate only; prompt, thinking, output, pricing, and actual billing can vary."),
        ("Pricing source (checked 2026-12-28)", PRICE_SOURCE),
        ("Image token source (checked 2026-12-28)", VISION_SOURCE),
    ]:
        sheet.append([label, value])
    for row in sheet.iter_rows(min_row=count + 3, max_row=count + 8, min_col=2, max_col=2):
        if row[0].row >= count + 6:
            row[0].number_format = '$0.000000'
    for index, width in enumerate((42, 75, 15, 15, 13, 13, 19, 19, 19, 19, 22), 1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    sheet.auto_filter.ref = f"A1:K{count + 1}"

    report_path = run_dir / REPORT_NAME
    with tempfile.NamedTemporaryFile(suffix=".xlsx", dir=run_dir, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        workbook.save(temporary_path)
        os.replace(temporary_path, report_path)
    finally:
        workbook.close()
        if temporary_path.exists():
            temporary_path.unlink()
    return report_path
