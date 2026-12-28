"""Shared settings for the Claude batch generation, submission, and import notebooks."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_FOLDER = ROOT / "input_pdfs"
RUN_DIR = ROOT / "runs" / "claude_generated_008"
OUTPUT_FOLDER = ROOT / "artifacts" / "claude-dataset"

GROUP_COUNT = 200
LINES_PER_GROUP = 5
DPI = 300
SEED = 42
LINE_GAP_PIXELS = 8  # Gap between line rows before API resizing.
MAX_LINE_HEIGHT = None  # Maximum crop height before merging; None keeps original sizes.

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 2048
WORKSPACE_ID = None
IMAGE_MAX_DIMENSION = 2000  # Maximum width or height submitted to the API.
IMAGE_MAX_HEIGHT = 1568  # Additional height limit, applied at submission.

REPORT_PROMPT_TOKENS = 700  # Sample prompt/tool overhead per request.
REPORT_OUTPUT_TOKENS = 400  # Sample output, including thinking, per request.
