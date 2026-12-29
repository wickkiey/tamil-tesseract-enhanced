"""Shared constants, helpers, TOML config loading, and asset setup (fonts + base model)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tomllib
from typing import Any
import unicodedata
import urllib.request
import zipfile


PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent  # repository root
SPLITS = ("train", "val", "test")

# Every line in the data folder is NAME.png|tif + NAME.gt.txt; the prefix tells its origin.
SYNTHETIC_PREFIX = "s_"
LABELLED_PREFIX = "l_"
LLM_PREFIX = "llm_"
IMAGE_SUFFIXES = (".png", ".tif")

TARGETS = {
    "ai": ("லை", "ளை", "ணை", "னை"),
    "nedil": ("ணா", "றா", "னா"),
    "older_i": ("கி", "கீ", "சி", "சீ", "தி", "தீ"),
}
PROBES = tuple(dict.fromkeys(t for group in TARGETS.values() for t in group)) + (
    "ணொ", "ணோ", "றொ", "றோ", "னொ", "னோ", "ஔ", "ஊ",
)
DIAGNOSTICS = (
    "ணா றா னா ணை லை ளை னை ணொ றொ னொ ணோ றோ னோ.",
    "ணோ றோ னோ ணொ றொ னொ ணை லை ளை னை ணா றா னா.",
    "ணை லை ளை னை ணா றா னா ணோ றோ னோ ணொ றொ னொ.",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


ZERO_WIDTH_NON_JOINER = "\u200c"


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace(ZERO_WIDTH_NON_JOINER, "").strip())
    if not text or any(unicodedata.category(c).startswith("C") for c in text):
        raise ValueError("Transcription must be a nonempty single line without control characters.")
    return text


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size == 0:
            raise ValueError(f"Empty asset: {destination}")
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Tamil-OCR-dataset/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def image_for(gt: Path) -> Path:
    """The single PNG/TIF that pairs with ``NAME.gt.txt``."""
    stem = gt.name.removesuffix(".gt.txt")
    images = [gt.with_name(stem + ext) for ext in IMAGE_SUFFIXES]
    images = [path for path in images if path.is_file()]
    if len(images) != 1:
        raise ValueError(f"Expected exactly one PNG or TIF for {gt}")
    return images[0]


DEFAULT_CONFIG = PACKAGE_DIR / "config.toml"


class Config:
    default_path = DEFAULT_CONFIG

    def __init__(self, data: dict[str, Any], source: Path) -> None:
        self.data = data
        self.source = source

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = (path or cls.default_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found: {path}")
        with path.open("rb") as handle:
            try:
                return cls(tomllib.load(handle), path)
            except tomllib.TOMLDecodeError as exc:
                raise ValueError(f"Invalid TOML in {path}: {exc}") from exc

    def get(self, section: str, key: str, override: Any = None) -> Any:
        """Command-line ``override`` wins; otherwise the config value."""
        if override is not None:
            return override
        try:
            return self.data[section][key]
        except KeyError:
            raise ValueError(f"Missing [{section}] {key} in {self.source}; pass it on the command line.") from None

    def path(self, section: str, key: str, override: Path | str | None = None) -> Path:
        value = self.get(section, key, override)
        if value == "":
            raise ValueError(f"[{section}] {key} is empty in {self.source}; set it or pass it on the command line.")
        resolved = Path(value)
        return resolved if resolved.is_absolute() else ROOT / resolved

    def optional_path(self, section: str, key: str, override: Path | str | None = None) -> Path | None:
        value = self.get(section, key, override)
        if value == "":
            return None
        resolved = Path(value)
        return resolved if resolved.is_absolute() else ROOT / resolved


def setup(assets_dir: Path = ROOT / "assets") -> None:
    fonts = assets_dir / "fonts"
    records: list[dict[str, str]] = []

    def rel(path: Path) -> str:
        try:
            return str(path.relative_to(assets_dir.parent))
        except ValueError:
            return str(path)

    for family in ("Sans", "Serif"):
        folder = f"noto{family.lower()}tamil"
        url = (f"https://raw.githubusercontent.com/google/fonts/main/ofl/{folder}/"
               f"Noto{family}Tamil%5Bwdth%2Cwght%5D.ttf")
        path = fonts / f"Noto{family}Tamil.ttf"
        download(url, path)
        download(f"https://raw.githubusercontent.com/google/fonts/main/ofl/{folder}/OFL.txt",
                 fonts / f"Noto{family}Tamil-OFL.txt")
        records.append({"file": rel(path), "url": url,
                        "sha256": digest(path.read_bytes()), "license": "SIL OFL 1.1"})
    for family, version in (("Korkai", "1_0_0_3"), ("Vaagai", "1_0_0_0")):
        url = f"https://tamilfontstudio.net/downloads/{family.lower()}_v{version}.zip"
        archive = fonts / f"{family.lower()}.zip"
        download(url, archive)
        with zipfile.ZipFile(archive) as package:
            for name, output in ((f"{family}-Regular.ttf", f"{family}-Regular.ttf"),
                                 ("OFL.txt", f"{family}-OFL.txt")):
                matches = [p for p in package.namelist() if Path(p).name == name]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {name} in {archive}, found {matches}")
                (fonts / output).write_bytes(package.read(matches[0]))
        path = fonts / f"{family}-Regular.ttf"
        records.append({"file": rel(path), "url": url,
                        "sha256": digest(path.read_bytes()), "license": "SIL OFL 1.1"})
    model = assets_dir / "models" / "tam.traineddata"
    url = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/tam.traineddata"
    download(url, model)
    records.append({"file": rel(model), "url": url,
                    "sha256": digest(model.read_bytes()), "license": "Apache 2.0"})
    download("https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/LICENSE",
             model.parent / "LICENSE")
    write_json(assets_dir / "provenance.json", records)
    print("Assets ready. Fonts are OFL-licensed; Tamil base model is from tessdata_best.")
