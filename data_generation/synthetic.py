"""Synthetic lines: corpus, font profiles (RAQM shaping + feature checks), and data/s_* rendering."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import random
import re
import sys

from fontTools.ttLib import TTFont
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps, features

from .common import (DIAGNOSTICS, IMAGE_SUFFIXES, PROBES, ROOT, SYNTHETIC_PREFIX, digest, normalized,
                     write_json)


def starter_corpus() -> list[str]:
    subjects = (
        "மாலை நேரத்தில்", "காலை நேரத்தில்", "மழை நின்ற பிறகு", "விழா முடிந்த பிறகு",
        "பள்ளி திறந்த போது", "பழைய நூலகத்தில்", "கடற்கரை அருகில்", "திண்ணை அருகில்",
        "அறையில் அமர்ந்து", "நாளை நடைபெறும் விழாவில்", "மலை அடிவாரத்தில்", "நகரின் எல்லையில்",
    )
    actors = ("மாணவன்", "மாணவி", "ஆசிரியர்", "கலைஞர்", "நண்பன்", "அண்ணன்",
              "தந்தை", "தாய்", "இளைஞன்", "கவிஞர்", "விருந்தினர்", "சிறுவன்")
    actions = ("பழைய நூலை வாசித்தார்", "கதையை எடுத்துரைத்தார்", "நல்ல செய்தியை பகிர்ந்தார்",
               "புதிய பாடலை பாடினார்", "கலை நிகழ்ச்சியை பார்த்தார்", "பணிகளை முடித்தார்",
               "கடிதத்தை எழுதினார்", "மணல் சிற்பத்தை பார்த்தார்", "விளக்கை ஏற்றினார்",
               "துணிகளை அடுக்கினார்", "எழுத்து வடிவங்களை ஆராய்ந்தார்", "மரங்களை நட்டார்")
    sentences = [f"{s} {a} {v}." for s in subjects for a in actors for v in actions]
    return sentences + list(DIAGNOSTICS)


def load_corpus(corpus: Path | None) -> list[str]:
    """Normalized corpus lines; the built-in starter corpus when ``corpus`` is None."""
    if corpus is None:
        return starter_corpus()
    return [normalized(t) for t in corpus.read_text(encoding="utf-8-sig").splitlines() if t.strip()]


@dataclass(frozen=True)
class Profile:
    name: str
    font: Path
    features: tuple[str, ...]
    category: str


def load_profiles(path: Path, base_dir: Path = ROOT) -> list[Profile]:
    """Load profiles; relative font paths are resolved against ``base_dir`` (repo root)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Profiles must be a nonempty JSON array.")
    profiles: list[Profile] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Each font profile must be an object.")
        name, font, category = (item.get(k) for k in ("name", "font", "category"))
        tags = item.get("features")
        if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name)
                or not isinstance(font, str) or not isinstance(category, str)
                or category not in ("modern", "historical", "archival")
                or not isinstance(tags, list)
                or any(not isinstance(t, str) or not re.fullmatch(r"-?[a-z0-9]{4}", t) for t in tags)):
            raise ValueError(f"Invalid font profile: {item!r}")
        font_path = Path(font)
        if not font_path.is_absolute():
            font_path = base_dir / font_path
        if not font_path.is_file():
            raise FileNotFoundError(f"Font missing: {font_path}. Run setup first.")
        profiles.append(Profile(name, font_path, tuple(tags), category))
    if len({p.name for p in profiles}) != len(profiles):
        raise ValueError("Font profile names must be unique.")
    return profiles


def render(text: str, profile: Profile, size: int = 48) -> Image.Image:
    if not features.check("raqm"):
        raise RuntimeError("Pillow requires RAQM/HarfBuzz for Tamil shaping. No unshaped fallback is allowed.")
    font = ImageFont.truetype(str(profile.font), size, layout_engine=ImageFont.Layout.RAQM)
    kwargs = {"font": font, "direction": "ltr", "language": "ta", "features": list(profile.features)}
    left, top, right, bottom = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, **kwargs)
    margin = max(12, size // 3)
    image = Image.new("L", (right - left + margin * 2, bottom - top + margin * 2), 255)
    ImageDraw.Draw(image).text((margin - left, margin - top), text, fill=0, **kwargs)
    if ImageOps.invert(image).getbbox() is None:
        raise ValueError(f"Font rendered no ink: {profile.name}")
    return image


def pixel_changes(a: Image.Image, b: Image.Image) -> int:
    size = (max(a.width, b.width), max(a.height, b.height))
    images = []
    for image in (a, b):
        padded = Image.new("L", size, 255)
        padded.paste(image, (0, 0))
        images.append(padded)
    return sum(count for value, count in enumerate(ImageChops.difference(*images).histogram()) if value)


def verify_profiles(profiles: list[Profile], out: Path, texts: list[str]) -> None:
    report: dict[str, object] = {}
    for profile in profiles:
        with TTFont(profile.font) as font:
            cmap = font.getBestCmap()
            if cmap is None:
                raise ValueError(f"Font has no Unicode cmap: {profile.font}")
            missing = sorted({c for text in texts for c in text if not c.isspace() and ord(c) not in cmap})
            if missing:
                raise ValueError(f"{profile.name} lacks corpus characters: {missing!r}. Font fallback is forbidden.")
            tags = {r.FeatureTag for r in font["GSUB"].table.FeatureList.FeatureRecord} if "GSUB" in font else set()
            enabled = [t for t in profile.features if not t.startswith("-")]
            if any(t not in tags for t in enabled):
                raise ValueError(f"{profile.name}: enabled features absent from GSUB: {enabled}")
        off = Profile(profile.name, profile.font, tuple("-" + t for t in enabled), profile.category)
        changes = {t: pixel_changes(render(t, off, 64), render(t, profile, 64)) for t in PROBES}
        if profile.category == "historical" and (not enabled or not any(changes.values())):
            raise ValueError(f"{profile.name}: historical features change no probe pixels; refusing mislabeled data.")
        report[profile.name] = {"font_sha256": digest(profile.font.read_bytes()),
                                "features": profile.features, "category": profile.category,
                                "changed_pixels_by_cluster": changes,
                                "note": "Pixel changes prove alternates, not historical authenticity; inspect specimens."}
        rows = []
        for t in PROBES:
            a, b = render(t, off, 64), render(t, profile, 64)
            row = Image.new("L", (400, max(a.height, b.height) + 8), 255)
            row.paste(a, (0, 0))
            row.paste(b, (200, 0))
            rows.append(row)
        sheet = Image.new("L", (400, sum(r.height for r in rows)), 255)
        y = 0
        for row in rows:
            sheet.paste(row, (0, y))
            y += row.height
        sheet.save(out / f"probe_{profile.name}.png")
    write_json(out / "font_probe.json", report)


DEFAULT_FONT_SIZES = (40, 48, 56)
META_DIR = "meta"


def augment(image: Image.Image, rng: random.Random, variant: int,
            rotation_deg: float = 0.6, blur_range: tuple[float, float] = (0.1, 0.45)) -> Image.Image:
    if variant == 0:
        return image
    image = image.rotate(rng.uniform(-rotation_deg, rotation_deg), resample=Image.Resampling.BICUBIC,
                         expand=True, fillcolor=255)
    image = image.filter(ImageFilter.GaussianBlur(rng.uniform(*blur_range)))
    pixels = bytearray(image.tobytes())
    for _ in range(max(1, len(pixels) // 1200)):
        pos = rng.randrange(len(pixels))
        pixels[pos] = rng.randrange(100, 220)
    return Image.frombytes("L", image.size, bytes(pixels))


def synthetic_files(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        return []
    suffixes = (".gt.txt", *IMAGE_SUFFIXES)
    return sorted(p for p in data_dir.iterdir()
                  if p.is_file() and p.name.startswith(SYNTHETIC_PREFIX) and p.name.endswith(suffixes))


def remove_synthetic(data_dir: Path) -> int:
    """Delete every ``s_*`` line pair and the synthetic metadata; labelled ``l_*`` files are untouched."""
    files = synthetic_files(data_dir)
    for path in files:
        path.unlink()
    meta = data_dir / META_DIR
    for path in [meta / "synthetic.json", meta / "font_probe.json", *meta.glob("probe_*.png")]:
        if path.is_file():
            path.unlink()
    return len(files)


def generate(data_dir: Path, corpus: Path | None, profiles_path: Path, lines: int,
             variants: int, seed: int,
             font_sizes: tuple[int, ...] = DEFAULT_FONT_SIZES,
             rotation_deg: float = 0.6,
             blur_range: tuple[float, float] = (0.1, 0.45),
             overwrite: bool = False) -> int:
    if lines < 10 or variants < 1:
        raise ValueError("--lines must be >=10 and --variants >=1.")
    if not font_sizes:
        raise ValueError("At least one font size is required.")
    existing = [p for p in synthetic_files(data_dir) if p.name.endswith(".gt.txt")]
    if existing and not overwrite:
        raise ValueError(f"{data_dir} already holds {len(existing)} synthetic lines; "
                         "pass --overwrite to replace them (labelled l_* files are kept).")
    texts = sorted(set(load_corpus(corpus)))
    if corpus is None:
        texts = [text for text in texts if text not in DIAGNOSTICS]
    random.Random(seed).shuffle(texts)
    available = len(texts) + (len(DIAGNOSTICS) if corpus is None else 0)
    if lines > available:
        raise ValueError(f"Requested {lines} unique lines; corpus only has {len(texts)}. Supply a larger --corpus.")
    texts = texts[:lines - len(DIAGNOSTICS)] + list(DIAGNOSTICS) if corpus is None else texts[:lines]
    profiles = load_profiles(profiles_path)
    if existing:
        print(f"Removed {remove_synthetic(data_dir)} existing synthetic files.")
    meta = data_dir / META_DIR
    meta.mkdir(parents=True, exist_ok=True)
    verify_profiles(profiles, meta, texts)
    count = 0
    for text in sorted(texts):
        text_hash = digest(text.encode("utf-8"))
        for profile in profiles:
            for variant in range(variants):
                identifier = f"{text_hash[:16]}_{profile.name}_{variant}"
                # Seed on the unprefixed id so images match datasets made before the s_ prefix.
                rng = random.Random(f"{seed}:{identifier}")
                image = augment(render(text, profile, rng.choice(tuple(font_sizes))), rng, variant,
                                rotation_deg, blur_range)
                base = data_dir / (SYNTHETIC_PREFIX + identifier)
                image.save(base.with_suffix(".png"), dpi=(300, 300))
                base.with_suffix(".gt.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
                count += 1
    write_json(meta / "synthetic.json", {"seed": seed, "unique_lines": lines, "variants": variants,
                                         "line_pairs": count,
                                         "font_sizes": list(font_sizes),
                                         "augment": {"rotation_deg": rotation_deg, "blur_range": list(blur_range)},
                                         "profiles": str(profiles_path.resolve()),
                                         "corpus": str(corpus.resolve()) if corpus is not None else "built-in original starter",
                                         "corpus_sha256": digest(corpus.read_bytes()) if corpus is not None else None,
                                         "python": sys.version,
                                         "packages": {p: version(p) for p in ("Pillow", "fonttools", "regex")},
                                         "target_occurrences": {t: sum(text.count(t) for text in texts)
                                                                for t in PROBES},
                                         "diagnostic_lines": list(DIAGNOSTICS) if corpus is None else []})
    print(f"Generated {count} synthetic line pairs in {data_dir} ({SYNTHETIC_PREFIX}*).")
    return count
