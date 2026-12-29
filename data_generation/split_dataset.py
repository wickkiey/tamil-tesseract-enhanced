"""Build train/val/test datasets from synthetic, labelled and LLM-generated line pairs.

The output is the format ``python -m train`` consumes: ``<output>/<split>/<name>.png|.gt.txt``
plus ``manifest.json``. Splits are leakage-safe and stable as the data folder grows:

* lines sharing a transcription, an identical image, or (for labelled lines) a page are grouped
  and always land in the same split;
* each group's split comes from a seeded hash of the group, so adding new lines never moves
  existing groups between splits;
* the three built-in diagnostic lines are pinned to train, val and test respectively.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil

from .common import (DIAGNOSTICS, LABELLED_PREFIX, LLM_PREFIX, SPLITS, SYNTHETIC_PREFIX, digest, image_for,
                     normalized, write_json)

SOURCE_PATTERN = re.compile(r"[A-Za-z0-9-]+")
_LABEL_STEM = re.compile(r"(?:l_|llm_)([A-Za-z0-9-]+)_(.+)")
_PAGE = re.compile(r"(p\d+)_")


def source_id(value: str) -> str:
    """A safe source id (letters, digits, hyphens) derived from e.g. a PDF file name."""
    cleaned = re.sub(r"[^A-Za-z0-9-]+", "-", value).strip("-")
    return cleaned or "book"


def validate_source(source: str) -> str:
    if not SOURCE_PATTERN.fullmatch(source):
        raise ValueError(f"Invalid source id {source!r}: use only letters, digits and hyphens.")
    return source


def label_stem(source: str, page: int, line: int) -> str:
    """``l_<source>_p001_l002`` for 1-based page and line numbers."""
    return f"{LABELLED_PREFIX}{validate_source(source)}_p{page:03d}_l{line:03d}"


def parse_label_stem(stem: str) -> tuple[str, str]:
    """Return (source, group). Lines on the same page share a group so they never span splits."""
    match = _LABEL_STEM.fullmatch(stem)
    if match is None:
        raise ValueError(f"Line file name must look like l_<source>_<name> or llm_<source>_<name>: {stem}")
    source, rest = match.groups()
    page = _PAGE.match(rest)
    return source, f"{source}_{page.group(1) if page else rest}"


KINDS = ("synthetic", "labelled", "llm")
DEFAULT_KINDS = ("synthetic", "labelled")
_SYNTHETIC_STEM = re.compile(r"s_([0-9a-f]{16})_([A-Za-z0-9_-]+)_(\d+)")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image: str
    gt: str
    split: str
    source_id: str
    profile: str
    category: str
    kind: str
    text_sha256: str
    image_sha256: str


def save_manifest(dataset: Path, samples: list[Sample]) -> None:
    write_json(dataset / "manifest.json", [asdict(s) for s in samples])


def load_manifest(dataset: Path) -> list[Sample]:
    raw = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Dataset manifest must be a nonempty array.")
    samples = []
    for item in raw:
        if not isinstance(item, dict) or any(not isinstance(item.get(k), str) for k in Sample.__annotations__):
            raise ValueError(f"Invalid sample record: {item!r}")
        samples.append(Sample(**{k: item[k] for k in Sample.__annotations__}))
    ids: set[str] = set()
    group_splits: dict[tuple[str, str], str] = {}
    for sample in samples:
        if sample.sample_id in ids or sample.split not in SPLITS or sample.kind not in ("synthetic", "real"):
            raise ValueError(f"Duplicate ID, invalid split, or kind: {sample.sample_id}")
        ids.add(sample.sample_id)
        for rel in (sample.image, sample.gt):
            path = (dataset / rel).resolve()
            if not path.is_relative_to(dataset.resolve()) or not path.is_file():
                raise ValueError(f"Missing or out-of-dataset sample file: {rel}")
        text = normalized((dataset / sample.gt).read_text(encoding="utf-8-sig"))
        if digest(text.encode("utf-8")) != sample.text_sha256:
            raise ValueError(f"Transcription changed; re-run split_dataset: {sample.sample_id}")
        if digest((dataset / sample.image).read_bytes()) != sample.image_sha256:
            raise ValueError(f"Image changed; re-run split_dataset: {sample.sample_id}")
        for key in (("source", sample.source_id), ("text", sample.text_sha256), ("image", sample.image_sha256)):
            if key in group_splits and group_splits[key] != sample.split:
                raise ValueError(f"Train/test leakage for {key}: {group_splits[key]} versus {sample.split}")
            group_splits[key] = sample.split
    return samples


@dataclass(frozen=True)
class Line:
    stem: str
    image: Path
    text: str
    kind: str  # "synthetic", "labelled", or "llm"
    group: str
    source_id: str
    profile: str
    category: str
    text_sha256: str
    image_sha256: str


def profile_categories(profiles_path: Path | None) -> dict[str, str]:
    if profiles_path is None or not profiles_path.is_file():
        return {}
    raw = json.loads(profiles_path.read_text(encoding="utf-8"))
    return {item["name"]: item["category"] for item in raw
            if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("category"), str)}


def discover(data_dir: Path, include: tuple[str, ...] = DEFAULT_KINDS, profiles_path: Path | None = None) -> list[Line]:
    """Read selected ``s_*``, ``l_*`` and ``llm_*`` line pairs; other files are ignored."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data folder missing: {data_dir}")
    unknown = sorted(set(include) - set(KINDS))
    if unknown or not include:
        raise ValueError(f"include must be a nonempty subset of {KINDS}, got {include!r}")
    categories = profile_categories(profiles_path)
    lines: list[Line] = []
    ignored = 0
    for gt in sorted(data_dir.glob("*.gt.txt")):
        stem = gt.name.removesuffix(".gt.txt")
        if stem.startswith(SYNTHETIC_PREFIX):
            kind = "synthetic"
        elif stem.startswith(LABELLED_PREFIX):
            kind = "labelled"
        elif stem.startswith(LLM_PREFIX):
            kind = "llm"
        else:
            ignored += 1
            continue
        if kind not in include:
            continue
        image = image_for(gt)
        try:
            text = normalized(gt.read_text(encoding="utf-8-sig"))
        except ValueError as exc:
            raise ValueError(f"{gt.name}: {exc}") from None
        text_hash = digest(text.encode("utf-8"))
        image_hash = digest(image.read_bytes())
        if kind == "synthetic":
            match = _SYNTHETIC_STEM.fullmatch(stem)
            if match is None:
                raise ValueError(f"Synthetic file name must look like s_<hash16>_<profile>_<variant>: {stem}")
            profile = match.group(2)
            origin = "diagnostic" if text in DIAGNOSTICS else "text"
            lines.append(Line(stem, image, text, kind, f"text:{text_hash}", f"{origin}:{text_hash}",
                              profile, categories.get(profile, "synthetic"), text_hash, image_hash))
        else:
            _, group = parse_label_stem(stem)
            lines.append(Line(stem, image, text, kind, f"page:{group}", f"real:{group}",
                              "real", "real", text_hash, image_hash))
    if ignored:
        print(f"Ignored {ignored} line pair(s) without an s_, l_, or llm_ prefix.")
    return lines


def _hash_fraction(seed: int, key: str) -> float:
    return int(digest(f"{seed}:{key}".encode("utf-8"))[:15], 16) / 16 ** 15


def assign_splits(lines: list[Line], val_ratio: float, test_ratio: float, seed: int) -> dict[str, str]:
    """Map each line stem to a split; linked lines (same text, image or page) share one split."""
    for ratio in (val_ratio, test_ratio):
        if not math.isfinite(ratio) or ratio < 0:
            raise ValueError("val/test ratios must be finite and non-negative.")
    if val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio + test_ratio must be below 1 so some lines remain for training.")
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for line in lines:
        keys = (line.group, f"text:{line.text_sha256}", f"image:{line.image_sha256}")
        for key in keys[1:]:
            a, b = find(keys[0]), find(key)
            if a != b:
                parent[max(a, b)] = min(a, b)
    members: dict[str, set[str]] = {}
    for line in lines:
        members.setdefault(find(line.group), set()).add(line.group)
    component_split: dict[str, str] = {}
    for root, groups in members.items():
        value = _hash_fraction(seed, min(groups))
        component_split[root] = "test" if value < test_ratio else "val" if value < test_ratio + val_ratio else "train"
    for text, split in zip(DIAGNOSTICS, SPLITS):
        key = f"text:{digest(text.encode('utf-8'))}"
        if key in parent:
            component_split[find(key)] = split
    return {line.stem: component_split[find(line.group)] for line in lines}


def split_dataset(data_dir: Path, output: Path, val_ratio: float = 0.1, test_ratio: float = 0.1,
                  seed: int = 42, include: tuple[str, ...] = DEFAULT_KINDS, profiles_path: Path | None = None,
                  overwrite: bool = False, llm_data_dir: Path | None = None) -> list[Sample]:
    lines = discover(data_dir, tuple(include), profiles_path)
    if llm_data_dir is not None and "llm" not in include:
        raise ValueError("An LLM data folder requires llm in include.")
    sources = [(data_dir / kind, (kind,)) for kind in ("synthetic", "labelled")
               if kind in include and (data_dir / kind).is_dir()]
    if llm_data_dir is not None and llm_data_dir.resolve() != data_dir.resolve():
        sources.append((llm_data_dir, ("llm",)))
    existing = {line.stem.casefold(): line for line in lines}
    for folder, kinds in sources:
        duplicates = 0
        for line in discover(folder, kinds, profiles_path):
            previous = existing.get(line.stem.casefold())
            if previous is not None:
                if (line.stem != previous.stem or line.image_sha256 != previous.image_sha256
                        or line.text_sha256 != previous.text_sha256):
                    raise ValueError(
                        f"Conflicting duplicate line ID {line.stem}: {previous.image} and {line.image}"
                    )
                duplicates += 1
                continue
            lines.append(line)
            existing[line.stem.casefold()] = line
        if duplicates:
            print(f"Skipped {duplicates} identical pair(s) from {folder}.")
    if not lines:
        raise ValueError(f"No {'/'.join(include)} line pairs found in {data_dir}")
    assignments = assign_splits(lines, val_ratio, test_ratio, seed)
    counts = Counter(assignments.values())
    missing = [split for split in SPLITS if not counts[split]]
    if missing:
        raise ValueError(f"Split(s) {missing} would be empty ({dict(counts)}); add more data or adjust the ratios.")
    for source in (data_dir, llm_data_dir):
        if source is not None and source.resolve().is_relative_to(output.resolve()):
            raise ValueError(f"Dataset output cannot contain an input folder: {output} and {source}")
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise ValueError(f"Dataset output is nonempty: {output}; choose a new folder or pass --overwrite.")
        if not (output / "manifest.json").is_file():
            raise ValueError(f"Refusing to overwrite {output}: it is not a split dataset (no manifest.json).")
        shutil.rmtree(output)
    samples: list[Sample] = []
    for line in lines:
        split = assignments[line.stem]
        folder = output / split
        folder.mkdir(parents=True, exist_ok=True)
        image_path = folder / (line.stem + line.image.suffix)
        gt_path = folder / (line.stem + ".gt.txt")
        shutil.copyfile(line.image, image_path)
        gt_path.write_text(line.text + "\n", encoding="utf-8", newline="\n")
        samples.append(Sample(line.stem, image_path.relative_to(output).as_posix(),
                              gt_path.relative_to(output).as_posix(), split, line.source_id, line.profile,
                              line.category, "synthetic" if line.kind == "synthetic" else "real",
                              line.text_sha256, line.image_sha256))
    save_manifest(output, samples)
    by_kind = {kind: dict(Counter(assignments[l.stem] for l in lines if l.kind == kind)) for kind in include}
    write_json(output / "split.json", {"data_dir": str(data_dir.resolve()),
                                       "llm_data_dir": str(llm_data_dir.resolve()) if llm_data_dir else None,
                                       "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                       "seed": seed, "val_ratio": val_ratio, "test_ratio": test_ratio,
                                       "include": list(include), "splits": dict(counts), "by_kind": by_kind,
                                       "grouping": "same text, identical image, or same labelled page share a split"})
    load_manifest(output)
    print(f"Split {len(samples)} line pairs from {data_dir} into {output}")
    if llm_data_dir is not None and llm_data_dir.resolve() != data_dir.resolve():
        print(f"  Additional LLM pairs from {llm_data_dir}")
    for kind, split_counts in by_kind.items():
        print(f"  {kind:<10} " + "  ".join(f"{s}={split_counts.get(s, 0)}" for s in SPLITS))
    return samples
