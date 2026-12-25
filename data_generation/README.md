# Data generation (`data_generation/`)

Everything that creates Tamil line data lives here: asset setup, synthetic
rendering, the PDF labeller, and the splitter that turns the data folder into a
training dataset. Run every command from the repository root as
`python -m data_generation <command>`.

| Command | What it does | Writes |
|---|---|---|
| `setup` | Download OFL fonts and the `tam.traineddata` base model | `assets/` |
| `synthetic` | Render shaped synthetic lines | `data/s_*.png` + `.gt.txt`, `data/meta/` |
| `label` | Open the Streamlit PDF labeller | `data/l_<source>_pNNN_lNNN.png` + `.gt.txt` |
| `split` | Build train/val/test for `python -m train` | `artifacts/dataset/` |

## The data folder

`data/` is one flat folder of line pairs; the prefix says where a line came from:

```text
data/
  s_0430f46e09d6b14c_korkai_historical_0.png    synthetic: s_<text hash>_<profile>_<variant>
  s_0430f46e09d6b14c_korkai_historical_0.gt.txt
  l_book001_p003_l012.png                       labelled:  l_<source>_p<page>_l<line>
  l_book001_p003_l012.gt.txt
  meta/                                         synthetic.json, font_probe.json, probe_*.png
```

Ground truth is one NFC-normalised UTF-8 line per `.gt.txt`. The splitter also
supports `llm_` pairs when explicitly selected; other prefixes are ignored.
Synthetic lines are reproducible from
`meta/synthetic.json`, so `.gitignore` excludes `data/s_*` and `data/meta/`; the
hand-labelled `l_*` lines are not ignored.

## Configuration

Settings are in [`config.toml`](config.toml); flags override them.

| Section | Keys |
|---|---|
| `[paths]` | `assets_dir`, `profiles`, `data_dir` |
| `[synthetic]` | `corpus`, `lines`, `variants`, `seed`, `font_sizes` |
| `[augment]` | `rotation_deg`, `blur_min`, `blur_max` |
| `[split]` | `output`, `val_ratio`, `test_ratio`, `seed`, `include` |

## Synthetic lines

```bash
python -m data_generation synthetic
python -m data_generation synthetic --corpus my_corpus.txt --lines 500 --variants 3 --overwrite
```

Each corpus line is rendered with every profile in [`profiles.json`](profiles.json)
(HarfBuzz/RAQM shaping, no font fallback). Variant `0` is clean; later variants are
rotated, blurred and noisy. Images = `lines` × profiles × `variants`. The built-in
starter corpus is used when `corpus = ""`, and it always includes three diagnostic
lines covering the old/new Tamil letterforms.

If `data/` already holds `s_*` files the command stops; `--overwrite` replaces only
the `s_*` files and synthetic metadata, never the labelled `l_*` lines.

## Labelling PDFs

```bash
python -m data_generation label
# or: streamlit run data_generation/label_pdf.py
```

Upload a scanned PDF, split each page into lines, transcribe them (optionally
pre-filled by Tesseract), set a **Source ID** (defaults to the PDF
name; letters, digits and hyphens), and save. Lines are written straight into
`data/` as `l_<source>_p<page>_l<line>`; saving again overwrites edited lines. OCR
models and the output folder are configured in
[`labeling_config.json`](labeling_config.json) (`LABELING_CONFIG` overrides its path).

## Splitting for training

```bash
python -m data_generation split                              # data/ -> artifacts/dataset
python -m data_generation split --output artifacts/ds-v2 --test-ratio 0.15
python -m data_generation split --include labelled --overwrite
python -m train train --dataset artifacts/dataset
```

The output is the format the training stages read: `train/`, `val/`, `test/`
folders of copied line pairs plus `manifest.json` (hashes, kinds, splits) and
`split.json` (settings and counts per kind). Splitting is leakage-safe and stable:

- lines that share a transcription, an identical image, or a labelled page always
  land in the same split (so one page never spans splits);
- a group's split comes from a seeded hash, so adding data never moves existing
  lines between splits;
- the three diagnostic lines are pinned to train, val and test.

`data/` is never modified; training writes its `.box`/`.lstmf` files into the split
dataset. Use `--overwrite` to rebuild an existing split dataset.

For machine-generated labels, see the [LLM notebook](../llm_data_generation/generate.ipynb).
It saves `llm_*` pairs separately in `llm_dataset/`. Review them, then use
`python -m data_generation split --data llm_dataset --include llm --output artifacts/llm-split`.
The default split selection remains synthetic and human-labelled data.

For Claude batches, run the numbered notebooks in `llm_data_generation/` in order.
The generation notebook requires Tesseract on PATH with the `tam` language
installed and checks every candidate crop for OCR output. Tesseract can miss
text or detect noise, so inspect the generated groups. New merged images show
crop IDs so that the importer can report and skip invalid individual lines.
Older unnumbered groups with invalid lines are rejected as potentially
misaligned. The importer also reports failed or missing batch results.
Review every image/transcription pair before using it for training; structural
checks do not prove that Claude's text or crop IDs are correct.

Generation checks `merged_batch.json` files in sibling run directories and
the configured `OUTPUT_FOLDER` for existing lines. New filenames identify the
PDF by a content-hash prefix, page and original crop number, independent of
the batch or PDF filename. Keep earlier run folders and dataset files to retain
this protection; deleted records cannot be checked. Use a new `RUN_DIR` under
the same parent for each batch, and set that path in all three notebooks.
An existing complete run is reused instead of regenerated.

Older filenames without original crop numbers, and pages previously generated
at a different DPI, are excluded at page level. Unidentifiable existing `llm_`
files must be resolved before generation. Crop numbers assume the same line
extraction algorithm; changing that algorithm or modifying PDF contents can
change the identity of a line. Generate batches sequentially, not concurrently.
If there are not enough new lines to fill the requested groups, generation
reports an error instead of repeating lines.

For a single-image realtime experiment, use
[`exp_claude_realtime.ipynb`](../llm_data_generation/exp_claude_realtime.ipynb).
Edit its image path and prompt. The experiment defaults to a maximum image
dimension of 3,136 pixels, twice the merged batch limit.
OpenCV Otsu thresholding cleans gray backgrounds in the preview and request;
set `CLEAN_BACKGROUND = False` to disable it. Review the preview because
thresholding can erase faint details. The original crops are unchanged.
Each request-cell execution calls the billable Message API directly without
retries and displays the raw response without changing the training dataset.

## Files

| File | Purpose |
|---|---|
| `cli.py`, `config.toml` | Commands and their settings |
| `common.py` | Shared constants/helpers, config loading, and `setup` (asset download) |
| `synthetic.py`, `profiles.json` | `synthetic`: corpus, font profiles/rendering, `s_*` generation |
| `label_pdf.py`, `labeling_config.json` | `label`: the Streamlit labeller |
| `label_helpers.py` | Labeller helpers: page→line splitting and Tesseract word confidence |
| `split_dataset.py` | `l_*` naming, `split`, and the dataset manifest used by `train` |
