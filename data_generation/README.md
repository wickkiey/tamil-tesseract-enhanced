# Data generation (`data_generation/`)

> For the canonical end-to-end setup, data, training, evaluation, promotion,
> and inference workflow, use the repository [README](../README.md). This
> document is a detailed reference for this package.

Everything that creates Tamil line data lives here: asset setup, synthetic
rendering, the PDF labeller, and the splitter that turns the data folder into a
training dataset. Run every command from the repository root as
`python -m data_generation <command>`.

| Command | What it does | Writes |
|---|---|---|
| `setup` | Download OFL fonts and the `tam.traineddata` base model | `assets/` |
| `synthetic` | Render shaped synthetic lines | `data/synthetic/s_*.png` + `.gt.txt`, `data/synthetic/meta/` |
| `label` | Open the Streamlit PDF labeller | `data/labelled/l_<source>_pNNN_lNNN.png` + `.gt.txt` |
| `split` | Build train/val/test for `python -m train` | `artifacts/dataset/` |

## The data folder

`data/` holds the original line pairs, separated by source:

```text
data/
  synthetic/    s_*.png, s_*.gt.txt and meta/
  labelled/     l_*.png, l_*.gt.txt
  llm/          pending llm_*.png, llm_*.gt.txt and .reviewed/ records
  rejected/     quarantined pairs removed during review
```

Ground truth is one NFC-normalised UTF-8 line per `.gt.txt`. Source data and
review records under `data/` are ignored by Git; back them up separately.

## Review Claude labels

```powershell
streamlit run llm_data_generation\review_app.py
```

The app loads up to 10 pending pairs from the Claude batch `OUTPUT_FOLDER`.
Correct the text, select **Delete** for unwanted pairs, then approve the batch.
Approved pairs move to `data/labelled/` with an `l_` prefix; deleted pairs move
to `data/rejected/` for recovery. Review records in `data/llm/.reviewed/` track
progress and prevent re-import of already reviewed pairs. Reopening the app
loads the next pending lines; expand **Progress by source page** for per-page
counts. Do not review or import the same lines concurrently.

After review, create a **new split** before training. Existing split datasets
are snapshots; training rejects any that still contain `llm_` pairs. Previously
trained models and evaluation results do not change automatically.

## Configuration

Settings are in [`config.toml`](config.toml); flags override them.

| Section | Keys |
|---|---|
| `[paths]` | `assets_dir`, `profiles`, `data_dir`, `llm_data_dir` |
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

If `data/synthetic/` already holds `s_*` files the command stops; `--overwrite` replaces only
the `s_*` files and synthetic metadata, never the labelled `l_*` lines.

## Labelling PDFs

```bash
python -m data_generation label
# or: streamlit run data_generation/label_pdf.py
```

Upload a scanned PDF, split each page into lines, transcribe them (optionally
pre-filled by Tesseract), set a **Source ID** (defaults to the PDF
name; letters, digits and hyphens), and save. Lines are written straight into
`data/labelled/` as `l_<source>_p<page>_l<line>`; saving again overwrites edited lines. OCR
models and the output folder are configured in
[`labeling_config.json`](labeling_config.json) (`LABELING_CONFIG` overrides its path).

## Splitting for training

```bash
python -m data_generation split                              # synthetic + labelled -> artifacts/dataset
python -m data_generation split --output artifacts/ds-v2 --test-ratio 0.15
python -m data_generation split --include labelled --overwrite
```

For the default dataset, train and evaluate using fresh output folders:

```powershell
python -m train train --output artifacts\model-clean
python -m train evaluate --model artifacts\model-clean\tam_historical.traineddata --output artifacts\evaluation-clean --name model-clean
```

Both stages default to `artifacts/dataset` as input. For a different split, pass
its folder with `--dataset` to **both** commands. When training uses a custom
`--output`, evaluation must point `--model` to that output's trained model;
otherwise it uses the model path in `train/config.toml`. Choose new, empty model
and evaluation output folders for each run. Evaluation also writes accuracy files
under `models/<name>/`; reuse of a name overwrites those accuracy files.

Training automatically normalizes compatible punctuation and skips training or
validation lines with remaining unsupported characters; `charset_cleaning.json`
in the model output records these changes. Original labels and test evaluation
text are not modified. See the [training guide](../train/README.md#train) for
details.

The output is the format the training stages read: `train/`, `val/`, `test/`
folders of copied line pairs plus `manifest.json` (hashes, kinds, splits) and
`split.json` (settings and counts per kind). Splitting is leakage-safe and stable:

- lines that share a transcription, an identical image, or a labelled page always
  land in the same split (so one page never spans splits);
- a group's split comes from a seeded hash, so adding data never moves existing
  lines between splits;
- the three diagnostic lines are pinned to train, val and test.

By default, the splitter reads only `data/synthetic/` and `data/labelled/`,
including approved LLM pairs. It also supports legacy flat pairs in `data/`.
Identical pairs with the same name are included once; conflicting pairs stop
the split. Explicitly including `llm` is available for dataset inspection, but
training rejects splits that contain any unreviewed `llm_` pairs. Neither source
folder is modified. Use `--overwrite` to rebuild an existing split dataset.

For Claude batches, run the numbered notebooks in `llm_data_generation/` in order.
The generation notebook requires Tesseract on PATH with the `tam` language
installed and checks every candidate crop for OCR output. Tesseract can miss
text or detect noise, so inspect the generated groups. New merged images show
crop IDs so that the importer can report and skip invalid individual lines.
Older unnumbered groups with invalid lines are rejected as potentially
misaligned. The importer also reports failed or missing batch results.
Review every image/transcription pair before using it for training; structural
checks do not prove that Claude's text or crop IDs are correct.

Generation checks `merged_batch.json` files in sibling run directories, the
configured `OUTPUT_FOLDER`, and its review records for existing lines. New filenames identify the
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
