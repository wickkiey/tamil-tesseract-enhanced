# Tamil typography dataset and Tesseract fine-tuning

**Detailed workflow:** [Adding datasets, training, model export and inference examples](docs/DATASET_TRAINING_INFERENCE.md).

A native-Windows Python CLI that downloads licensed fonts, renders synthetic
Tamil text lines, generates Tesseract training files, fine-tunes the floating-point
Tamil LSTM model, selects a checkpoint using validation BCER, and prints baseline
versus fine-tuned accuracy on an untouched test set.

## Code layout and configuration

Data code is in [`data_generation/`](data_generation/) (config
[`data_generation/config.toml`](data_generation/config.toml)): asset setup,
synthetic lines, the PDF labeller, label import and the train/val/test split.
Training code is in [`train/`](train/), with one module per stage and a single
config file, [`train/config.toml`](train/config.toml). **See
[train/README.md](train/README.md)** for a short run section for each stage.

All line pairs live in one flat `data/` folder: `s_*` synthetic lines and `l_*`
labelled lines. Generated outputs (split datasets, models, evaluations, improve
iterations, releases) go to `artifacts/`.

```bash
python -m data_generation setup        # fonts + base model -> assets/
python -m data_generation synthetic    # data/s_*
python -m data_generation label        # Streamlit labeller -> data/l_<source>_pNNN_lNNN
python -m data_generation split        # data/ -> artifacts/dataset
python -m train train --dataset artifacts/dataset
python -m train evaluate               # saves accuracy to models/<name>/
python -m train improve                # new labels -> re-split -> fine-tune -> accuracy loop
```

Command-line flags override the config (`python -m data_generation synthetic --lines 500`).

## What the dataset covers

Six rendering profiles are provided in [profiles.json](data_generation/profiles.json):

| Profile | Typeface and shaping | Purpose |
|---|---|---|
| modern_sans | Noto Sans Tamil | Modern sans-serif |
| modern_serif | Noto Serif Tamil | Modern serif |
| korkai_modern | Korkai, stylistic sets disabled | Modern comparison |
| korkai_historical | Korkai, `ss01`, `ss02`, `ss03` enabled | Traditional ai, long-vowel and other alternate forms |
| vaagai_archival | Vaagai, stylistic sets disabled | Archival woodcut revival |
| vaagai_alternates | Vaagai, `ss01`, `ss02` enabled | Additional historical alternates |

The downloaded Noto fonts do **not** have historical stylistic sets. The pipeline
does not pretend that applying `ss01` to them creates old Tamil.

Korkai is a publishing revival based on metal type; Vaagai revives early Tamil
woodcut designs from 1714 and 1723. These are useful historical-type proxies, not
a claim that every old book uses precisely these forms.

Before rendering, the pipeline checks Unicode cmap coverage and enabled GSUB
features. It then compares pixels with features disabled/enabled. A historical
profile that changes no target probe is rejected. `synthetic` writes these to
`data/meta/`, next to `synthetic.json`:

- `font_probe.json`: changed-pixel counts per target cluster and font hash.
- `probe_*.png`: comparison sheets; **left = features off, right = configured features**.
  Row order: `லை ளை ணை னை ணா றா னா கி கீ சி சீ தி தீ ணொ ணோ றொ றோ னொ னோ ஔ ஊ`.

Inspect these sheets against your book specimens before scaling up. Pixel changes
prove that alternate shaping happened, not that a particular book's glyphs match.

**Actual Vatteluttu is not included.** It needs a separately verified font and
expert-approved mapping into the desired transcription script. This pipeline
currently preserves the existing Tamil model's charset; it does not implement
charset expansion or legacy-font encoding conversion.

## Requirements

- Python 3.10+.
- Tesseract 5 with `tesseract`, `combine_tessdata`, `lstmtraining`, and `lstmeval\
  on PATH.
- Pillow with RAQM/HarfBuzz support. The pipeline fails explicitly if shaping is
  unavailable; it never silently falls back to drawing unshaped Tamil.
- Internet access for initial asset downloads only. Images and transcriptions
  remain local and are not uploaded.

From the repository root:

```bash
python -m venv .venv
# activate the virtual environment, then:
python -m pip install -r requirements.txt
# Tesseract 5 with training tools must be on PATH
```

Downloads include font/model license files and `assets/provenance.json` with URLs
and SHA-256 hashes. Existing downloads are reused. Upstream URLs can change;
preserve your assets and provenance for reproducibility.

## One-command complete flow

`python -m train run` splits `data/` (using `data_generation/config.toml`), trains
and evaluates in one go. It does not download assets or generate data, so create
the data first. Small smoke test:

```bash
python -m data_generation setup
python -m data_generation synthetic --lines 30 --variants 1
python -m train run --output artifacts/my-smoke --iterations 50
```

This renders 180 image/text pairs into `data/`. `--lines` counts unique
transcriptions; multiply by six profiles and `--variants` to get the number of
images. The split assigns whole text/page groups to train/val/test by a seeded
hash (about 80/10/10 by default), so exact per-split counts depend on the data.

Larger first experiment (`--overwrite` replaces existing `s_*` files and keeps
`l_*` labelled lines):

```bash
python -m data_generation synthetic --lines 1000 --variants 3 --overwrite
python -m train run --output artifacts/experiment01 --iterations 5000
```

This produces 18,000 synthetic pairs. Training time depends on the CPU and line
lengths. Fifty iterations verifies plumbing; it is not enough to certify a
production model. More iterations do not guarantee better held-out accuracy.

Always use a **new output directory**. Existing nonempty outputs are rejected to
avoid mixing datasets, checkpoints or metrics from different experiments.

### Local Git repository

Source code, tests, profiles, configs, dependency requirements, this
documentation, labelled `data/l_*` lines and shareable model releases under
`models\` are tracked. `assets\`, `artifacts\`, `data/s_*`, `data/meta/`, virtual
environments and Python caches are ignored. Synthetic lines, split datasets and
training checkpoints remain available locally but are not stored in Git. Use the
setup/synthetic commands to recreate them (for example
`python -m data_generation synthetic --lines 1000 --variants 3`), and preserve
asset provenance and hashes for exact reproducibility.

Committed model releases follow the layout documented in [models/README.md](models/README.md).
Each release directory contains the exported `.traineddata` plus a `manifest.json\
with its hash, dataset version, training settings and metrics. `models/approved-v1\
is the current smoke model; keep it for rollback and add future releases alongside
it as `models/candidate-v2`, and so on.

### Corpus and augmentation

The built-in starter has 1,728 composed Tamil sentences and three diagnostic
word-list lines. It is original demonstration text, not a production language
corpus; review grammar and replace it with representative, licensed text.
The maximum built-in `--lines` is 1,731.

One diagnostic line is pinned to each split by `split`, and each includes all 13 syllable
examples from the old/new mapping chart: `ணா றா னா`, `ணை லை ளை னை`, and
`ணொ றொ னொ ணோ றோ னோ`. Historical and modern font profiles render these same
transcriptions with their configured glyph forms. Their accuracy is a **glyph
stress test**, not independent language generalization. Metrics separate
diagnostic and ordinary text.

For your own UTF-8 corpus, provide one text line per line:

```bash
python -m data_generation synthetic \
  --corpus corpus.txt --lines 2000 --variants 3 --overwrite
python -m train run --output artifacts/custom01 --iterations 5000
```

Custom corpora are not modified with diagnostic lines. Check
`data/meta/synthetic.json` for target occurrence counts; an absent target is
not measurable. The renderer refuses unsupported characters instead
of using font fallback.

Variant 0 is clean. Additional variants use small rotation, blur, and speckle
noise. Sizes vary between 40, 48 and 56 pixels. Noise is deterministic with
`--seed` (default 42), and rotation expands the canvas rather than clipping marks.
These are modest scan proxies, not simulations of all historical printing defects.

## Individual stages

```bash
python -m data_generation setup
python -m data_generation synthetic --lines 100 --variants 2
python -m data_generation split --output artifacts/dataset01
python -m train train \
  --dataset artifacts/dataset01 --output artifacts/model01 \
  --iterations 1000 --learning-rate 0.0001
python -m train evaluate \
  --dataset artifacts/dataset01 --model artifacts/model01/tam_historical.traineddata \
  --output artifacts/metrics01
```

Every image has a same-stem `.gt.txt` containing exactly one UTF-8 NFC text line.
Typography changes the image, **not the Unicode label**.

```text
data/
  s_<texthash16>_<profile>_<variant>.png
  s_<texthash16>_<profile>_<variant>.gt.txt
  l_<source>_p001_l002.png
  l_<source>_p001_l002.gt.txt
  meta/
    synthetic.json
    font_probe.json
    probe_korkai_historical.png

artifacts/dataset/          (written by `python -m data_generation split`)
  manifest.json
  split.json
  train/
    <id>.png
    <id>.gt.txt
    <id>.box
    <id>.lstmf
  val/
    ...
  test/
    <id>.png
    <id>.gt.txt
```

`split` groups lines that share a transcription, an identical image, or a
labelled page, so a group never crosses splits. Each group's split comes from a
seeded hash (`--seed`, `--val-ratio`, `--test-ratio`), so adding data never
moves existing groups. Use `--include synthetic` or `--include labelled` to split
only one kind, and `--overwrite` to replace an existing split dataset.

The native training stage uses standard whole-line LSTM boxes and the explicit
[training config](train/lstm.train). Training lists use LF, not Windows CRLF:
native `lstmtraining` otherwise includes the CR in the filename.

The original model's full unicharset, recoder and dictionaries are retained. Only
the LSTM is adapted. Use the provided `tessdata_best` floating-point model, not an
integerized `tessdata_fast` model.

## Adding real data later

Label lines from a PDF with the Streamlit labeller:

```bash
python -m data_generation label    # or: streamlit run data_generation/label_pdf.py
```

It saves each line into `data/` as `l_<source>_p001_l002.png` + `.gt.txt`; the
source id (letters, digits, hyphens) defaults to the PDF file name. Labeller
settings are in `data_generation/labeling_config.json`.

To add lines you already cropped elsewhere, manually crop **complete text lines**
and provide matching single-line UTF-8 transcriptions. Retain small hooks, pulli
and vowel marks with sufficient margin. Transcribe printed spelling, not
modernized spelling; review uncertain lines.

```text
real-book002/
  p012_l003.png
  p012_l003.gt.txt
  p012_l004.tif
  p012_l004.gt.txt
```

Import one book/source at a time. The import directory is nonrecursive and supports
`.png` or `.tif`, exactly one image for each `.gt.txt`. Pairs are copied into
`data/` as `l_book002_NAME.*`; pass `--overwrite` to replace existing ones.

```bash
python -m data_generation import-labels \
  --directory real-book002 --source-id book002
```

There is no per-split import: `split` assigns labelled lines to train/val/test
**per page**. A book can appear in several splits, but all lines of one page stay
together, and identical normalized transcriptions or identical images never cross
splits.

Then re-split and train into a fresh output directory:

```bash
python -m data_generation split --output artifacts/dataset02
python -m train train \
  --dataset artifacts/dataset02 --output artifacts/model02 \
  --base artifacts/model01/tam_historical.traineddata --iterations 5000
python -m train evaluate \
  --dataset artifacts/dataset02 --model artifacts/model02/tam_historical.traineddata \
  --output artifacts/metrics02
```

The baseline for evaluation remains the original downloaded `tam` unless you
explicitly override `--base`. Real and synthetic scores are reported separately.
Do not edit split dataset files in place: their recorded hashes are validated.
Correct the pair in `data/` and re-run `split` instead.

### Continuous labelling and fine-tuning

`python -m train improve` runs the whole improvement cycle as one script: it
watches the `l_*` labelled lines in `data/`, re-splits `data/` into
`artifacts/improve/iter-NNN/dataset`, fine-tunes from the previous iteration's
model, and prints baseline (Tesseract) versus fine-tuned accuracy. It waits for new
or edited labels, then repeats until the fine-tuned model beats Tesseract on the
test split. Real val/test lines come from the page-level split.

```bash
python -m train improve --once                 # one iteration now
python -m train improve --margin 0.02          # require +2pp character accuracy
python -m train improve --data data
```

Every iteration writes `artifacts/improve/iter-NNN/{dataset,model,evaluation}` and
appends baseline/fine-tuned metrics to `artifacts/improve/accuracy_history.json`.
Re-running resumes from the last exported model. See
[train/README.md](train/README.md#improve-continuous-labelling--fine-tuning) for
the full option list.

Then promote the best iteration and point the labeller at it:

```bash
python -m train promote        # -> artifacts/releases/<model_name>/ + data_generation/labeling_config.json
```

It ranks iterations by character accuracy (or `--metric cer`), copies the winner
with its metrics/manifest, and switches Streamlit's default Tesseract model to it.
Streamlit extraction now also shows word-level Tesseract confidences under each
labelled line (green >= 90%, orange >= 70%, red below 70%).

## Accuracy reports

The terminal prints baseline/fine-tuned:

- Unicode code-point CER and character accuracy.
- WER.
- Grapheme-cluster accuracy and exact-line accuracy.
- `ai`, `nedil` and pulli reference-cluster accuracy with denominators.

`evaluation/metrics.json` also contains per-font, per-category, real/synthetic,
ordinary/diagnostic and real-source metrics, cluster-specific scores, confusion
counts, model hashes and dataset-manifest hash. `predictions.json` stores every
reference and hypothesis for inspection.

Error rates use Levenshtein edits divided by reference length and may exceed
100% when there are many insertions. Accuracy is `max(0, 1 - error_rate)`.
Missing target occurrences are unmeasurable, not 100% correct. Output is normalized
to NFC and trimmed at the edges; internal whitespace and punctuation are retained.

Validation checkpoint selection uses `lstmeval` BCER, which is an internal LSTM
metric and is **not interchangeable** with the reported held-out Unicode CER.
Test samples never enter training or checkpoint selection.

Synthetic variants of the same normalized line stay in one split. Fonts are
shared across splits: these scores measure **unseen text in known fonts**, not
unseen-typeface or historical-book generalization. Evaluation uses OEM 1 / PSM 7
on cropped lines; it does not measure full-page layout/line segmentation.

### Verified native Windows smoke run

The implementation was exercised with Tesseract 5.5 and Python 3.12 on 180
synthetic pairs, 50 training iterations, and 18 held-out line images representing
only three unique transcriptions (including one diagnostic word list):

| Metric | Original Tamil | Fine-tuned |
|---|---:|---:|
| Code-point CER | 13.93% | 12.81% |
| Character accuracy | 86.07% | 87.19% |
| Grapheme accuracy | 78.79% | 81.25% |
| WER | 57.02% | 52.63% |
| ai cluster accuracy | 80.56% | 83.33% |
| nedil cluster accuracy | 77.78% | 83.33% |
| Exact-line accuracy | 0% | 0% |

These small synthetic-only numbers establish that the flow works, **not that the
model is ready for real historical documents**. Retain modern and real historical
holdouts before adopting a model. Results can differ with assets and tool versions.

## Using the exported model

Committed releases live under `models\` (see [models/README.md](models/README.md)).
For a step-by-step guide to running the latest committed model on new images, see
[inference/README.md](inference/README.md). For example, the current smoke release
is `models/approved-v1/tam_historical.traineddata` with its metadata in
`models/approved-v1/manifest.json`.

The [inference package](inference/) can download the pinned model, select it
explicitly, print Unicode Tamil, and save UTF-8 output:

```bash
python -m inference download
image=$(ls artifacts/dataset/test/*.png | head -n 1)
python -m inference run --image "$image" --psm 7 --output artifacts/inference/demo-line.txt
```

`download` is optional when you already have `models/approved-v1/tam_historical.traineddata`.
Use `--model <path>` to select a different release. Choose a new output filename if
it already exists. For page/block modes, Python API usage and real-data versioning,
see the [detailed guide](docs/DATASET_TRAINING_INFERENCE.md) and the
[inference guide](inference/README.md).

No system model is overwritten. Point Tesseract to the release directory:

```bash
tesseract line.png stdout --tessdata-dir models/approved-v1 -l tam_historical --oem 1 --psm 7
```

Use a suitable page segmentation mode for full-page input, and evaluate that
page-level pipeline separately.

## Tests

```bash
python -m data_generation setup
python -m unittest discover -s tests -v
```

Tests cover Tamil metrics, normalization, empty predictions, subprocess failures,
split leakage, imports, deterministic generation, and **actual pixel changes for
all seven key Korkai ai/nedil clusters**. Font integration tests are skipped if
assets have not been downloaded.

## Sources

- [Official tesstrain dataset format](https://github.com/tesseract-ocr/tesstrain)
- [Tesseract LSTM training](https://tesseract-ocr.github.io/tessdoc/tess5/TrainingTesseract-5.html)
- [tessdata_best models](https://github.com/tesseract-ocr/tessdata_best)
- [Korkai font and license](https://tamilfontstudio.net/fonts/korkai)
- [Vaagai font and license](https://tamilfontstudio.net/fonts/vaagai)
- [Noto Tamil fonts](https://github.com/google/fonts)
