# Tamil OCR dataset, training, and inference

This repository creates Tamil OCR training data, fine-tunes a Tesseract 5 LSTM
model, evaluates it, and runs OCR on new images.

Use this README for the complete workflow. The package guides are reference
documentation:

- [Data creation and splitting](data_generation/README.md)
- [Training stages](train/README.md)
- [Local inference](inference/README.md)

## 1. Install prerequisites

Requirements:

- Python 3.10 or newer
- Tesseract 5 with `tesseract`, `combine_tessdata`, `lstmtraining`,
  and `lstmeval` on `PATH`
- Internet access for the initial setup downloads

Create and activate a virtual environment from the repository root:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

Verify Tesseract:

```powershell
tesseract --version
combine_tessdata --help
lstmtraining --help
lstmeval --help
```

Download the fonts and the floating-point Tamil base model:

```powershell
python -m data_generation setup
```

Downloaded assets are stored under `assets/`. The pipeline uses
`assets/models/tam.traineddata` as the default base model. Do not replace it
with an integerized `tessdata_fast` model.

## 2. Create data

Choose one or combine both of these sources.

### Synthetic data

Generate shaped Tamil text-line images:

```powershell
python -m data_generation synthetic
```

The default creates files under `data/synthetic/`. Images and labels are named
with matching stems:

```text
s_<id>_<profile>_<variant>.png
s_<id>_<profile>_<variant>.gt.txt
```

For a small smoke test:

```powershell
python -m data_generation synthetic --lines 30 --variants 1
```

For a larger custom corpus:

```powershell
python -m data_generation synthetic ^
  --corpus assets/corpora/tamil-v2.txt ^
  --lines 2000 --variants 3 --overwrite
```

`--overwrite` replaces only existing `s_*` synthetic files and synthetic
metadata. It does not delete `l_*` labelled files.

### Label real PDF lines

Open the PDF labeller:

```powershell
python -m data_generation label
```

Transcriptions are saved under `data/labelled/` as:

```text
l_<source>_p<page>_l<line>.png
l_<source>_p<page>_l<line>.gt.txt
```

Use representative, correctly transcribed pages. Human-labelled data is
normally the best way to test real historical typography.

Each ground-truth file must contain exactly one Unicode NFC text line.
Typography changes the image; the Unicode transcription does not change.

### Optional Claude/LLM data

Review pending Claude-generated pairs before they are used:

```powershell
streamlit run llm_data_generation/review_app.py
```

Approved pairs become `l_*` pairs in `data/labelled/`. Rejected pairs move to
`data/rejected/`. Pending `llm_*` pairs are not allowed in training datasets.
After approval, always create a new split.

See [llm_data_generation/](llm_data_generation/) for the batch notebooks.

## 3. Build the train/validation/test split

By default, the splitter uses synthetic and human-labelled data:

```powershell
python -m data_generation split
```

This creates `artifacts/dataset/` with:

```text
artifacts/dataset/
  train/
  val/
  test/
  manifest.json
  split.json
```

Use a new output folder when creating a different dataset:

```powershell
python -m data_generation split ^
  --output artifacts/dataset-v2 ^
  --val-ratio 0.1 --test-ratio 0.15 --seed 42 --overwrite
```

Splits are leakage-safe:

- identical text, identical images, and pages of a labelled source stay together;
- adding data does not move existing groups to another split;
- the test split is not used for training.

Do not edit files inside `artifacts/dataset/`. Correct source pairs under
`data/synthetic/` or `data/labelled/`, then rebuild the split.

## 4. Train and evaluate

Always use a new output directory for each experiment.

```powershell
python -m train train ^
  --dataset artifacts/dataset ^
  --output artifacts/model-experiment01 ^
  --iterations 1000

python -m train evaluate ^
  --dataset artifacts/dataset ^
  --model artifacts/model-experiment01/tam_historical.traineddata ^
  --output artifacts/evaluation-experiment01 ^
  --name experiment01
```

The training command:

1. creates `.box` and `.lstmf` files for train/validation lines;
2. fine-tunes the base LSTM;
3. scores checkpoints on the validation split;
4. exports the best checkpoint as `tam_historical.traineddata`;
5. never uses the test split for training.

Training and validation characters unsupported by the base charset are handled
automatically. Compatible curly quotes and em/en dashes are normalized.
Unsupported characters are skipped for those splits. These changes are recorded
in `charset_cleaning.json`; source labels and test text are not modified.

Evaluation reports character accuracy, CER, word accuracy, WER,
grapheme accuracy, exact-line accuracy, and target-cluster accuracy.
The baseline is `assets/models/tam.traineddata` unless `--base` is supplied.

For a first smoke run:

```powershell
python -m train run --output artifacts/my-smoke --iterations 50
```

`run` splits the data, trains, and evaluates in one command. It does not
download assets or generate data, so run `setup` and create data first.

### Model and model-clean folder names

Folder names are experiment labels, not model types.

- `artifacts/model/` is the default output from `train/config.toml`.
- `artifacts/model-clean/` is a completed run created with
  `--output artifacts/model-clean`.
- `model-clean` means “the output folder was named model-clean”; it does not
  mean that the model is a different product or format.

Use the folder containing
`tam_historical.traineddata` and `training.json` for the trained model.
Before using a run, confirm that `training.json` exists and `test_used_for_training`
is `false`.

## 5. Improve with labelled data

After adding or correcting `l_*` lines, run one improvement iteration:

```powershell
python -m train improve --once
```

To keep watching for new labels:

```powershell
python -m train improve --margin 0.02
```

Each iteration rebuilds the split, fine-tunes from the previous model, and
compares baseline versus fine-tuned accuracy.

```text
artifacts/improve/
  accuracy_history.json
  iter-001/
    dataset/
    model/
    evaluation/
  iter-002/
    ...
```

## 6. Promote the best model

Select the best completed improve iteration and copy it into a release:

```powershell
python -m train promote
```

The default ranking metric is character accuracy. The promotion command writes:

```text
artifacts/releases/<model_name>/
  tam_historical.traineddata
  accuracy.json
  metrics.json
  manifest.json
```

It also updates `data_generation/labeling_config.json` so the Streamlit labeller
uses the promoted model.

To rank by CER instead:

```powershell
python -m train promote --metric cer --split test --force
```

## 7. Run OCR

For an experimental model, use the Tesseract CLI directly:

```powershell
tesseract path/to/line001.png stdout ^
  --tessdata-dir artifacts/model-experiment01 ^
  -l tam_historical --oem 1 --psm 7
```

For a model under a release folder:

```powershell
python -m inference run ^
  --image path/to/line001.png ^
  --model artifacts/releases/tam_historical/tam_historical.traineddata ^
  --psm 7 --output line001.txt
```

Use PSM 7 for a clean, single text line. The repository's inference package
defaults to PSM 7 and returns UTF-8 text.

The inference package also provides a Python API:

```python
from pathlib import Path
from inference import recognize

text = recognize(
    image=Path("path/to/line001.png"),
    model=Path("artifacts/model-experiment01/tam_historical.traineddata"),
    psm=7,
)
print(text)
```

Inference is line recognition, not page layout analysis. Crop and rotate pages
before OCR; the package does not detect page layout or correct spelling.

## 8. What to keep

Preserve these items for reproducible experiments:

- `data/synthetic/meta/synthetic.json`
- `data/labelled/` and `data/llm/.reviewed/`
- `artifacts/dataset/split.json`
- `artifacts/dataset/manifest.json`
- training and evaluation output folders
- model hash and metrics
- Tesseract/Python versions
- font and asset provenance under `assets/provenance.json`

For published releases, keep the `.traineddata` file and `manifest.json`
together. Keep previous releases available for rollback.

## 9. Configuration

- Data settings: [data_generation/config.toml](data_generation/config.toml)
- Font profiles: [data_generation/profiles.json](data_generation/profiles.json)
- Training settings: [train/config.toml](train/config.toml)
- Labeller models: [data_generation/labeling_config.json](data_generation/labeling_config.json)

Command-line values override config values. For example:

```powershell
python -m train train --iterations 5000
python -m train --config my-config.toml train
python -m data_generation synthetic --lines 500 --variants 2
```

## 10. Troubleshooting

| Problem | Check |
|---|---|
| `lstmtraining` or `lstmeval` is not found | Add Tesseract's executable directory to `PATH` |
| Training output already exists | Choose a new empty `--output` folder |
| Dataset contains unreviewed `llm_*` pairs | Review or remove pending pairs, then rebuild the split |
| Unsupported characters are skipped | Inspect `charset_cleaning.json` |
| Model cannot load | Ensure `--tessdata-dir` is a folder and `-l` matches the `.traineddata` stem |
| OCR output is empty | Check crop, contrast, orientation, PSM, and model path |
| Tamil terminal output looks wrong | Write with `--output` and open as UTF-8 |

## Documentation map

Use the root README as the canonical end-to-end procedure:

- [Data guide](data_generation/README.md): data formats, synthetic profiles,
  labelling, splitting, and LLM review
- [Training guide](train/README.md): stage options and output layout
- [Inference guide](inference/README.md): model downloads, CLI, PSM, and API
- [Detailed architecture and limitations](docs/DATASET_TRAINING_INFERENCE.md)
