# Training pipeline (`train/`)

> For the canonical end-to-end setup, data, training, evaluation, promotion,
> and inference workflow, use the repository [README](../README.md). This
> document is a detailed reference for the training stages.

Fine-tunes a Tesseract LSTM model on a dataset built by
[`python -m data_generation split`](../data_generation/README.md) and measures
accuracy. Run every command from the repository root as `python -m train <stage>`.

| Stage | Command | What it does |
|---|---|---|
| [Train](#train) | `python -m train train --dataset artifacts/dataset` | Fine-tune the base model |
| [Evaluate](#evaluate) | `python -m train evaluate` | Measure accuracy and save it to `models/<name>/` |
| [Improve](#improve-continuous-labelling--fine-tuning) | `python -m train improve` | Loop: new labels in `data/` → split → fine-tune → compare accuracy |
| [Promote](#promote-best-model) | `python -m train promote` | Release the best iteration and point the labeller at it |
| [Run](#run-everything) | `python -m train run` | Split `data/`, train and evaluate in one go |

Data comes first:

```bash
python -m data_generation setup        # fonts + base model into assets/
python -m data_generation synthetic    # data/synthetic/s_*
python -m data_generation label        # data/labelled/l_* (Streamlit)
python -m data_generation split        # synthetic + labelled -> artifacts/dataset
python -m train train --dataset artifacts/dataset
```

## Configuration

All settings are in [`config.toml`](config.toml). A command-line flag overrides the
matching config value:

```bash
python -m train train --iterations 5000     # overrides [train] iterations
python -m train --config my.toml train      # use a different config file
```

Relative paths are resolved against the repository root; every output goes to
`artifacts/` (gitignored). The config needs Python 3.11 or later.

| Section | Keys |
|---|---|
| `[paths]` | `data_config`, `lstm_config`, `base_model`, `models_dir` |
| `[train]` | `dataset`, `output`, `model_name`, `iterations`, `learning_rate`, `target_error_rate`, `psm` |
| `[evaluate]` | `dataset`, `model`, `output`, `split`, `psm`, `name` |
| `[improve]` | `output`, `base`, `model_name`, `iterations`, `learning_rate`, `split`, `margin`, `max_iterations`, `wait_seconds`, `timeout` |
| `[promote]` | `output`, `history`, `metric`, `labeling_config` |
| `[run]` | `output` |

`run` and `improve` split synthetic and labelled sources using the settings of
`data_config` (`data_generation/config.toml`). Review LLM pairs first; approved
pairs become labelled data. Training rejects datasets containing `llm_` pairs.

## Requirements

```bash
python -m pip install -r requirements.txt
```

Training and evaluation also need **Tesseract 5 with the training tools**
(`tesseract`, `lstmtraining`, `lstmeval`, `combine_tessdata`) on your `PATH`.

## Files in this package

| File | Purpose |
|---|---|
| `config.toml` | Training configuration |
| `lstm.train` | Tesseract config used to build `.lstmf` training files |
| `training.py` | Train |
| `evaluation.py` | Evaluate |
| `improve.py` | Continuous labelling/fine-tuning loop |
| `promote.py` | Promote the best iteration model |
| `cli.py`, `common.py` | Argument parsing; shared helpers and config loading |

---

## Train

Fine-tunes `base_model` with `lstmtraining` on the train split, checks every
checkpoint on the validation split, keeps the one with the lowest validation
character error rate, and exports `<model_name>.traineddata`. The best five
checkpoints are kept in the output folder: the best as `<model_name>_checkpoint`,
the next ones as `<model_name>_1` to `<model_name>_4`; the rest are deleted. The test split is never
used for training.

```bash
python -m train train --dataset artifacts/dataset
python -m train train --dataset artifacts/dataset --output artifacts/model-5k \
  --iterations 5000 --model-name tam_historical
```

`--dataset` is a folder created by `python -m data_generation split` (it must
contain `manifest.json` and non-empty train, val and test splits). Training writes
`.box`/`.lstmf` files next to the dataset images, never into `data/`. The output
folder must be new or empty; it holds the model, `training.json` (settings, hashes,
selected checkpoint) and `training.log`.

Before generating boxes, training normalizes unsupported curly quotes and en/em
dashes to their straight equivalents when the base model supports them. It skips
train/validation lines with any remaining unsupported characters and writes
`charset_cleaning.json` in the output with the affected IDs and characters.
Original transcriptions and the held-out test split are unchanged. Evaluation
therefore still measures against the original text, including unsupported
characters. Cleaning stops if it would make identical text cross split boundaries
or leave train or validation empty.

## Evaluate

Runs the base model and the fine-tuned model on the held-out split and reports
character error rate (CER), word error rate (WER), grapheme accuracy and exact-line
accuracy, plus accuracy for the target clusters (ai, nedil, pulli).

```bash
python -m train evaluate
python -m train evaluate --dataset artifacts/dataset \
  --model artifacts/model/tam_historical.traineddata \
  --output artifacts/evaluation --name tam_historical
```

Results are written twice:

- `output` folder: `metrics.json` (full detail) and `predictions.json`.
- **`models/<name>/`**: `accuracy.json` (compact baseline vs fine-tuned summary) and
  a copy of `metrics.json`. `<name>` is `--name` / `[evaluate] name`, or the model
  file name if that is empty. For `run` it is `[train] model_name`.

Re-evaluating with the same name overwrites that folder's `accuracy.json` and
`metrics.json`. It never touches a model file or an existing `manifest.json`.

Synthetic-only results do not prove accuracy on real historical scans. Label enough
pages that some land in the val/test splits (see `split.json` in the dataset).

## Improve: continuous labelling + fine-tuning

```bash
python -m train improve
python -m train improve --once
python -m train improve --data data --margin 0.02 --max-iterations 5
```

The loop watches the `l_*` labelled lines in `data/labelled/`. Each iteration re-splits
`data/` into `artifacts/improve/iter-NNN/dataset`, fine-tunes from the previous
model, and evaluates the original Tesseract model against the fine-tuned model on
the configured split. Baseline and fine-tuned metrics are printed and appended to
`accuracy_history.json`. The loop waits for new or edited labels between iterations
and stops when fine-tuned accuracy exceeds the baseline by `margin` (or after
`max_iterations`). Re-running resumes with the last exported model.

```text
artifacts/improve/
  accuracy_history.json
  iter-001/dataset, model/, evaluation/metrics.json
  iter-002/...
```

Splits are hash-based per text/page group, so new labels never move existing lines
between splits; labelled pages that hash into val/test give real held-out accuracy.

## Promote best model

```bash
python -m train promote
python -m train promote --metric cer --split test --force
python -m train promote --no-update-config --output artifacts/other-releases
```

Reads `artifacts/improve/accuracy_history.json`, picks the iteration with the best
metric (higher accuracy or lower error), and copies it to
`artifacts/releases/<model_name>/` with `accuracy.json`, `metrics.json` and
`manifest.json`. It also sets `tesseract_models.finetuned` and
`default_tesseract_model` in `data_generation/labeling_config.json`, so the
Streamlit labeller immediately uses that model. `--force` overwrites an existing
release; `--no-update-config` skips the labeller edit.

## Run everything

```bash
python -m train run --output artifacts/experiment01
```

Splits `data/` into `<output>/dataset`, trains into `<output>/model` and evaluates
into `<output>/evaluation`; accuracy is also saved to `models/<model_name>/`. Run
`python -m data_generation setup` and create data first.

## Tests

```bash
python -m unittest discover -s tests
```
