# Document Source Identifier

Source code, datasets, and pretrained model bundles for identifying the last
authoring source of OOXML documents (`.docx`, `.pptx`, `.xlsx`) from internal ZIP
member filename-order features.

This repository is organized for paper release: the model training path and the
inference path are separate, the CSV datasets are included, and the pretrained
models are stored as reusable bundles.

## Repository Layout

```text
document_source_identifier/
├── data/                         # CSV datasets
├── models/                       # Pretrained model bundles
│   ├── docx/                     # LSTM bundle
│   ├── pptx/                     # GRU bundle
│   └── xlsx/                     # GRU bundle
├── scripts/
│   ├── predict.py                # Inference entry point
│   ├── train_model.py            # Model training entry point
│   └── run_benchmark.py          # Full paper-style benchmark
├── src/document_source_identifier/
│   ├── preprocessing.py          # OOXML feature extraction and preprocessing
│   ├── model_io.py               # Keras bundle load/save helpers
│   ├── train.py                  # Training CLI implementation
│   └── predict.py                # Inference CLI implementation
├── requirements.txt
└── pyproject.toml
```

## Python Version

Use Python 3.13 as the default environment for this release, matching the paper
experiment environment. TensorFlow 2.20+ provides Python 3.13 wheels, so this
repository pins TensorFlow to 2.20 or newer.

On native Windows, current TensorFlow releases are CPU-only for normal pip
installs. Use WSL2 if GPU acceleration is required.

## Setup

From the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional editable install:

```powershell
pip install -e .
```

## Quick Inference

The pretrained bundles under `models/` are selected automatically from the input
file extension.

```powershell
python scripts/predict.py --file path\to\sample.docx
python scripts/predict.py --file path\to\sample.pptx --top-k 3
python scripts/predict.py --input path\to\documents --recursive --output results\predictions.csv
```

Inference options:

- `--file`: classify one OOXML file.
- `--input`: classify one file or all supported files directly inside a folder.
- `--recursive`: when `--input` is a folder, also search its subfolders.
- `--output`: save prediction results to a CSV file.
- `--top-k`: print the top-k predicted source labels.

For many files, prefer one `--input` command over repeatedly running `--file`;
the CLI keeps loaded model bundles cached while the process is running.

Use an explicit model bundle when needed:

```powershell
python scripts/predict.py --file path\to\sample.docx --model-dir models\docx
```

After `pip install -e .`, the console entry point is also available:

```powershell
dsi-predict --file path\to\sample.xlsx
```

## Train Models

Train from a CSV with `contents` and `Label` columns. The default models match
the best model choices used in this release: DOCX uses LSTM, PPTX uses GRU, and
XLSX uses GRU.

```powershell
python scripts/train_model.py --data "data\Dataset[DOCX_Total].csv" --format docx --out models\docx
python scripts/train_model.py --data "data\Dataset[PPTX_Total].csv" --format pptx --out models\pptx
python scripts/train_model.py --data "data\Dataset[XLSX_Total].csv" --format xlsx --out models\xlsx
```

Specify a model type explicitly:

```powershell
python scripts/train_model.py --data "data\Dataset[DOCX_Total].csv" --format docx --model lstm --epochs 10 --batch-size 64 --out models\docx
```

Each training run writes a complete bundle:

```text
*_model.keras
tokenizer.json
classes.json
train_config.json
```

## Reproduce Benchmark Tables

The benchmark script runs the classical ML baselines and neural sequence models,
then writes metrics and confusion matrices to `results/`.

```powershell
python scripts/run_benchmark.py
```

Outputs:

- `results/benchmark_results_full.csv`
- `results/best_model_metrics.csv`
- `results/confusion_matrices.png`
- `results/confusion_matrices.pdf`

## Dataset

The included CSV files are:

| File | Rows | Format | Labels |
| --- | ---: | --- | ---: |
| `data/Dataset[DOCX_Total].csv` | 7,500 | Word `.docx` | 15 |
| `data/Dataset[PPTX_Total].csv` | 6,000 | PowerPoint `.pptx` | 12 |
| `data/Dataset[XLSX_Total].csv` | 6,000 | Excel `.xlsx` | 12 |

Each CSV contains:

- `filename`: sanitized sample filename.
- `contents`: fixed-length filename-token sequence used as model input.
- `Label`: source software label.

## Python API

```python
from document_source_identifier import classify_file

result = classify_file("path/to/sample.docx")
print(result["predicted_label"])
print(result["top"])
```

## Citation

The BibTeX entry will be updated after the paper is published. Until then, cite
the manuscript title and authors according to the venue instructions.

## License

Add the intended open-source license before public release.
