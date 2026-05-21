# Dataset

This directory contains the CSV datasets used for OOXML document source
identification.

| File | Rows | Format | Labels |
| --- | ---: | --- | ---: |
| `Dataset[DOCX_Total].csv` | 7,500 | Word `.docx` | 15 |
| `Dataset[PPTX_Total].csv` | 6,000 | PowerPoint `.pptx` | 12 |
| `Dataset[XLSX_Total].csv` | 6,000 | Excel `.xlsx` | 12 |

## Columns

- `filename`: sanitized sample filename. Local collection paths are not included.
- `contents`: list-like string of ordered internal OOXML member filenames after the
  preprocessing pipeline used in the paper.
- `Label`: source software label used as the supervised class.

The training CLI uses `contents` and `Label`.
