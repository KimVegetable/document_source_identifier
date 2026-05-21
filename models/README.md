# Pretrained Model Bundles

Each subdirectory is a complete model bundle:

```text
models/
├── docx/
│   ├── lstm_model.keras
│   ├── tokenizer.json
│   ├── classes.json
│   └── train_config.json
├── pptx/
│   ├── gru_model.keras
│   ├── tokenizer.json
│   ├── classes.json
│   └── train_config.json
└── xlsx/
    ├── gru_model.keras
    ├── tokenizer.json
    ├── classes.json
    └── train_config.json
```

The default inference command selects `docx`, `pptx`, or `xlsx` from the input
file extension. A custom bundle can be selected with `--model-dir`.
