"""Training CLI for OOXML document source classifiers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .constants import BATCH_SIZE, DEFAULT_MODEL_BY_FORMAT, EPOCHS, RANDOM_STATE
from .model_io import configure_tensorflow_logging, make_sequence_model, quiet_tensorflow_stderr, save_model_bundle
from .preprocessing import build_tokenizer, encode_sequences, paper_preprocess, parse_contents_cell

DATASET_BY_FORMAT = {
    "docx": "Dataset[DOCX_Total].csv",
    "pptx": "Dataset[PPTX_Total].csv",
    "xlsx": "Dataset[XLSX_Total].csv",
}


def infer_format_from_path(path: str | Path) -> str | None:
    name = Path(path).name.lower()
    if "docx" in name or "word" in name:
        return "docx"
    if "pptx" in name or "ppt" in name or "powerpoint" in name:
        return "pptx"
    if "xlsx" in name or "excel" in name:
        return "xlsx"
    return None


def load_training_csv(csv_path: str | Path):
    """Load `contents` and `Label` columns from a training CSV."""
    import pandas as pd
    from sklearn.preprocessing import LabelEncoder

    df = pd.read_csv(csv_path)
    required = {"contents", "Label"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV must contain {sorted(required)} columns. Missing: {sorted(missing)}")

    raw_lists = [parse_contents_cell(value) for value in df["contents"].values]
    sequences = [paper_preprocess(filename_list) for filename_list in raw_lists]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["Label"].astype(str).values)
    return sequences, y, label_encoder.classes_


def train_model(
    data_csv: str | Path,
    *,
    output_dir: str | Path,
    model_kind: str,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    val_split: float = 0.0,
    seed: int = RANDOM_STATE,
) -> Path:
    """Train a sequence classifier and save a reusable model bundle."""
    configure_tensorflow_logging()
    with quiet_tensorflow_stderr():
        import tensorflow as tf
    from sklearn.model_selection import train_test_split

    tf.get_logger().setLevel("ERROR")
    tf.keras.utils.set_random_seed(seed)
    sequences, y, classes = load_training_csv(data_csv)
    indices = np.arange(len(sequences))

    if 0 < val_split < 1:
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_split,
            random_state=seed,
            stratify=y,
        )
    else:
        train_idx = indices
        val_idx = np.array([], dtype=np.int32)

    train_sequences = [sequences[i] for i in train_idx]
    token_to_idx, vocab_size = build_tokenizer(train_sequences)
    X_train = encode_sequences(train_sequences, token_to_idx)
    y_train = y[train_idx]

    model = make_sequence_model(model_kind, vocab_size, len(classes))
    fit_kwargs = {
        "epochs": epochs,
        "batch_size": batch_size,
        "verbose": 1,
    }
    if len(val_idx) > 0:
        val_sequences = [sequences[i] for i in val_idx]
        X_val = encode_sequences(val_sequences, token_to_idx)
        fit_kwargs["validation_data"] = (X_val, y[val_idx])

    model.fit(X_train, y_train, **fit_kwargs)

    extra_config = {
        "training_samples": int(len(y_train)),
        "validation_samples": int(len(val_idx)),
        "data_csv": str(Path(data_csv)),
        "random_state": seed,
    }
    return save_model_bundle(
        output_dir,
        model,
        token_to_idx,
        classes,
        model_kind,
        extra_config=extra_config,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train an OOXML source classifier from a CSV with `contents` and `Label` columns."
    )
    parser.add_argument("--data", required=True, help="Training CSV path.")
    parser.add_argument(
        "--format",
        choices=tuple(DATASET_BY_FORMAT),
        default=None,
        help="Document format. If omitted, inferred from the CSV filename when possible.",
    )
    parser.add_argument(
        "--model",
        choices=("lstm", "gru", "rnn"),
        default=None,
        help="Sequence model type. Defaults to the paper's best model for the format.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output model bundle directory. Default: models/<format>.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--val-split", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    fmt = args.format or infer_format_from_path(args.data)
    if fmt is None:
        raise SystemExit("Could not infer document format. Pass --format docx, --format pptx, or --format xlsx.")

    model_kind = args.model or DEFAULT_MODEL_BY_FORMAT[fmt]
    output_dir = Path(args.out) if args.out else Path("models") / fmt
    model_path = train_model(
        args.data,
        output_dir=output_dir,
        model_kind=model_kind,
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_split=args.val_split,
        seed=args.seed,
    )
    print(f"Saved model: {model_path}")
    print(f"Bundle directory: {output_dir}")


if __name__ == "__main__":
    main()
