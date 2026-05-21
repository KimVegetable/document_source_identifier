"""Inference CLI for OOXML document source classifiers."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .constants import MODEL_CANDIDATES_BY_EXTENSION, SUPPORTED_EXTENSIONS
from .model_io import has_model_bundle, load_model_bundle, quiet_tensorflow_stderr
from .preprocessing import encode_single, feature_sequence_from_ooxml


def _repo_models_root() -> Path:
    return Path(__file__).resolve().parents[2] / "models"


def default_models_root() -> Path:
    cwd_models = Path.cwd() / "models"
    if cwd_models.is_dir():
        return cwd_models
    return _repo_models_root()


def resolve_model_dir(file_path: str | Path, models_root: str | Path | None = None) -> Path:
    """Resolve the model bundle that matches the input document extension."""
    file_path = Path(file_path)
    root = Path(models_root) if models_root else default_models_root()
    ext = file_path.suffix.lower()
    if ext not in MODEL_CANDIDATES_BY_EXTENSION:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise ValueError(f"Unsupported extension {ext!r}. Supported extensions: {supported}.")

    for candidate in MODEL_CANDIDATES_BY_EXTENSION[ext]:
        model_dir = root / candidate
        if has_model_bundle(model_dir):
            return model_dir

    tried = ", ".join(MODEL_CANDIDATES_BY_EXTENSION[ext])
    raise FileNotFoundError(f"No model bundle for {ext} under {root}. Tried: {tried}.")


def classify_file(
    file_path: str | Path,
    *,
    model_dir: str | Path | None = None,
    models_root: str | Path | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Classify one `.docx`, `.pptx`, `.xlsx`, or `.xlsm` file."""
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    selected_model_dir = Path(model_dir) if model_dir else resolve_model_dir(file_path, models_root)
    model, token_to_idx, classes, _config = load_model_bundle(selected_model_dir)
    sequence = feature_sequence_from_ooxml(file_path)
    X = encode_single(sequence, token_to_idx)
    with quiet_tensorflow_stderr():
        probabilities = model.predict(X, verbose=0)
    predicted_index = int(np.argmax(probabilities, axis=1)[0])
    predicted_label = str(classes[predicted_index])

    k = max(1, min(top_k, len(classes)))
    order = np.argsort(probabilities[0])[-k:][::-1]
    top = [
        {"label": str(classes[int(index)]), "probability": float(probabilities[0, index])}
        for index in order
    ]
    return {
        "file": str(file_path),
        "model_dir": str(selected_model_dir),
        "predicted_index": predicted_index,
        "predicted_label": predicted_label,
        "top": top,
    }


def iter_input_files(input_path: str | Path, *, recursive: bool = False) -> Iterable[Path]:
    path = Path(input_path)
    if path.is_file():
        yield path
        return
    if not path.is_dir():
        raise FileNotFoundError(f"Input path not found: {path}")

    pattern = "**/*" if recursive else "*"
    for candidate in sorted(path.glob(pattern)):
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield candidate


def _write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["file", "model_dir", "predicted_label", "predicted_index", "top"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "file": row["file"],
                    "model_dir": row["model_dir"],
                    "predicted_label": row["predicted_label"],
                    "predicted_index": row["predicted_index"],
                    "top": "; ".join(f"{item['label']}={item['probability']:.6f}" for item in row["top"]),
                }
            )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Identify the authoring source of OOXML documents using internal ZIP-order features."
    )
    parser.add_argument("--file", default=None, help="Single OOXML file to classify.")
    parser.add_argument("--input", default=None, help="File or directory to classify.")
    parser.add_argument("--recursive", action="store_true", help="Search directories recursively.")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Explicit model bundle directory. If omitted, the bundle is selected from the file extension.",
    )
    parser.add_argument(
        "--models-root",
        default=None,
        help="Root directory containing docx/pptx/xlsx model bundles. Default: ./models when present.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default=None, help="Optional CSV path for batch predictions.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    input_path = args.file or args.input
    if not input_path:
        raise SystemExit("Pass --file path/to/document.docx or --input path/to/file-or-directory.")

    rows = []
    for file_path in iter_input_files(input_path, recursive=args.recursive):
        result = classify_file(
            file_path,
            model_dir=args.model_dir,
            models_root=args.models_root,
            top_k=args.top_k,
        )
        rows.append(result)
        print(f"{result['file']}")
        print(f"  model: {result['model_dir']}")
        print(f"  predicted: {result['predicted_label']} (index {result['predicted_index']})")
        for item in result["top"]:
            print(f"  {item['label']}: {item['probability']:.4f}")

    if args.output:
        _write_csv(args.output, rows)
        print(f"Wrote predictions: {args.output}")


if __name__ == "__main__":
    main()
