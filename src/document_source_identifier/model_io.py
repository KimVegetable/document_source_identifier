"""Model bundle I/O for OOXML source classifiers."""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from .constants import DROPOUT, EMBED_DIM, MAX_LEN, RNN_UNITS


def configure_tensorflow_logging() -> None:
    """Suppress TensorFlow startup logs that obscure CLI prediction output."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    logging.getLogger("tensorflow").setLevel(logging.ERROR)


@contextmanager
def quiet_tensorflow_stderr():
    """Temporarily hide TensorFlow native startup logs written directly to stderr."""
    if os.environ.get("DSI_SHOW_TENSORFLOW_LOGS"):
        yield
        return

    with open(os.devnull, "w") as devnull:
        old_stderr = os.dup(2)
        try:
            os.dup2(devnull.fileno(), 2)
            yield
        finally:
            os.dup2(old_stderr, 2)
            os.close(old_stderr)


def read_json(path: str | Path) -> Any:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def write_json(path: str | Path, value: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def make_sequence_model(kind: str, vocab_size: int, num_classes: int):
    """Create the RNN/GRU/LSTM classifier used by the paper experiments."""
    configure_tensorflow_logging()
    with quiet_tensorflow_stderr():
        from tensorflow import keras
        from tensorflow.keras import layers
        import tensorflow as tf

    tf.get_logger().setLevel(logging.ERROR)

    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")
    x = layers.Embedding(vocab_size, EMBED_DIM, mask_zero=True)(inputs)
    x = layers.Dropout(DROPOUT)(x)
    if kind == "lstm":
        x = layers.LSTM(RNN_UNITS)(x)
    elif kind == "gru":
        x = layers.GRU(RNN_UNITS)(x)
    elif kind == "rnn":
        x = layers.SimpleRNN(RNN_UNITS)(x)
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    x = layers.Dropout(DROPOUT)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def model_file_from_config(model_dir: str | Path, config: dict[str, Any]) -> Path:
    kind = config["model_kind"]
    return Path(model_dir) / f"{kind}_model.keras"


def has_model_bundle(model_dir: str | Path) -> bool:
    model_dir = Path(model_dir)
    return (
        (model_dir / "train_config.json").is_file()
        and (model_dir / "tokenizer.json").is_file()
        and (model_dir / "classes.json").is_file()
    )


@lru_cache(maxsize=8)
def _load_model_bundle_cached(model_dir: str):
    """Load a saved Keras model and companion tokenizer/classes files."""
    configure_tensorflow_logging()
    with quiet_tensorflow_stderr():
        from tensorflow import keras
        import tensorflow as tf

    tf.get_logger().setLevel(logging.ERROR)

    model_dir = Path(model_dir)
    config_path = model_dir / "train_config.json"
    tokenizer_path = model_dir / "tokenizer.json"
    classes_path = model_dir / "classes.json"
    for path in (config_path, tokenizer_path, classes_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing artifact: {path}")

    config = read_json(config_path)
    tokenizer_data = read_json(tokenizer_path)
    classes = read_json(classes_path)
    model_path = model_file_from_config(model_dir, config)
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing model file: {model_path}")

    with quiet_tensorflow_stderr():
        model = keras.models.load_model(model_path)
    token_to_idx = {key: int(value) for key, value in tokenizer_data["token_to_idx"].items()}
    return model, token_to_idx, classes, config


def load_model_bundle(model_dir: str | Path):
    """Load a model bundle, caching it for repeated predictions in one process."""
    resolved = str(Path(model_dir).resolve())
    return _load_model_bundle_cached(resolved)


def save_model_bundle(
    model_dir: str | Path,
    model,
    token_to_idx: dict[str, int],
    classes: Sequence[str],
    model_kind: str,
    *,
    extra_config: dict[str, Any] | None = None,
) -> Path:
    """Save a Keras model, tokenizer, class names, and training config."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"{model_kind}_model.keras"
    model.save(model_path)
    write_json(model_dir / "tokenizer.json", {"token_to_idx": token_to_idx, "max_len": MAX_LEN})
    write_json(model_dir / "classes.json", list(classes))

    config = {
        "model_kind": model_kind,
        "vocab_size": max(token_to_idx.values()) + 1,
        "num_classes": len(classes),
        "max_len": MAX_LEN,
        "embed_dim": EMBED_DIM,
        "rnn_units": RNN_UNITS,
    }
    if extra_config:
        config.update(extra_config)
    write_json(model_dir / "train_config.json", config)
    return model_path
