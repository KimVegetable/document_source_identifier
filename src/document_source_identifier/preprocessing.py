"""Feature extraction and preprocessing for OOXML source identification."""

from __future__ import annotations

import ast
import math
import re
import zipfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .constants import MAX_LEN

_SPECIAL_CHARS = re.compile(r"[^A-Za-z0-9/._-]")
_NUMBERS = re.compile(r"\d+")


def parse_contents_cell(raw: object) -> list[str]:
    """Parse a CSV `contents` cell into a list of internal OOXML filenames."""
    if raw is None:
        return ["nan"] * MAX_LEN
    if isinstance(raw, float) and math.isnan(raw):
        return ["nan"] * MAX_LEN
    if isinstance(raw, list):
        return [str(x).strip() for x in raw]

    text = str(raw).strip()
    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return ["nan"] * MAX_LEN
    if not isinstance(parsed, list):
        return ["nan"] * MAX_LEN
    return [str(x).strip() for x in parsed]


def remove_special_chars(name: str) -> str:
    """Stage 2: remove non-semantic special characters from a filename token."""
    if name == "nan":
        return "nan"
    return _SPECIAL_CHARS.sub("", name)


def to_lowercase(name: str) -> str:
    """Stage 3: normalize filename token case."""
    if name == "nan":
        return "nan"
    return name.lower()


def remove_numbers(name: str) -> str:
    """Stage 4: remove object numbering from a filename token."""
    if name == "nan":
        return "nan"
    return _NUMBERS.sub("", name)


def dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    """Remove duplicate filename tokens without changing their first-seen order."""
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def paper_preprocess(filename_list: Sequence[str], *, max_len: int = MAX_LEN) -> list[str]:
    """
    Apply the preprocessing stages used in the paper.

    Stage 2 removes special characters, Stage 3 lowercases tokens, Stage 4
    removes numbers and duplicated filenames, and Stage 5 left-pads the sequence
    with `nan` to a fixed length.
    """
    cleaned: list[str] = []
    for filename in filename_list:
        token = remove_special_chars(str(filename).strip())
        token = to_lowercase(token)
        token = remove_numbers(token)
        cleaned.append(token if token else "empty")

    cleaned = dedupe_preserve_order(cleaned)
    while len(cleaned) < max_len:
        cleaned.insert(0, "nan")
    if len(cleaned) > max_len:
        cleaned = cleaned[-max_len:]
    return cleaned


def zip_internal_member_paths(path: str | Path) -> list[str]:
    """Return ordered internal member paths from an OOXML file, using ZIP order."""
    names: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/").strip("/")
            if name:
                names.append(name)
    return names


def feature_sequence_from_ooxml(path: str | Path) -> list[str]:
    """Extract and preprocess the OOXML internal filename sequence."""
    return paper_preprocess(zip_internal_member_paths(path))


def build_tokenizer(sequences: Sequence[Sequence[str]]) -> tuple[dict[str, int], int]:
    """Build a deterministic token-to-index map from training sequences."""
    token_to_idx = {"<pad>": 0, "<unk>": 1}
    next_index = 2
    for sequence in sequences:
        for token in sequence:
            if token not in token_to_idx:
                token_to_idx[token] = next_index
                next_index += 1
    return token_to_idx, next_index


def encode_sequences(
    sequences: Sequence[Sequence[str]],
    token_to_idx: dict[str, int],
    *,
    max_len: int = MAX_LEN,
) -> np.ndarray:
    """Encode filename-token sequences as a fixed-width integer array."""
    unknown = token_to_idx["<unk>"]
    encoded = np.zeros((len(sequences), max_len), dtype=np.int32)
    for row, sequence in enumerate(sequences):
        for col, token in enumerate(sequence[:max_len]):
            encoded[row, col] = token_to_idx.get(token, unknown)
    return encoded


def encode_single(sequence: Sequence[str], token_to_idx: dict[str, int]) -> np.ndarray:
    """Encode one filename-token sequence for model inference."""
    return encode_sequences([sequence], token_to_idx)
