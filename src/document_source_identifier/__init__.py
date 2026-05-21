"""Utilities for OOXML document source identification."""

from .preprocessing import feature_sequence_from_ooxml, paper_preprocess
from .predict import classify_file

__all__ = [
    "classify_file",
    "feature_sequence_from_ooxml",
    "paper_preprocess",
]
