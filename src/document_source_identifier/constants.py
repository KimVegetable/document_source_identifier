"""Project constants shared by training and inference."""

MAX_LEN = 30
RANDOM_STATE = 42
EPOCHS = 10
BATCH_SIZE = 64
RNN_UNITS = 30
DROPOUT = 0.2
EMBED_DIM = 64

SUPPORTED_EXTENSIONS = (".docx", ".pptx", ".xlsx", ".xlsm")

MODEL_CANDIDATES_BY_EXTENSION = {
    ".docx": ("docx", "docx_lstm", "docx_gru", "word"),
    ".pptx": ("pptx", "ppt_gru", "pptx_gru", "ppt", "powerpoint"),
    ".xlsx": ("xlsx", "xlsx_gru", "excel"),
    ".xlsm": ("xlsx", "xlsx_gru", "excel"),
}

DEFAULT_MODEL_BY_FORMAT = {
    "docx": "lstm",
    "pptx": "gru",
    "xlsx": "gru",
}
