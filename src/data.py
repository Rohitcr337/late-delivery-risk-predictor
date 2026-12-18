from pathlib import Path

import pandas as pd

from src.config import DATE_COLUMNS, EXPECTED_FILES, RAW_DIR

_MISSING_MSG = (
    "Missing data file: {filename} (expected at {path}). "
    "Download the Olist Brazilian E-Commerce dataset from Kaggle "
    "(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) "
    "and place the CSV files into the data/raw/ folder."
)


def load_table(name, raw_dir=RAW_DIR):
    """Load one Olist table by logical name, parsing its date columns."""
    filename = EXPECTED_FILES[name]
    path = Path(raw_dir) / filename
    if not path.exists():
        raise FileNotFoundError(_MISSING_MSG.format(filename=filename, path=path))
    date_cols = DATE_COLUMNS.get(name, [])
    return pd.read_csv(path, parse_dates=date_cols)


def load_all(raw_dir=RAW_DIR):
    """Load every expected Olist table; returns {name: DataFrame}."""
    return {name: load_table(name, raw_dir=raw_dir) for name in EXPECTED_FILES}
