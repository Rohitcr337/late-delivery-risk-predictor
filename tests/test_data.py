import pandas as pd
import pytest

from src.config import EXPECTED_FILES
from src.data import load_all, load_table

ORDERS_CSV = (
    "order_id,customer_id,order_status,order_purchase_timestamp,"
    "order_approved_at,order_delivered_carrier_date,"
    "order_delivered_customer_date,order_estimated_delivery_date\n"
    "0001,c1,delivered,2018-01-01 10:00:00,2018-01-01 11:00:00,"
    "2018-01-05 09:00:00,2018-01-06 12:00:00,2018-01-10 00:00:00\n"
)


def _write_all_tables(raw_dir):
    """Write a minimal valid CSV for every expected table."""
    for name, filename in EXPECTED_FILES.items():
        (raw_dir / filename).write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    # orders needs its real date columns for the parse check
    (raw_dir / EXPECTED_FILES["orders"]).write_text(ORDERS_CSV, encoding="utf-8")
    # order_items and order_reviews need their date columns present
    (raw_dir / EXPECTED_FILES["order_items"]).write_text(
        "order_id,shipping_limit_date\n0001,2018-01-08 00:00:00\n",
        encoding="utf-8",
    )
    (raw_dir / EXPECTED_FILES["order_reviews"]).write_text(
        "review_id,order_id,review_creation_date,review_answer_timestamp\n"
        "r1,0001,2018-01-07 10:00:00,2018-01-08 10:00:00\n",
        encoding="utf-8",
    )


def test_load_table_parses_dates(tmp_path):
    (tmp_path / EXPECTED_FILES["orders"]).write_text(ORDERS_CSV, encoding="utf-8")
    df = load_table("orders", raw_dir=tmp_path)
    assert len(df) == 1
    assert pd.api.types.is_datetime64_any_dtype(df["order_purchase_timestamp"])
    assert df.loc[0, "order_purchase_timestamp"] == pd.Timestamp("2018-01-01 10:00:00")
    assert df.loc[0, "order_delivered_customer_date"] == pd.Timestamp("2018-01-06 12:00:00")


def test_load_table_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError) as excinfo:
        load_table("orders", raw_dir=tmp_path)
    message = str(excinfo.value)
    assert EXPECTED_FILES["orders"] in message
    assert "Kaggle" in message
    assert "data/raw" in message


def test_load_all_returns_every_table(tmp_path):
    _write_all_tables(tmp_path)
    tables = load_all(raw_dir=tmp_path)
    assert set(tables) == set(EXPECTED_FILES)
    assert isinstance(tables["orders"], pd.DataFrame)
    assert pd.api.types.is_datetime64_any_dtype(tables["order_items"]["shipping_limit_date"])
