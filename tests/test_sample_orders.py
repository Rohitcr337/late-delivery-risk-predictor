import pandas as pd
import pytest

from app.schemas import OrderStage2

CSV_PATH = "sample/sample_orders.csv"
ID_COLUMNS = {"order_id", "customer_id", "seller_id", "product_id"}


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(CSV_PATH)


def test_row_count(sample):
    assert 10 <= len(sample) <= 20


def test_scenarios_unique(sample):
    assert sample["scenario"].is_unique
    assert sample["scenario"].notna().all()


def test_every_row_accepted_by_schema(sample):
    for _, row in sample.iterrows():
        data = row[row.index != "scenario"].dropna().to_dict()
        OrderStage2(**data)


def test_no_identifier_columns(sample):
    assert not (set(sample.columns) & ID_COLUMNS)


def test_state_and_category_coverage(sample):
    assert sample["customer_state"].nunique() >= 3
    assert sample["category"].nunique() >= 3
