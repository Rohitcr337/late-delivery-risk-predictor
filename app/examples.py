"""Load and apply hand-written example orders from sample/sample_orders.csv."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, MutableMapping, Optional

from src.config import PROJECT_ROOT

DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "sample" / "sample_orders.csv"
STATE_AVERAGE_OPTION = "Use state average"
NOT_SPECIFIED_OPTION = "Not specified"

MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
WEEKDAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

INT_FIELDS = (
    "n_items",
    "n_sellers",
    "installments",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
)
FLOAT_FIELDS = (
    "est_days",
    "total_price",
    "total_freight",
    "total_weight_g",
    "total_volume_cm3",
    "mean_photos",
    "ship_limit_days",
    "carrier_days",
    "approve_hours",
)

# Chosen from the real two-stage scoring check of sample/sample_orders.csv:
# 1. Low risk at both stages (0.8% -> 1.1%), PR->PR, has category & payment_type.
# 2. Medium at Stage 1 (13.8%) -> High at Stage 2 (20.4%), SP->RJ, has category & payment_type.
# 3. Long-distance south route (SP->RS, 9.2% -> 8.1%), has category & payment_type.
EXAMPLE_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "tiny book, quick local delivery",
        "Low-risk local order",
        "PR to PR small book parcel with quick carrier handoff (low risk at both stages).",
    ),
    (
        "cross-state electronics, heavy box",
        "Medium to High after handoff",
        "SP to RJ heavy electronics box; Medium at purchase, High after slow handoff.",
    ),
    (
        "heavy appliance, long distance south",
        "Long-distance order",
        "SP to RS heavy appliance shipment with a longer estimated delivery window.",
    ),
)

_CLEAR_RESULT_KEYS = (
    "stage1_result",
    "stage1_error",
    "stage1_payload",
    "stage2_result",
    "stage2_error",
    "stage2_payload",
)


@dataclass(frozen=True)
class ExampleOrder:
    """One hand-written example order used to populate the Score form."""

    label: str
    description: str
    scenario: str
    values: dict[str, Any]


def parse_sample_row(raw: dict[str, str]) -> dict[str, Any]:
    """Parse one CSV dict row from ``sample/sample_orders.csv`` into typed values."""
    parsed: dict[str, Any] = {}
    for key, val in raw.items():
        if key == "scenario":
            continue
        text = "" if val is None else str(val).strip()
        if text == "":
            parsed[key] = None
        elif key in INT_FIELDS:
            parsed[key] = int(float(text))
        elif key in FLOAT_FIELDS:
            parsed[key] = float(text)
        else:
            parsed[key] = text
    return parsed


def load_sample_rows(path: Path | str = DEFAULT_SAMPLE_PATH) -> list[dict[str, Any]]:
    """Load all rows from ``sample/sample_orders.csv`` as dicts with ``scenario`` and ``values``."""
    csv_path = Path(path)
    if not csv_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            scenario = (raw.get("scenario") or "").strip()
            if not scenario:
                continue
            rows.append({"scenario": scenario, "values": parse_sample_row(raw)})
    return rows


def load_examples(
    path: Path | str = DEFAULT_SAMPLE_PATH,
    specs: tuple[tuple[str, str, str], ...] = EXAMPLE_SPECS,
) -> list[ExampleOrder]:
    """Return the three chosen example orders from ``sample/sample_orders.csv``."""
    rows = load_sample_rows(path)
    if len(rows) < 3:
        return []
    by_scenario = {r["scenario"]: r["values"] for r in rows}
    examples: list[ExampleOrder] = []
    for scenario, label, description in specs:
        values = by_scenario.get(scenario)
        if values is None:
            return []
        examples.append(
            ExampleOrder(
                label=label,
                description=description,
                scenario=scenario,
                values=dict(values),
            )
        )
    return examples if len(examples) == 3 else []


def apply_order_values(
    values: dict[str, Any],
    session_state: MutableMapping[str, Any],
) -> None:
    """Write one order's values into the Score form's session-state keys.

    States are written before cities so filtered city dropdowns match the state.
    Stage 2 inputs are populated while keeping the Stage 2 toggle untouched.
    Any prior prediction or error is cleared so the user can review and re-score.
    """
    # Route states FIRST so city options depend on the right state.
    session_state["score_seller_state"] = values.get("seller_state")
    session_state["score_customer_state"] = values.get("customer_state")
    session_state["score_seller_city"] = values.get("seller_city") or STATE_AVERAGE_OPTION
    session_state["score_customer_city"] = (
        values.get("customer_city") or STATE_AVERAGE_OPTION
    )

    # Order group.
    session_state["score_category"] = values.get("category") or NOT_SPECIFIED_OPTION
    session_state["score_total_price"] = (
        float(values["total_price"]) if values.get("total_price") is not None else None
    )
    session_state["score_total_freight"] = (
        float(values["total_freight"]) if values.get("total_freight") is not None else None
    )
    session_state["score_total_weight_g"] = (
        float(values["total_weight_g"])
        if values.get("total_weight_g") is not None
        else None
    )
    session_state["score_total_volume_cm3"] = (
        float(values["total_volume_cm3"])
        if values.get("total_volume_cm3") is not None
        else None
    )
    session_state["score_n_items"] = (
        int(values["n_items"]) if values.get("n_items") is not None else None
    )
    session_state["score_n_sellers"] = (
        int(values["n_sellers"]) if values.get("n_sellers") is not None else None
    )

    # Timing group.
    session_state["score_est_days"] = (
        float(values["est_days"]) if values.get("est_days") is not None else None
    )
    session_state["score_ship_limit_days"] = (
        float(values["ship_limit_days"])
        if values.get("ship_limit_days") is not None
        else None
    )
    month_idx = values.get("purchase_month")
    session_state["score_purchase_month"] = (
        MONTH_NAMES[int(month_idx) - 1]
        if month_idx is not None and 1 <= int(month_idx) <= 12
        else None
    )
    weekday_idx = values.get("purchase_weekday")
    session_state["score_purchase_weekday"] = (
        WEEKDAY_NAMES[int(weekday_idx)]
        if weekday_idx is not None and 0 <= int(weekday_idx) <= 6
        else None
    )
    hour_val = values.get("purchase_hour")
    session_state["score_purchase_hour"] = int(hour_val) if hour_val is not None else None

    # Payment group.
    session_state["score_payment_type"] = (
        values.get("payment_type") or NOT_SPECIFIED_OPTION
    )
    session_state["score_installments"] = (
        int(values["installments"]) if values.get("installments") is not None else None
    )

    # Stage 2 inputs stay hidden until the toggle is enabled.
    session_state["stage2_carrier_days"] = (
        float(values["carrier_days"]) if values.get("carrier_days") is not None else None
    )
    session_state["stage2_approve_hours"] = (
        float(values["approve_hours"]) if values.get("approve_hours") is not None else None
    )

    session_state["score_submitted"] = False
    for key in _CLEAR_RESULT_KEYS:
        session_state[key] = None


def apply_example(
    example: ExampleOrder,
    session_state: MutableMapping[str, Any],
) -> None:
    """Populate the Score form from an ``ExampleOrder``."""
    apply_order_values(example.values, session_state)
