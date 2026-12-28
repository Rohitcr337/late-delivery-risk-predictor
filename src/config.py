from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Logical table name -> CSV file name inside RAW_DIR.
EXPECTED_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

# Date columns to parse as datetimes, per table. Tables not listed have none.
DATE_COLUMNS = {
    "orders": [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ],
    "order_items": ["shipping_limit_date"],
    "order_reviews": ["review_creation_date", "review_answer_timestamp"],
}

# Centroid lookups built from the geolocation, customers and sellers tables.
CITY_CENTROIDS_PATH = PROCESSED_DIR / "city_centroids.json"
STATE_CENTROIDS_PATH = PROCESSED_DIR / "state_centroids.json"
KEEP_TOP_CUSTOMER_CITIES = 500

# Brazil bounding box; geolocation points outside it are dropped.
BRAZIL_LAT_MIN = -34.0
BRAZIL_LAT_MAX = 6.0
BRAZIL_LON_MIN = -74.0
BRAZIL_LON_MAX = -34.0

# Stage 1 inputs, in the order the models expect them.
STAGE1_FEATURES = [
    "est_days",
    "n_items",
    "n_sellers",
    "total_price",
    "total_freight",
    "total_weight_g",
    "total_volume_cm3",
    "category",
    "mean_photos",
    "seller_state",
    "customer_state",
    "dist_km",
    "same_city",
    "same_state",
    "payment_type",
    "installments",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "ship_limit_days",
]

# Stage 2 inputs add the carrier handoff and approval delays to Stage 1.
STAGE2_FEATURES = STAGE1_FEATURES + ["carrier_days", "approve_hours"]

# Feature columns handled as categories by the models.
CATEGORICAL_FEATURES = ["category", "seller_state", "customer_state", "payment_type"]

# Numeric feature names, derived from the stage lists (never retyped).
NUMERIC_STAGE1 = [f for f in STAGE1_FEATURES if f not in CATEGORICAL_FEATURES]
NUMERIC_STAGE2 = [f for f in STAGE2_FEATURES if f not in CATEGORICAL_FEATURES]

# Columns that must never be model inputs: the delivered date and every
# order_reviews field (they are known only after delivery).
FORBIDDEN_FEATURES = [
    "order_delivered_customer_date",
    "review_id",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp",
]

# Saved order-level feature table (label, purchase time and every input).
FEATURES_PATH = PROCESSED_DIR / "features.csv"

# Time-based split: newest TEST_FRACTION of rows is the test set; inside the
# older part the newest VALID_FRACTION_OF_TRAIN rows are validation.
TEST_FRACTION = 0.25
VALID_FRACTION_OF_TRAIN = 0.20
RANDOM_STATE = 42

# Local MLflow tracking: a SQLite file inside the mlruns folder.
MLFLOW_DIR = PROJECT_ROOT / "mlruns"
EXPERIMENT_NAME = "late-delivery-risk"

# Final evaluation output (git-ignored) and minimum rows per monthly bucket.
RESULTS_PATH = PROJECT_ROOT / "reports" / "results_stage_comparison.json"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "model_summary.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "drift_report.md"
MIN_MONTH_ROWS = 500

# Rows sampled from the validation part for SHAP explanations.
EXPLAIN_SAMPLE_ROWS = 2000

# Feature drift (PSI): quantile bins for numeric features, watch/shift
# thresholds, proportion floor and the minimum rows per monthly comparison.
PSI_BINS = 10
PSI_WATCH = 0.10
PSI_SHIFT = 0.25
PSI_EPSILON = 1e-4
MIN_DRIFT_ROWS = 500

# Calibration: candidate methods and number of reliability bins.
CALIBRATION_METHODS = ("isotonic", "sigmoid")
RELIABILITY_BINS = 10

# Cost-based flagging threshold. The two costs are ASSUMPTIONS in arbitrary
# cost units (only their ratio matters), not measured values.
COST_FALSE_ALARM = 1.0
COST_MISSED_LATE = 5.0
THRESHOLD_GRID_STEP = 0.005

# Risk bands: the High cutoff is the cost-optimal threshold; the Medium
# cutoff is that threshold scaled down by this fraction.
MEDIUM_CUTOFF_FRACTION = 0.5
RISK_LABELS = ("Low", "Medium", "High")
THRESHOLDS_PATH = PROJECT_ROOT / "models" / "thresholds.json"

# Input limits learned from the train part, saved next to the thresholds.
LIMITS_PATH = PROJECT_ROOT / "models" / "limits.json"
# Ranges are widened by this fraction of their width on each side.
LIMIT_MARGIN = 0.10
API_NOTE = (
    "Predicted risk from order details, not live tracking. "
    "The cost figures behind the risk bands are assumptions."
)
APP_NAME = "ETA Guard"
APP_TAGLINE = "Two-stage delivery delay risk scoring"

# Geography-only ablation inputs.
GEOLOGY_FEATURES = [
    "dist_km",
    "same_city",
    "same_state",
    "seller_state",
    "customer_state",
]
