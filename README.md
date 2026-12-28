# Two-Stage Delivery Delay Risk Scoring System

Predicts which Olist e-commerce orders will arrive after their estimated delivery date.

## Data

This project uses the [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) on Kaggle. Credit: Olist. The data is **not** included in this repository.

To get the data: download the dataset from Kaggle and put the 9 CSV files into `data/raw/`.

License: to be confirmed on the Kaggle dataset page.

## How the tables join

```mermaid
erDiagram
    orders ||--o{ order_items : "order_id"
    orders ||--o{ order_payments : "order_id"
    orders ||--o| customers : "customer_id"
    order_items }o--|| products : "product_id"
    order_items }o--|| sellers : "seller_id"
    products }o--|| category_translation : "product_category_name"
    customers }o--o{ geolocation : "customer_zip_code_prefix = geolocation_zip_code_prefix"
    sellers }o--o{ geolocation : "seller_zip_code_prefix = geolocation_zip_code_prefix"
    orders -. "not used" .- order_reviews : "order_id"
```

`geolocation` is used only to get coordinates for zip code prefixes, which are averaged into city and state centroids. `order_reviews` is not used as a model input.

## Run with Docker

Prerequisite: the containers mount `models/`, `data/processed/` and `reports/` at run time — they are never baked into the images. The pipeline outputs must exist locally before `docker compose up`. At minimum the api service needs `models/stage1_calibrated.joblib`, `models/stage2_calibrated.joblib`, `models/thresholds.json`, `models/limits.json` and `data/processed/` (feature table and centroids); the ui service needs `reports/model_summary.json` for the Model tab. These are produced by the pipeline steps of Phases 2–6 (feature table, training, calibration, limits, summary — for example `python -m src.limits` and `python -m src.summary`).

Then build and start both services:

```
docker compose up --build
```

When both containers report healthy, open the dashboard at `http://localhost:8501` and the API docs at `http://localhost:8000/docs`. Stop everything with `docker compose down`.
