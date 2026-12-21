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
