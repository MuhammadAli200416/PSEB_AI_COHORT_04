# Karachi Housing Finder (Module 2 Take-Home, Assignment 2)

A Karachi property portal has messy raw listings: inconsistent neighborhood spellings (`" dha phase 6 "`, `"DHA-6"`, `"gulshan"`), a duplicate listing (`H101`), broken prices (`-2.5` Cr and a `999.0` Cr typo) and blank `year_built` values. This project cleans them into SQLite and gives homebuyers a Streamlit app to find the closest matching homes and compare honest price charts.

## What it does

| Task | Where | What |
|---|---|---|
| 1. ETL pipeline | `housing_service.py` → `run_housing_etl` | Removes the duplicate `listing_id`, maps messy area names with `AREA_MAP` and attaches `area_id`, drops prices `<= 0` and outliers above `Q3 + 1.5 * IQR`, keeps the 4 rows with blank `year_built` (no blind `dropna()`), saves `areas` and `listings` to `data/cleaned/karachi_housing.db` (`if_exists="replace"`) and writes `data/cleaned/quality_report.json`. 23 raw rows → 20 clean homes. |
| 2. SQL joins | `housing_service.py` | `query_all_listings` (INNER JOIN), `query_area_summary` (GROUP BY + parameterized `HAVING COUNT(...) >= ?`), `query_empty_areas` (LEFT JOIN ... `IS NULL`, returns Bahria Town). |
| 3. Closest home matcher | `housing_service.py` → `find_similar_homes` | Min-max scales bedrooms, sqft and price (and the buyer's target with the same min and span), ranks homes by Euclidean distance and converts it to a 0-100% `match_pct`. |
| 4. Honest charts | `app.py` (view 3) | Median price by neighborhood, median price by bedrooms (2-5 Bed), sqft vs price scatter colored by neighborhood. Every y-axis starts at 0, bars have value labels, and each chart has a "How to read" caption. |
| Stretch | `housing_service.py` | `price_per_sqft_pkr` column (`price_crore * 10_000_000 / sqft`) shown in the matcher table. |

`data/raw/` is kept untouched; all cleaning happens in code.

## Setup (from the repo root)

```bash
cd module2-class5-karachi-housing-finder
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the tests

```bash
pytest -v tests/test_housing.py
```

Expected result: **3 passed** (ETL is clean and repeatable, SQL joins and HAVING, closest-home matcher).

## Run the app

```bash
streamlit run app.py
```

Views: **Find Similar Homes**, **Neighborhood SQL Explorer**, **Honest EDA Charts** and **Raw vs Clean ETL Audit**.

## Quality report (`data/cleaned/quality_report.json`)

```json
{
  "raw_listings": 23,
  "duplicates_removed": 1,
  "unmapped_areas": 0,
  "negative_prices_dropped": 1,
  "outlier_prices_dropped": 1,
  "price_upper_limit_crore": 11.15,
  "missing_year_built_kept": 4,
  "clean_listings": 20
}
```

## Why Euclidean distance and not cosine similarity?

Cosine similarity only compares direction, so a 2 bed, 1000 sqft, 1.5 Cr flat and a 4 bed, 2000 sqft, 3.0 Cr house would look identical. Euclidean distance on min-max scaled features compares actual size and price, and scaling stops sqft (in the thousands) from drowning out bedrooms (2-5).

## Project layout

- `housing_service.py` - ETL, SQLite queries and the matcher
- `app.py` - Streamlit UI and the 3 charts
- `tests/test_housing.py` - pytest suite
- `data/raw/` - untouched source CSVs (`areas.csv`, `listings_raw.csv`)
- `data/cleaned/` - created by the ETL (ignored by git via `*.db`)
