"""
Take-Home Exercise Starter: Pure Pandas + NumPy + SQLite service
================================================================
Tasks 1-3 implemented. Verify with:
  pytest -v module2-class5-karachi-housing-finder/tests/test_housing.py
"""

import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

# Use this mapping in Task 1 to standardize messy raw neighborhood strings
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """
    Task 1: Build a repeatable (idempotent) ETL pipeline.
      - Input:  untouched areas_df (6 rows) and raw_listings_df (23 rows)
      - Output: (clean_df with 20 rows, report dict) + SQLite DB + quality_report.json
    """
    db_path = Path(db_path)
    # Work on copies so the raw inputs are never modified
    areas = areas_df.copy()
    clean = raw_listings_df.copy()
    report: dict = {"raw_listings": int(len(raw_listings_df))}

    # 1. Remove duplicate listing_id rows (H101 appears twice)
    before = len(clean)
    clean = clean.drop_duplicates(subset=["listing_id"], keep="first")
    report["duplicates_removed"] = int(before - len(clean))

    # 2. Normalize messy neighborhood strings and attach area_id
    clean["area_name"] = clean["area_raw"].astype(str).str.strip().str.lower().map(AREA_MAP)
    area_lookup = dict(zip(areas["area_name"], areas["area_id"]))
    clean["area_id"] = clean["area_name"].map(area_lookup)
    report["unmapped_areas"] = int(clean["area_id"].isna().sum())

    # 3a. Drop impossible negative / zero prices
    clean["price_crore"] = pd.to_numeric(clean["price_crore"], errors="coerce")
    bad_price_mask = clean["price_crore"] <= 0
    report["negative_prices_dropped"] = int(bad_price_mask.sum())
    clean = clean[~bad_price_mask]

    # 3b. Drop extreme outliers above Q3 + 1.5 * IQR (e.g. the 999.0 Cr typo)
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)
    upper_limit = q3 + 1.5 * (q3 - q1)
    outlier_mask = clean["price_crore"] > upper_limit
    report["outlier_prices_dropped"] = int(outlier_mask.sum())
    report["price_upper_limit_crore"] = round(float(upper_limit), 2)
    clean = clean[~outlier_mask]

    # 4. Avoid silent data loss: blank year_built is optional, so keep those rows (no blind dropna)
    report["missing_year_built_kept"] = int(clean["year_built"].isna().sum())

    keep_cols = [
        "listing_id", "title", "area_id", "area_name",
        "bedrooms", "baths", "sqft", "price_crore", "year_built",
    ]
    clean = clean[keep_cols].reset_index(drop=True)
    clean["year_built"] = clean["year_built"].astype("Int64")
    report["clean_listings"] = int(len(clean))

    # 5. Load into SQLite (replace = repeatable) and write the quality report
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        areas.to_sql("areas", conn, if_exists="replace", index=False)
        clean.to_sql("listings", conn, if_exists="replace", index=False)

    report_path = db_path.parent / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return clean, report


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Task 2a: Return all clean listings joined with neighborhood `zone` from SQLite."""
    sql = """
        SELECT l.listing_id, l.title, a.area_name, a.zone,
               l.bedrooms, l.baths, l.sqft, l.price_crore, l.year_built
        FROM listings l
        INNER JOIN areas a ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC;
    """
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(sql, conn)
    df["year_built"] = df["year_built"].astype("Int64")
    # Stretch: Price per Sq Ft (PKR) for easier comparison between homes of different sizes
    df["price_per_sqft_pkr"] = (df["price_crore"] * 10_000_000 / df["sqft"]).round(0)
    return df


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Task 2b: INNER JOIN + GROUP BY + parameterized HAVING COUNT(l.listing_id) >= ?."""
    sql = """
        SELECT a.area_name,
               a.zone,
               COUNT(l.listing_id)          AS listings,
               ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
               ROUND(AVG(l.sqft), 0)        AS avg_sqft
        FROM listings l
        INNER JOIN areas a ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC;
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=(int(min_listings),))


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Task 2c: LEFT JOIN + WHERE l.listing_id IS NULL to find areas with zero listings."""
    sql = """
        SELECT a.area_id, a.area_name, a.zone
        FROM areas a
        LEFT JOIN listings l ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name;
    """
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Task 3: Rank the closest matching Karachi homes by [bedrooms, sqft, price_crore].
    Uses min-max scaling (0..1) + Euclidean distance (`np.linalg.norm(home_vec - target_vec)`).
    """
    if listings_df.empty:
        return listings_df.assign(match_pct=pd.Series(dtype=float))

    # 1. Feature matrix
    raw_matrix = listings_df[MATCH_FEATURE_COLS].to_numpy(dtype=np.float64)

    # 2. Min-max scale each column onto a 0..1 ruler (guard against zero span)
    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)
    span = col_max - col_min
    safe_span = np.where(span == 0, 1.0, span)
    norm_matrix = (raw_matrix - col_min) / safe_span

    # 3. Scale the buyer's target with the SAME min and span
    target_raw = np.array(
        [float(target_bedrooms), float(target_sqft), float(target_price_crore)], dtype=np.float64
    )
    target_norm = (target_raw - col_min) / safe_span

    # 4. Euclidean distance per home -> 0..100% match score
    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))
    match_scores = []
    for i in range(norm_matrix.shape[0]):
        dist = float(np.linalg.norm(norm_matrix[i] - target_norm))
        match_scores.append(round(max(0.0, 1.0 - dist / max_dist) * 100, 1))

    # 5. Rank and return the top_n closest homes
    ranked = listings_df.copy()
    ranked["match_pct"] = match_scores
    ranked = ranked.sort_values("match_pct", ascending=False, kind="stable")
    return ranked.head(top_n).reset_index(drop=True)
