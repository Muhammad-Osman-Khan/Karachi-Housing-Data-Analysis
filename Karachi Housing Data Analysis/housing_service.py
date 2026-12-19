"""ETL, SQLite queries, and nearest-home matching for Karachi housing data."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
CLEAN_DIR = PROJECT_DIR / "data" / "cleaned"
DEFAULT_DB_PATH = CLEAN_DIR / "karachi_housing.db"

# Map every observed spelling to the canonical area_name in areas.csv.
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan": "Gulshan-e-Iqbal",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
}


def run_housing_etl(
    listings_path: str | Path | None = None,
    areas_path: str | Path | None = None,
    db_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Clean raw listings, save normalized tables to SQLite, and write a QA report.

    The input CSV files are only read; they are never modified. Missing
    year_built values are intentionally retained.
    """
    listings_path = Path(listings_path) if listings_path else RAW_DIR / "listings_raw.csv"
    areas_path = Path(areas_path) if areas_path else RAW_DIR / "areas.csv"
    db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
    report_path = Path(report_path) if report_path else CLEAN_DIR / "quality_report.json"

    raw_listings = pd.read_csv(listings_path)
    areas = pd.read_csv(areas_path)

    required_listing_cols = {
        "listing_id", "title", "area_raw", "bedrooms", "baths",
        "sqft", "price_crore", "year_built"
    }
    missing_cols = required_listing_cols - set(raw_listings.columns)
    if missing_cols:
        raise ValueError(f"Listings CSV is missing columns: {sorted(missing_cols)}")

    rows_read = int(len(raw_listings))
    duplicate_mask = raw_listings.duplicated(subset=["listing_id"], keep="first")
    duplicate_rows_removed = int(duplicate_mask.sum())
    cleaned = raw_listings.loc[~duplicate_mask].copy()

    # Required normalization: trim, lowercase, then map to canonical area names.
    cleaned["area_name"] = (
        cleaned["area_raw"].astype("string").str.strip().str.lower().map(AREA_MAP)
    )
    unmapped = sorted(cleaned.loc[cleaned["area_name"].isna(), "area_raw"].dropna().unique().tolist())
    if unmapped:
        raise ValueError(f"Unmapped area spellings found: {unmapped}")

    cleaned["price_crore"] = pd.to_numeric(cleaned["price_crore"], errors="coerce")
    invalid_price_mask = cleaned["price_crore"].isna() | (cleaned["price_crore"] <= 0)
    nonpositive_or_missing_prices_removed = int(invalid_price_mask.sum())
    cleaned = cleaned.loc[~invalid_price_mask].copy()

    # IQR outlier cutoff is calculated after duplicate and non-positive removal.
    q1 = float(cleaned["price_crore"].quantile(0.25))
    q3 = float(cleaned["price_crore"].quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    outlier_mask = cleaned["price_crore"] > upper_fence
    price_outliers_removed = int(outlier_mask.sum())
    cleaned = cleaned.loc[~outlier_mask].copy()

    # Attach the authoritative area_id from areas.csv.
    area_lookup = areas[["area_id", "area_name", "zone"]].copy()
    cleaned = cleaned.merge(area_lookup[["area_id", "area_name"]], on="area_name", how="left", validate="many_to_one")
    if cleaned["area_id"].isna().any():
        missing_areas = cleaned.loc[cleaned["area_id"].isna(), "area_name"].unique().tolist()
        raise ValueError(f"Canonical areas missing from areas.csv: {missing_areas}")

    # Retain null year_built values; no blanket dropna is used.
    missing_year_built_retained = int(cleaned["year_built"].isna().sum())

    # Keep only useful columns, with area_id as a foreign-key-style relationship.
    listing_columns = [
        "listing_id", "title", "area_id", "bedrooms", "baths",
        "sqft", "price_crore", "year_built"
    ]
    clean_listings = cleaned[listing_columns].copy()
    clean_listings["bedrooms"] = pd.to_numeric(clean_listings["bedrooms"], errors="coerce").astype("Int64")
    clean_listings["baths"] = pd.to_numeric(clean_listings["baths"], errors="coerce").astype("Int64")
    clean_listings["sqft"] = pd.to_numeric(clean_listings["sqft"], errors="coerce")
    clean_listings["year_built"] = pd.to_numeric(clean_listings["year_built"], errors="coerce").astype("Int64")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        areas.to_sql("areas", connection, if_exists="replace", index=False)
        clean_listings.to_sql("listings", connection, if_exists="replace", index=False)
        connection.execute("CREATE INDEX IF NOT EXISTS idx_listings_area_id ON listings(area_id)")
        connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_listings_listing_id ON listings(listing_id)")

    report = {
        "source_listings": str(listings_path),
        "source_areas": str(areas_path),
        "rows_read": rows_read,
        "duplicate_listing_rows_removed": duplicate_rows_removed,
        "nonpositive_or_missing_price_rows_removed": nonpositive_or_missing_prices_removed,
        "price_outliers_removed": price_outliers_removed,
        "price_outlier_rule": "price_crore > Q3 + 1.5 * IQR",
        "price_q1_crore": round(q1, 4),
        "price_q3_crore": round(q3, 4),
        "price_iqr_crore": round(iqr, 4),
        "upper_outlier_fence_crore": round(upper_fence, 4),
        "clean_listings_saved": int(len(clean_listings)),
        "areas_saved": int(len(areas)),
        "missing_year_built_retained": missing_year_built_retained,
        "unmapped_area_spellings": unmapped,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _ensure_database(db_path: str | Path | None = None) -> Path:
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    if not path.exists():
        run_housing_etl(db_path=path)
    return path


def query_all_listings(db_path: str | Path | None = None) -> pd.DataFrame:
    """Return every cleaned listing with its neighborhood and zone."""
    path = _ensure_database(db_path)
    sql = """
        SELECT l.listing_id, l.title, l.area_id, a.area_name, a.zone,
               l.bedrooms, l.baths, l.sqft, l.price_crore, l.year_built,
               ROUND((l.price_crore * 10000000.0) / NULLIF(l.sqft, 0), 2) AS price_per_sqft
        FROM listings AS l
        INNER JOIN areas AS a ON l.area_id = a.area_id
        ORDER BY l.listing_id
    """
    with sqlite3.connect(path) as connection:
        return pd.read_sql_query(sql, connection)


def query_area_summary(
    db_path: str | Path | None = None,
    min_listings: int = 1,
) -> pd.DataFrame:
    """Summarize listing counts and price ranges, using parameterized HAVING."""
    path = _ensure_database(db_path)
    sql = """
        SELECT a.area_id, a.area_name, a.zone,
               COUNT(l.listing_id) AS listing_count,
               ROUND(AVG(l.price_crore), 3) AS average_price_crore,
               ROUND(MIN(l.price_crore), 3) AS minimum_price_crore,
               ROUND(MAX(l.price_crore), 3) AS maximum_price_crore
        FROM areas AS a
        INNER JOIN listings AS l ON l.area_id = a.area_id
        GROUP BY a.area_id, a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY a.area_name
    """
    with sqlite3.connect(path) as connection:
        return pd.read_sql_query(sql, connection, params=(int(min_listings),))


def query_empty_areas(db_path: str | Path | None = None) -> pd.DataFrame:
    """Return neighborhoods with no cleaned listings (including Bahria Town)."""
    path = _ensure_database(db_path)
    sql = """
        SELECT a.area_id, a.area_name, a.zone
        FROM areas AS a
        LEFT JOIN listings AS l ON l.area_id = a.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name
    """
    with sqlite3.connect(path) as connection:
        return pd.read_sql_query(sql, connection)


def find_similar_homes(
    target_bedrooms: float,
    target_sqft: float,
    target_budget: float,
    top_n: int = 5,
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    """Find closest homes by Euclidean distance in min-max scaled feature space.

    All three buyer targets are scaled using the corresponding cleaned-data
    minimum and span. Distance is converted to a 0-100 match percentage using
    the maximum possible 3-feature normalized distance, sqrt(3).
    """
    homes = query_all_listings(db_path)
    if homes.empty:
        return homes.assign(distance=pd.Series(dtype=float), match_pct=pd.Series(dtype=float))

    features = ["bedrooms", "sqft", "price_crore"]
    values = homes[features].astype(float)
    minima = values.min()
    spans = (values.max() - minima).replace(0, 1)
    scaled_homes = (values - minima) / spans

    target = pd.Series(
        {"bedrooms": float(target_bedrooms), "sqft": float(target_sqft), "price_crore": float(target_budget)}
    )
    scaled_target = (target - minima) / spans
    distances = np.sqrt(((scaled_homes - scaled_target) ** 2).sum(axis=1))

    result = homes.copy()
    result["distance"] = distances
    result["match_pct"] = ((1 - result["distance"] / np.sqrt(3)) * 100).clip(0, 100).round(2)
    result = result.sort_values(["distance", "listing_id"], ascending=[True, True]).head(max(1, int(top_n)))
    return result.reset_index(drop=True)


if __name__ == "__main__":
    print(json.dumps(run_housing_etl(), indent=2))
