import json
import shutil
from pathlib import Path

import pandas as pd

from housing_service import (
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "raw"


def prepare_db(tmp_path):
    db_path = tmp_path / "test_housing.db"
    report_path = tmp_path / "quality_report.json"
    report = run_housing_etl(
        listings_path=RAW / "listings_raw.csv",
        areas_path=RAW / "areas.csv",
        db_path=db_path,
        report_path=report_path,
    )
    return db_path, report, report_path


def test_etl_cleans_data_and_keeps_missing_year_built(tmp_path):
    db_path, report, report_path = prepare_db(tmp_path)
    homes = query_all_listings(db_path)

    assert homes["listing_id"].is_unique
    assert (homes["price_crore"] > 0).all()
    assert homes["price_crore"].max() < 999
    assert homes["area_name"].notna().all()
    assert homes["year_built"].isna().sum() == 4
    assert "Bahria Town" not in homes["area_name"].unique()
    assert report["duplicate_listing_rows_removed"] == 1
    assert report["nonpositive_or_missing_price_rows_removed"] == 1
    assert report["price_outliers_removed"] == 1
    assert report["missing_year_built_retained"] == 4
    assert json.loads(report_path.read_text())["clean_listings_saved"] == len(homes)


def test_sqlite_summary_and_empty_area_queries(tmp_path):
    db_path, _, _ = prepare_db(tmp_path)
    summary = query_area_summary(db_path, min_listings=1)
    empty = query_empty_areas(db_path)

    assert not summary.empty
    assert (summary["listing_count"] >= 1).all()
    assert "Bahria Town" in empty["area_name"].tolist()
    assert "DHA Phase 6" in summary["area_name"].tolist()


def test_similar_homes_returns_ranked_matches(tmp_path):
    db_path, _, _ = prepare_db(tmp_path)
    matches = find_similar_homes(
        target_bedrooms=3,
        target_sqft=1800,
        target_budget=4.0,
        top_n=3,
        db_path=db_path,
    )

    assert len(matches) == 3
    assert matches["distance"].is_monotonic_increasing
    assert matches["match_pct"].between(0, 100).all()
    assert matches.iloc[0]["bedrooms"] == 3
