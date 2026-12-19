[README.md](https://github.com/user-attachments/files/36589342/README.md)
# Karachi Housing Finder — Assignment 2

A small data-cleaning and property exploration application built with **Pandas, SQLite, Streamlit, Matplotlib, and pytest**.

## Project contents

```text
04_takehome_karachi_housing/
├── app.py
├── housing_service.py
├── requirements.txt
├── README.md
├── data/
│   ├── raw/
│   │   ├── listings_raw.csv
│   │   └── areas.csv
│   └── cleaned/
│       ├── karachi_housing.db
│       └── quality_report.json
└── tests/
    └── test_housing.py
```

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the ETL

From this project directory:

```powershell
python housing_service.py
```

The script reads (but never edits) `data/raw/`, cleans the listings, replaces the `areas` and `listings` tables in `data/cleaned/karachi_housing.db`, and writes `data/cleaned/quality_report.json`.

Cleaning steps:
1. Remove duplicate `listing_id` values, keeping the first occurrence.
2. Normalize neighborhood spellings with trim/lowercase and `AREA_MAP`.
3. Remove missing/non-positive prices.
4. Remove price outliers above Q3 + 1.5 × IQR.
5. Retain all rows with missing `year_built`.

## Run the Streamlit dashboard

```powershell
streamlit run app.py
```

The dashboard lets a homebuyer select bedrooms, desired square footage, and budget in PKR Crore. It ranks homes by Euclidean distance after min-max scaling the three features. It also displays neighborhood and bedroom median-price charts, a size-versus-price scatter plot, and neighborhoods with no listings.

## Run tests

```powershell
pytest -v tests/test_housing.py
```

Tests create a separate SQLite database under pytest's `tmp_path`; they do not overwrite the dashboard database.

## Data and matching notes

- `price_crore` is expressed in PKR Crore.
- Match percentage is a normalized similarity score, not a prediction or guarantee.
- The target buyer's three values are transformed using the same minima and feature spans as the cleaned listings.
- `year_built` is allowed to remain null because the brief explicitly requires retaining those four records.
