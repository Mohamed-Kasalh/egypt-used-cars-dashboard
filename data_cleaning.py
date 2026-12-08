"""
data_cleaning.py
Preprocessing pipeline for the Hatla2ee used-cars dataset (Lectures 3-4: Data Preprocessing).

Steps, each one is a small function that can be explained on its own:
  1. load the raw CSV            4. missing values (report + strategies)
  2. remove duplicate ads        5. invalid values (noisy data) and outliers
  3. fix data types              6. feature engineering (car age)
The file also stores the cars that users add through the dashboard (data entry).
"""
import csv
import io
import threading
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "data" / "hatla2ee_scraped_data.csv"
ADDED_PATH = BASE_DIR / "data" / "added_cars.csv"
REFERENCE_YEAR = 2024  # the ads were scraped between Oct 2023 and Feb 2024
ADDED_COLS = ["brand", "model", "year", "km", "trans", "city", "price", "date"]
TEMPLATE_CSV = "brand,model,year,km,trans,city,price\nHyundai,Elantra,2019,70000,Automatic,Cairo,750000\n"


# ---------- Step 1: load ----------
def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


# ---------- Step 2: duplicates ----------
def remove_duplicates(df):
    """The same ad (same Item URL) is scraped on several days: keep its first appearance."""
    df = df.sort_values("Date Displayed")
    return df.drop_duplicates(subset="Item URL", keep="first")


# ---------- Step 3: data types ----------
def to_number(s):
    """'2,800,000 EGP' -> 2800000.0 and '300 Km' -> 300.0 (text that is not a number becomes NaN)."""
    return pd.to_numeric(s.astype(str).str.replace(r"[^\d.]", "", regex=True), errors="coerce")


def fix_types(df):
    """Build a tidy table with the right types. Irrelevant columns (URL, AC, power steering...) are dropped."""
    out = pd.DataFrame(index=df.index)
    out["brand"] = df["Make"].str.strip()
    out["model"] = df["Model"].str.strip()
    # the model year is the last 4-digit number inside the ad title, e.g. "Kia Sportage 2024"
    out["year"] = pd.to_numeric(df["Name"].str.extract(r"\b((?:19|20)\d{2})\s*$")[0], errors="coerce")
    out["km"] = to_number(df["Mileage"])
    out["price"] = to_number(df["Price"])
    out["trans"] = np.where(df["Automatic Transmission"] == "Yes", "Automatic", "Manual")
    out["city"] = df["City"].str.strip()
    out["color"] = df["Color"].str.strip()
    out["date"] = pd.to_datetime(df["Date Displayed"], errors="coerce")
    return out.reset_index(drop=True)


# ---------- Step 4: missing values ----------
def missing_report(df):
    """Count and percentage of missing values per column."""
    m = df.isna().sum()
    return pd.DataFrame({"missing": m, "percent": (m / len(df) * 100).round(2)})


def handle_missing_km(df, strategy="median_by_year"):
    """Strategies from Lecture 3: drop the rows, or impute with the mean / median.
    'median_by_year' fills each car with the median km of cars of the same model year (uses groupby + transform)."""
    df = df.copy()
    df["km_was_missing"] = df["km"].isna()
    if strategy == "drop":
        return df.dropna(subset=["km"])
    if strategy == "mean":
        df["km"] = df["km"].fillna(df["km"].mean())
    elif strategy == "median":
        df["km"] = df["km"].fillna(df["km"].median())
    else:
        df["km"] = df["km"].fillna(df.groupby("year")["km"].transform("median"))
        df["km"] = df["km"].fillna(df["km"].median())  # years that have no km at all
    return df


# ---------- Step 5: invalid values and outliers ----------
def drop_invalid(df):
    """Noisy data: remove impossible values (tiny prices, years before 1990, rows without brand/model/city)."""
    keep = (
        df["price"].ge(30_000)
        & df["year"].between(1990, REFERENCE_YEAR)
        & df[["brand", "model", "city"]].notna().all(axis=1)
    )
    df = df[keep].copy()
    # impossible mileage (> 500,000 km, or almost 0 km on an old car) is treated as missing
    bad_km = (df["km"] > 500_000) | ((df["km"] < 100) & (df["year"] <= REFERENCE_YEAR - 2))
    df.loc[bad_km, "km"] = np.nan
    df["year"] = df["year"].astype(int)
    return df


def iqr_bounds(s, k=1.5):
    """IQR rule: a value is an outlier if it is below Q1 - 1.5*IQR or above Q3 + 1.5*IQR."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


# ---------- Whole pipeline ----------
def run_pipeline(km_strategy="median_by_year", remove_price_outliers=False):
    """Returns (clean_dataframe, rows_after_each_step, missing_report_before_cleaning)."""
    raw = load_raw()
    log = {"1. raw rows": len(raw)}
    df = remove_duplicates(raw)
    log["2. after removing duplicate ads"] = len(df)
    typed = fix_types(df)
    missing = missing_report(typed)
    df = drop_invalid(typed)
    log["3. after removing invalid values"] = len(df)
    df = handle_missing_km(df, km_strategy)
    log["4. after handling missing km"] = len(df)
    if remove_price_outliers:
        lo, hi = iqr_bounds(df["price"])
        df = df[df["price"].between(lo, hi)]
        log["5. after removing price outliers (IQR)"] = len(df)
    df = df.assign(car_age=REFERENCE_YEAR - df["year"]).reset_index(drop=True)
    return df, log, missing


# ---------- Data entry: cars added by users ----------
FORMULA_START = ("=", "+", "-", "@")   # spreadsheet programs run text that starts like this as a formula
REQUIRED_ADDED = ["brand", "model", "year", "km", "trans", "price"]
_WRITE_LOCK = threading.Lock()         # Streamlit runs every user session in its own thread


def _empty_added():
    return pd.DataFrame(columns=ADDED_COLS + ["car_age", "km_was_missing"])


def load_added():
    """Read the cars added by users. Returns (dataframe, note). It never crashes: unreadable files are ignored
    and invalid rows are skipped, and the note tells the user what happened."""
    if not ADDED_PATH.exists():
        return _empty_added(), ""
    try:
        df = pd.read_csv(ADDED_PATH)
    except pd.errors.EmptyDataError:
        return _empty_added(), ""
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        return _empty_added(), f"data/added_cars.csv could not be read ({type(exc).__name__}), so it was ignored."
    missing = [c for c in ADDED_COLS if c not in df.columns]
    if missing:
        return _empty_added(), f"data/added_cars.csv has no column {', '.join(missing)}, so it was ignored."
    n_rows = len(df)
    for c in ["year", "km", "price"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["brand", "model", "city", "trans"]:
        df[c] = df[c].astype("string").str.strip()
    df["city"] = df["city"].fillna("Unknown").replace("", "Unknown")
    ok = (
        df[REQUIRED_ADDED].notna().all(axis=1)
        & df["brand"].ne("") & df["model"].ne("") & df["trans"].isin(["Automatic", "Manual"])
        & df["year"].between(1990, 2026) & (df["year"] % 1 == 0) & df["km"].between(0, 500_000) & df["price"].between(30_000, 50_000_000)
        & ~df["brand"].str.startswith(FORMULA_START, na=False) & ~df["model"].str.startswith(FORMULA_START, na=False)
        & ~df["city"].str.startswith(FORMULA_START, na=False)
    )
    df = df[ok].copy()
    for c in ["brand", "model", "city", "trans"]:
        df[c] = df[c].astype(str)
    df["year"] = df["year"].astype(int)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["car_age"] = (REFERENCE_YEAR - df["year"]).clip(lower=0)
    df["km_was_missing"] = False
    skipped = n_rows - len(df)
    return df.reset_index(drop=True), (f"{skipped} invalid rows in data/added_cars.csv were skipped." if skipped else "")


def append_added(rows):
    """Append rows to data/added_cars.csv. The lock keeps two users from writing at the same moment."""
    ADDED_PATH.parent.mkdir(exist_ok=True)
    with _WRITE_LOCK:
        needs_nl = ADDED_PATH.exists() and ADDED_PATH.stat().st_size > 0
        if needs_nl:
            with open(ADDED_PATH, "rb") as bf:
                bf.seek(-1, 2)
                needs_nl = bf.read(1) not in (b"\n", b"\r")
        with open(ADDED_PATH, "a", newline="", encoding="utf-8") as f:
            if needs_nl:
                f.write("\n")
            rows[ADDED_COLS].to_csv(f, header=(f.tell() == 0), index=False)


def reset_added():
    with _WRITE_LOCK:
        ADDED_PATH.unlink(missing_ok=True)


def starts_like_formula(text):
    return str(text).strip().startswith(FORMULA_START)


def validate_car(brand, model, year, km, price, city=""):
    """Data validation (Lecture 3, step 11): reject impossible values before they enter the dataset."""
    errors = []
    if not str(brand).strip():
        errors.append("Brand is required.")
    if not str(model).strip():
        errors.append("Model is required.")
    for label, value in [("Brand", brand), ("Model", model), ("City", city)]:
        if starts_like_formula(value):
            errors.append(f"{label} cannot start with = + - or @.")
    if not (1990 <= year <= 2026) or year % 1 != 0:
        errors.append("Year must be between 1990 and 2026.")
    if not 0 <= km <= 500_000:
        errors.append("Kilometers must be between 0 and 500,000.")
    if not 30_000 <= price <= 50_000_000:
        errors.append("Price must be between 30,000 and 50,000,000 EGP.")
    return errors


def read_upload(file):
    """Read an uploaded CSV. The separator is detected, so files saved by Arabic/European Excel (semicolon) work too.
    Returns (dataframe, error_message)."""
    raw = file.getvalue() if hasattr(file, "getvalue") else file.read()
    if not raw.strip():
        return None, "The file is empty."
    try:
        return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding="utf-8-sig"), ""
    except pd.errors.EmptyDataError:
        return None, "The file is empty."
    except (pd.errors.ParserError, UnicodeDecodeError, csv.Error) as exc:
        return None, f"The file is not a valid UTF-8 CSV file ({type(exc).__name__})."


def validate_upload(df):
    """Check an uploaded CSV row by row. Returns (valid_rows, rejected_count, missing_columns)."""
    df = df.rename(columns=lambda c: str(c).strip().lower())
    df = df.loc[:, ~df.columns.duplicated()]
    need = ["brand", "model", "year", "km", "trans", "city", "price"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        return None, 0, missing
    df = df[need].copy()
    for c in ["year", "km", "price"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["brand", "model", "city"]:
        df[c] = df[c].fillna("").astype(str).str.strip()
    t = df["trans"].astype(str).str.strip().str.lower()
    df["trans"] = np.where(t.isin(["automatic", "auto", "yes"]), "Automatic", np.where(t.isin(["manual", "no"]), "Manual", None))
    ok = (
        df["brand"].ne("") & df["model"].ne("")
        & ~df["brand"].str.startswith(FORMULA_START) & ~df["model"].str.startswith(FORMULA_START) & ~df["city"].str.startswith(FORMULA_START)
        & df["year"].between(1990, 2026) & (df["year"] % 1 == 0)
        & df["km"].between(0, 500_000) & df["price"].between(30_000, 50_000_000) & df["trans"].notna()
    )
    valid = df[ok].copy()
    valid["city"] = valid["city"].replace("", "Unknown")
    valid["year"] = valid["year"].astype(int)
    valid["date"] = pd.Timestamp.now().floor("s")
    return valid, int((~ok).sum()), []


def sanitize_for_csv(df):
    """Downloads: prefix text cells that start with = + - @ by an apostrophe so Excel does not run them as formulas."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_string_dtype(out[c]) or (out[c].dtype == object and out[c].dropna().map(type).eq(str).all()):
            s = out[c].astype("string")
            mask = s.str.strip().str.startswith(FORMULA_START, na=False)
            if mask.any():
                out[c] = s.where(~mask, "'" + s)
    return out
