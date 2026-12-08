"""
analysis.py
Statistics helpers used by the dashboard, each one linked to a lecture:
  describe_numeric / skew_text / kurtosis_text -> Chapter 4 (skewness, kurtosis) and Lecture 6 (aggregation functions)
  outlier_summary / scaling_demo / encoding_demo / price_tiers -> Lectures 3-4 (outliers, scaling, encoding, discretization)
  probability_table / independence_test        -> Chapter 7 (probability rules, conditional probability, Bayes, independence)
  draw_sample / standard_error                 -> Lectures 2-4 (population vs sample, sampling techniques)
  deal_check                                   -> decision support: compare a car price with similar listings
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

from data_cleaning import iqr_bounds


# ---------- Descriptive statistics ----------
def _enough(s):
    return len(s) >= 3 and s.nunique() > 1


def safe_skew(s):
    return stats.skew(s) if _enough(s) else np.nan


def describe_numeric(df, cols=("price", "km", "car_age")):
    """Mean, median, mode, spread and shape of each column.
    std and variance use the SAMPLE formula (divide by n-1, pandas default); skewness and kurtosis use scipy's
    population formulas (moments). Pearson's 2nd coefficient is the one taught in Chapter 4: 3(mean - median)/std."""
    rows = {}
    for c in cols:
        s = df[c].dropna()
        mode = s.mode()
        pearson = 3 * (s.mean() - s.median()) / s.std() if _enough(s) else np.nan
        rows[c] = {
            "count": s.count(), "mean": s.mean(), "median": s.median(), "mode": mode.iloc[0] if not mode.empty else np.nan,
            "std (n-1)": s.std(), "variance (n-1)": s.var(), "min": s.min(), "max": s.max(),
            "pearson skewness": pearson, "skewness (moment)": safe_skew(s),
            "excess kurtosis": stats.kurtosis(s) if _enough(s) else np.nan,
        }
    return pd.DataFrame(rows).T


def skew_text(pearson, moment):
    """Direction from Pearson's coefficient (>0 right, <0 left, as in Chapter 4); strength from the moment skewness."""
    if np.isnan(pearson) or np.isnan(moment):
        return "not enough data"
    direction = "mean > median: right (positive) skew" if pearson > 0 else "mean < median: left (negative) skew" if pearson < 0 else "mean = median: symmetric"
    strength = "highly skewed" if abs(moment) > 1 else "moderately skewed" if abs(moment) > 0.5 else "fairly symmetric"
    return f"{direction}; {strength}"


def kurtosis_text(excess):
    """Chapter 4: excess kurtosis ~ 0 mesokurtic (normal), > 0 leptokurtic (heavy tails), < 0 platykurtic (light tails)."""
    if np.isnan(excess):
        return "not enough data"
    return "leptokurtic (heavy tails)" if excess > 0.5 else "platykurtic (light tails)" if excess < -0.5 else "mesokurtic (close to normal)"


# ---------- Outliers, scaling, encoding ----------
def outlier_summary(s):
    lo, hi = iqr_bounds(s)
    z = np.abs(stats.zscore(s))
    return {"IQR lower bound": lo, "IQR upper bound": hi,
            "outliers (IQR rule)": int(((s < lo) | (s > hi)).sum()),
            "outliers (|Z| > 3)": int((z > 3).sum())}


def scaling_demo(df, cols=("price", "km")):
    """The scalers are fitted on the whole column; the table shows the first 5 cars."""
    sample = df[list(cols)].head(5).reset_index(drop=True)
    full = df[list(cols)]
    out = sample.copy()
    for name, scaler in [("minmax", MinMaxScaler()), ("zscore", StandardScaler()), ("robust", RobustScaler()), ("maxabs", MaxAbsScaler())]:
        scaled = pd.DataFrame(scaler.fit(full).transform(sample), columns=[f"{c}_{name}" for c in cols])
        out = pd.concat([out, scaled], axis=1)
    return out


def encoding_demo(df):
    """Label encoding (one number per category) next to one-hot encoding (one 0/1 column per category)."""
    head = df[["trans"]].head(5).reset_index(drop=True)
    head["label_encoded"] = LabelEncoder().fit(df["trans"]).transform(head["trans"])
    return pd.concat([head, pd.get_dummies(head["trans"], prefix="trans").astype(int)], axis=1)


def price_tiers(df):
    """Discretization: cut the price into 3 groups with the same number of cars (pd.qcut)."""
    tiers = pd.qcut(df["price"], 3, labels=["Budget", "Mid", "Luxury"])
    return df.groupby(tiers, observed=True)["price"].agg(["count", "min", "max"])


# ---------- Probability (Chapter 7) ----------
def independence_test(A, B):
    """Are A and B independent? Chi-square test on the 2x2 table (Fisher's exact test if an expected count is below 5).
    Returns (p_value, test_name). p < 0.05 means the events are dependent."""
    table = np.array([[(A & B).sum(), (A & ~B).sum()], [(~A & B).sum(), (~A & ~B).sum()]])
    try:
        _, p_value, _, expected = stats.chi2_contingency(table)
        if (expected < 5).any():
            return float(stats.fisher_exact(table)[1]), "Fisher exact test"
        return float(p_value), "chi-square test"
    except ValueError:
        return float("nan"), "test not possible"


def probability_table(df, brand, price_limit):
    """Events: A = automatic transmission, B = chosen brand, C = price above the limit."""
    A = df["trans"].eq("Automatic")
    B = df["brand"].eq(brand)
    C = df["price"].gt(price_limit)
    p = {"A": A.mean(), "B": B.mean(), "C": C.mean(), "AB": (A & B).mean()}
    p["AorB"] = p["A"] + p["B"] - p["AB"]                  # addition rule
    p["notA"] = 1 - p["A"]                                  # complement rule
    p["A_given_B"] = p["AB"] / p["B"]                       # conditional probability
    p["B_given_A_bayes"] = p["A_given_B"] * p["B"] / p["A"]  # Bayes theorem
    p["B_given_A_direct"] = (A & B).sum() / A.sum()         # counted directly (must match Bayes)
    p["C_given_A"] = (A & C).sum() / A.sum()
    p["C_given_notA"] = (~A & C).sum() / (~A).sum()
    p["p_value"], p["test"] = independence_test(A, B)
    p["independent"] = bool(p["p_value"] >= 0.05)
    return p


# ---------- Sampling ----------
def stratified_sample(df, n, seed):
    """Proportional stratified sample by brand. Every brand gets floor(n * share) cars and the remaining cars go to the
    brands with the largest remainders, so the sample has exactly n rows. Brands whose share is below 1 car can get 0."""
    share = df["brand"].value_counts() * n / len(df)
    take = share.astype(int)
    take.loc[(share - take).sort_values(ascending=False).index[: n - int(take.sum())]] += 1
    parts = [g.sample(int(take[b]), random_state=seed) for b, g in df.groupby("brand") if take[b] > 0]
    return pd.concat(parts)


def draw_sample(df, n, method, seed):
    n = min(n, len(df))
    if method == "Simple random":
        return df.sample(n, random_state=seed)
    if method == "Systematic":
        k = len(df) / n                                       # sampling interval (can be fractional)
        start = np.random.default_rng(seed).uniform(0, k)     # random start inside the first interval
        return df.iloc[(start + k * np.arange(n)).astype(int)]
    return stratified_sample(df, n, seed)


def sampling_distribution(values, n, reps=500, seed=0):
    rng = np.random.default_rng(seed)
    n = min(n, len(values))
    return np.array([rng.choice(values, n, replace=False).mean() for _ in range(reps)])


def standard_error(values, n):
    """Standard error of the sample mean. We sample WITHOUT replacement from a finite population of N cars, so
    SE = sigma / sqrt(n) * sqrt((N - n) / (N - 1)); the last factor is the finite population correction."""
    N = len(values)
    return float(np.std(values) / np.sqrt(n) * np.sqrt((N - n) / (N - 1)))


# ---------- Decision support ----------
def deal_check(df, brand, model, year, price):
    """Compare the price with the MEDIAN of similar listings: same brand and model year +-2; only the cars of the same model
    if there are at least 5 of them; if there are fewer than 3 cars within +-2 years, use all cars of the brand.
    Transmission, kilometers and city are NOT used."""
    same = df[df["brand"].str.lower() == brand.strip().lower()]
    near = same[(same["year"] - year).abs() <= 2]
    both = near[near["model"].str.lower() == model.strip().lower()]
    pool = both if len(both) >= 5 else near if len(near) >= 3 else same
    if pool.empty:
        return None, 0, None, None
    median = pool["price"].median()
    diff = (price - median) / median * 100
    verdict = "Good deal" if diff < -10 else "Overpriced" if diff > 10 else "Fair price"
    return verdict, len(pool), median, diff
