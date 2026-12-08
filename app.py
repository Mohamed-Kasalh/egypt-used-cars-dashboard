"""
app.py - Egypt Used Cars Market Dashboard (Streamlit).
Run with:   streamlit run app.py
One page, seven sections that follow the course: charts (L5), preprocessing (L3-4), EDA & statistics (Ch.4),
aggregation (L6), probability (Ch.7), sampling (L2-4) and data entry.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

import analysis as an
import data_cleaning as dc

st.set_page_config(page_title="Egypt Used Cars Dashboard", page_icon="🚗", layout="wide")


@st.cache_data
def get_clean(km_strategy, remove_outliers):
    """Run the cleaning pipeline once per setting (Streamlit caches the result)."""
    return dc.run_pipeline(km_strategy, remove_outliers)


@st.cache_data
def get_means(values, n):
    """500 random samples of size n (cached, because it is slow and does not change between clicks)."""
    return an.sampling_distribution(values, n)


@st.cache_data
def csv_bytes(df):
    return dc.sanitize_for_csv(df).to_csv(index=False).encode("utf-8")


def canon_series(values, column):
    """Reuse the spelling already in the data ('hyundai' -> 'Hyundai') so filters and charts do not split one category in two."""
    known = {v.lower(): v for v in data[column].unique()}
    return values.map(lambda x: known.get(x.strip().lower(), x.strip()))


def canon(value, column):
    return canon_series(pd.Series([value]), column).iloc[0]


SCALES = {"brand": "Nominal", "model": "Nominal", "city": "Nominal", "color": "Nominal", "trans": "Nominal", "km_was_missing": "Nominal (flag)",
          "year": "Interval", "date": "Interval", "price": "Ratio", "km": "Ratio", "car_age": "Ratio"}


# ---------------------------------------------------------------- sidebar: settings and filters
st.title("🚗 Egypt Used Cars Market Dashboard")
st.caption("Data Analysis course project | Hatla2ee listings, Oct 2023 - Feb 2024 | pandas, Plotly, Seaborn, Streamlit")
st.write("One page that applies the whole course: charts, preprocessing, statistics, aggregation, probability, sampling and data entry. "
         "The cleaning settings in the sidebar affect the whole page. The filters apply to sections 1, 3 and 4; sections 2, 5 and 6 always use the whole dataset "
         "so that the before/after comparisons and the population statistics stay stable.")

st.sidebar.header("Cleaning settings")
km_strategy = st.sidebar.selectbox("Missing km strategy", ["median_by_year", "median", "mean", "drop"], key="km_strategy")
remove_out = st.sidebar.toggle("Remove price outliers (IQR rule)", value=False, key="remove_out")
base, log, missing_before = get_clean(km_strategy, remove_out)

added, added_note = dc.load_added()
if added_note:
    st.warning(added_note)
data = pd.concat([base, added], ignore_index=True) if len(added) else base

st.sidebar.header("Filters")
brands = st.sidebar.multiselect("Brand (empty = all)", sorted(data["brand"].unique()), key="f_brand")
cities = st.sidebar.multiselect("City (empty = all)", sorted(data["city"].unique()), key="f_city")
trans_f = st.sidebar.radio("Transmission", ["All", "Automatic", "Manual"], horizontal=True, key="f_trans")
y_min, y_max = int(data["year"].min()), int(data["year"].max())
year_range = st.sidebar.slider("Model year", y_min, y_max, (y_min, y_max), key="f_year")
p_max = int(np.ceil(data["price"].max() / 50_000) * 50_000)
price_range = st.sidebar.slider("Price (EGP)", 0, p_max, (0, p_max), step=50_000, key="f_price")

f = data[data["year"].between(*year_range) & data["price"].between(*price_range)]
if brands:
    f = f[f["brand"].isin(brands)]
if cities:
    f = f[f["city"].isin(cities)]
if trans_f != "All":
    f = f[f["trans"] == trans_f]
if f.empty:
    st.warning("No cars match the current filters.")
    st.stop()
top10 = f["brand"].value_counts().head(10).index


# ---------------------------------------------------------------- section 1: dashboard (Lecture 5 charts)

st.header("1. Market overview (Lecture 5: charts)")
st.markdown("<style>[data-testid='stMetricValue']{font-size:1.6rem}</style>", unsafe_allow_html=True)
k = st.columns(5)
k[0].metric("Listings", f"{len(f):,}")
k[1].metric("Average price", f"{f['price'].mean():,.0f}")
k[2].metric("Median price", f"{f['price'].median():,.0f}")
k[3].metric("Average km", f"{f['km'].mean():,.0f}")
k[4].metric("Top brand", f["brand"].mode().iloc[0])
st.caption("Prices are in Egyptian pounds (EGP).")

r1 = st.columns(2)
med = f[f["brand"].isin(top10)].groupby("brand")["price"].median().sort_values().reset_index()
r1[0].plotly_chart(px.bar(med, x="price", y="brand", orientation="h", title="Bar: median price, top 10 brands"))
r1[1].plotly_chart(px.pie(f, names="trans", hole=0.4, title="Pie: transmission share"))
st.caption("Bar chart compares categories; the pie chart shows the composition of the market.")

r2 = st.columns(2)
pts = f.sample(min(len(f), 3000), random_state=1)
r2[0].plotly_chart(px.scatter(pts, x="km", y="price", color="trans", opacity=0.6, title=f"Scatter: price vs km ({len(pts):,} cars)"))
by_year = f.groupby("year")["price"].mean().reset_index()
r2[1].plotly_chart(px.line(by_year, x="year", y="price", markers=True, title="Line: average price by year"))
st.caption("The scatter plot shows the relationship between two numeric variables and exposes outliers; the line shows the trend.")

scraped = f[f.index < len(base)].dropna(subset=["date"])  # cars added by users are left out: they have today's date
if len(scraped):
    area = scraped.groupby([pd.Grouper(key="date", freq="W"), "trans"]).size().reset_index(name="listings")
    st.plotly_chart(px.area(area, x="date", y="listings", color="trans", title="Area: new listings per week (scraped ads)"))

# ---------------------------------------------------------------- section 2: preprocessing (Lectures 3-4)
st.divider()
st.header("2. Data preprocessing (Lectures 3-4)")
st.subheader("Data preprocessing pipeline")
st.write("Every step is a function in `data_cleaning.py`. The cleaning settings in the sidebar change the tables below. Outlier detection, scaling and encoding "
         "always use the cleaned scraped data before the IQR removal, so you can compare before and after. The filters do not apply to this section.")
c1, c2 = st.columns(2)
c1.markdown("**Rows after each step**")
c1.dataframe(pd.DataFrame({"step": list(log.keys()), "rows": list(log.values())}), hide_index=True)
c2.markdown("**Missing values before cleaning**")
c2.dataframe(missing_before)
st.markdown("**Data types and unique values after cleaning**")
st.dataframe(pd.DataFrame({"dtype": base.dtypes.astype(str), "unique values": base.nunique()}).assign(**{"measurement scale": [SCALES.get(c, "") for c in base.columns]}))

st.markdown("### Outlier detection (box plot, IQR rule, Z-score)")
with_out = get_clean(km_strategy, False)[0]
st.dataframe(pd.DataFrame({c: an.outlier_summary(with_out[c]) for c in ["price", "km"]}).T.round(0))
oc = st.selectbox("Column", ["price", "km"], key="out_col")
st.plotly_chart(px.box(with_out, y=oc, log_y=(oc == "price"), title=f"Box plot of {oc}: points beyond the whiskers are outliers"))
lo, hi = dc.iqr_bounds(with_out["price"])
no_out = with_out[with_out["price"].between(lo, hi)]
mean_chg = (no_out["price"].mean() / with_out["price"].mean() - 1) * 100
med_chg = (no_out["price"].median() / with_out["price"].median() - 1) * 100
st.write(f"Removing the {len(with_out) - len(no_out):,} price outliers changes the mean by {mean_chg:.0f}% and the median by {med_chg:.0f}%: "
         "the median is less sensitive to extreme values.")
st.dataframe(pd.DataFrame({"with outliers": with_out["price"].describe(), "without outliers (IQR)": no_out["price"].describe()}).round(0))

st.markdown("### Scaling (Min-Max, Z-score, Robust, MaxAbs)")
st.dataframe(an.scaling_demo(with_out).round(3))
st.markdown("### Categorical encoding (label encoding and one-hot with `get_dummies`)")
st.dataframe(an.encoding_demo(with_out), hide_index=True)
st.markdown("### Discretization (price tiers with `pd.qcut`)")
st.dataframe(an.price_tiers(with_out))

# ---------------------------------------------------------------- section 3: EDA and statistics (Chapter 4)
st.divider()
st.header("3. Exploratory analysis and statistics (Chapter 4)")
st.subheader("Univariate analysis: descriptive statistics")
desc = an.describe_numeric(f)
st.dataframe(desc.round(2))
for c in desc.index:
    r = desc.loc[c]
    st.write(f"**{c}**: Pearson skewness = {r['pearson skewness']:.2f}, moment skewness = {r['skewness (moment)']:.2f} -> "
             f"{an.skew_text(r['pearson skewness'], r['skewness (moment)'])}. Excess kurtosis = {r['excess kurtosis']:.2f} -> {an.kurtosis_text(r['excess kurtosis'])}.")
st.caption("std and variance use the sample formula (n-1). Pearson skewness = 3(mean - median)/std is the formula of Chapter 4; "
           "the moment skewness (scipy) is the standardized third moment and is larger when the tail is long.")

col = st.selectbox("Variable", ["price", "km", "car_age"], key="eda_col")
s = f[col]
fig, ax = plt.subplots(figsize=(8, 3.5))
shown = s[s <= s.quantile(0.99)]
sns.histplot(shown, kde=len(shown) > 2 and shown.nunique() > 1, bins=40, ax=ax)
ax.axvline(s.mean(), color="red", linestyle="--", label=f"mean = {s.mean():,.0f}")
ax.axvline(s.median(), color="green", label=f"median = {s.median():,.0f}")
ax.set_title(f"Histogram + KDE of {col} (shown up to the 99th percentile)")
ax.legend()
st.pyplot(fig)
plt.close(fig)

st.markdown("**Fixing a right-skewed variable with a log transform (price)**")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
price_cut = f["price"][f["price"] <= f["price"].quantile(0.99)]
sns.histplot(price_cut, kde=len(price_cut) > 2 and price_cut.nunique() > 1, ax=axes[0]).set_title(f"price (cut at p99): skewness {an.safe_skew(f['price']):.2f}")
sns.histplot(np.log(f["price"]), kde=len(f) > 2 and f["price"].nunique() > 1, ax=axes[1]).set_title(f"log(price): skewness {an.safe_skew(np.log(f['price'])):.2f}")
st.pyplot(fig)
plt.close(fig)

st.plotly_chart(px.box(f[f["brand"].isin(top10)], x="brand", y="price", log_y=True, title="Box plot: price distribution by brand (log scale)"))

st.subheader("Bivariate / multivariate analysis: correlation")
cols3 = f[["price", "km", "year"]]
if len(f) >= 3 and cols3.nunique().min() > 1:
    corr = cols3.corr()
    rank = cols3.corr(method="spearman")
    st.plotly_chart(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", title="Pearson correlation heatmap"))
    st.write(f"Correlation between price and km = **{corr.loc['price', 'km']:.2f}** (a negative value means cars with more kilometers tend to be cheaper); "
             f"between price and model year = **{corr.loc['price', 'year']:.2f}** (a positive value means newer cars tend to be more expensive).")
    st.write(f"The Spearman (rank) correlation is less affected by the extreme prices: price and km = **{rank.loc['price', 'km']:.2f}**, "
             f"price and year = **{rank.loc['price', 'year']:.2f}**.")
else:
    st.info("The filtered cars do not vary enough to compute a correlation.")

# ---------------------------------------------------------------- section 4: aggregation (Lecture 6)
st.divider()
st.header("4. Aggregation and grouping (Lecture 6)")
st.subheader("Group and aggregate")
gcols = st.multiselect("Group by", ["brand", "city", "trans", "year"], default=["brand"], key="g_cols")
vcol = st.selectbox("Value column", ["price", "km"], key="g_val")
aggs = st.multiselect("Aggregation functions", ["count", "sum", "mean", "median", "min", "max", "std", "var"], default=["count", "mean", "median"], key="g_aggs")
if gcols and aggs:
    res = f.groupby(gcols)[vcol].agg(aggs).sort_values(aggs[0], ascending=False)
    st.code(f'df.groupby({gcols})["{vcol}"].agg({aggs})', language="python")
    st.dataframe(res.head(50).round(1))
else:
    st.info("Choose at least one group column and one function.")
st.subheader("Pivot table: median price by brand and transmission")
pv = pd.pivot_table(f[f["brand"].isin(top10)], index="brand", columns="trans", values="price", aggfunc="median")
st.dataframe(pv.round(0))
st.plotly_chart(px.imshow(pv, text_auto=".3s", aspect="auto", title="Median price: brand x transmission"))

# ---------------------------------------------------------------- section 5: probability (Chapter 7)
st.divider()
st.header("5. Probability (Chapter 7)")
st.subheader("Probability computed from the data")
st.write("Events: **A** = the car is automatic, **B** = the car is of the chosen brand, **C** = its price is above the limit.")
pc = st.columns(2)
brand_sel = pc[0].selectbox("Brand for event B", sorted(data["brand"].unique()), index=sorted(data["brand"].unique()).index(data["brand"].mode().iloc[0]), key="p_brand")
limit = pc[1].slider("Price limit for event C (EGP)", 100_000, 3_000_000, 1_000_000, step=50_000, key="p_limit")
p = an.probability_table(data, brand_sel, limit)
m = st.columns(4)
m[0].metric("P(A)", f"{p['A']:.3f}")
m[1].metric("P(B)", f"{p['B']:.3f}")
m[2].metric("P(C)", f"{p['C']:.3f}")
m[3].metric("P(A and B)", f"{p['AB']:.3f}")
st.latex(r"P(A \cup B) = P(A) + P(B) - P(A \cap B)")
st.write(f"= {p['A']:.3f} + {p['B']:.3f} - {p['AB']:.3f} = **{p['AorB']:.3f}**  (addition rule)")
st.latex(r"P(A^c) = 1 - P(A)")
st.write(f"= 1 - {p['A']:.3f} = **{p['notA']:.3f}**  (complement rule)")
st.latex(r"P(A \mid B) = \frac{P(A \cap B)}{P(B)}")
st.write(f"= {p['AB']:.3f} / {p['B']:.3f} = **{p['A_given_B']:.3f}**  (conditional probability)")
st.latex(r"P(B \mid A) = \frac{P(A \mid B)\,P(B)}{P(A)}")
st.write(f"= {p['A_given_B']:.4f} x {p['B']:.4f} / {p['A']:.4f} = **{p['B_given_A_bayes']:.4f}**  (Bayes theorem). "
         f"Counting directly gives {p['B_given_A_direct']:.4f}, the same value.")
pv_text = "< 0.0001" if p["p_value"] < 0.0001 else f"{p['p_value']:.4f}"
st.write(f"Independence check: P(A and B) = {p['AB']:.4f} and P(A) x P(B) = {p['A'] * p['B']:.4f}. With {len(data):,} cars even a small gap can be real, "
         f"so we also run a {p['test']}: p-value = {pv_text} -> A and B are **{'independent (p >= 0.05)' if p['independent'] else 'dependent (p < 0.05)'}**.")
st.write(f"P(C | A) = {p['C_given_A']:.3f} but P(C | not A) = {p['C_given_notA']:.3f}: automatic cars are {'more' if p['C_given_A'] > p['C_given_notA'] else 'less'} likely to be above the limit than manual cars.")

# ---------------------------------------------------------------- section 6: sampling (Lectures 2-4)
st.divider()
st.header("6. Sampling (Lectures 2-4)")
st.subheader("Population vs sample")
sc = st.columns(3)
n = sc[0].slider("Sample size n", 30, 5000, 500, key="s_n")
method = sc[1].radio("Sampling method", ["Simple random", "Systematic", "Stratified (by brand)"], key="s_method")
seed = int(sc[2].number_input("Random seed", 0, 9999, 42, key="s_seed"))
sample = an.draw_sample(data, n, method, seed)
st.dataframe(pd.DataFrame({
    "population": data["price"].agg(["count", "mean", "median", "std"]),
    "sample": sample["price"].agg(["count", "mean", "median", "std"]),
}).round(0))
if method == "Stratified (by brand)":
    st.caption(f"{sample['brand'].nunique()} of {data['brand'].nunique()} brands appear in the sample: a brand with a very small share can get 0 cars when n is small.")
means = get_means(data["price"].to_numpy(), n)
fig = px.histogram(x=means, nbins=30, labels={"x": "sample mean of price"}, title="Sampling distribution of the mean (500 random samples)")
fig.add_vline(x=data["price"].mean(), line_dash="dash", line_color="red", annotation_text="population mean")
st.plotly_chart(fig)
N = len(data)
st.write(f"Standard error of the mean: sigma/sqrt(n) = **{data['price'].std(ddof=0) / np.sqrt(n):,.0f}**; with the finite population correction "
         f"sqrt((N-n)/(N-1)) (we sample without replacement) = **{an.standard_error(data['price'].to_numpy(), n):,.0f}**; "
         f"observed standard deviation of the 500 sample means = **{means.std():,.0f}**. A bigger n gives a smaller error.")
half = 1.96 * sample["price"].std() / np.sqrt(len(sample)) * np.sqrt((N - len(sample)) / (N - 1))
lo_ci, hi_ci, mu = sample["price"].mean() - half, sample["price"].mean() + half, data["price"].mean()
st.write(f"95% confidence interval for the population mean from this sample (simple random sample formula: mean +- 1.96 x standard error) = "
         f"**[{lo_ci:,.0f}, {hi_ci:,.0f}]**. The real population mean {mu:,.0f} is {'inside' if lo_ci <= mu <= hi_ci else 'outside'} the interval.")

# ---------------------------------------------------------------- section 7: data entry
st.divider()
st.header("7. Data entry: add a car and check the deal")
if "flash" in st.session_state:
    kind, text = st.session_state.pop("flash")
    getattr(st, kind)(text)

st.subheader("Add a car and check the deal")
with st.form("add_car"):
    a = st.columns(4)
    brand = a[0].text_input("Brand", key="in_brand")
    model = a[1].text_input("Model", key="in_model")
    year = a[2].number_input("Year", 1990, 2026, 2018, step=1, key="in_year")
    km = a[3].number_input("Kilometers", 0, 500_000, 90_000, step=1000, key="in_km")
    b = st.columns(3)
    trans_in = b[0].selectbox("Transmission", ["Automatic", "Manual"], key="in_trans")
    city = b[1].text_input("City (optional)", key="in_city")
    price = b[2].number_input("Price (EGP)", 0, 50_000_000, 600_000, step=10_000, key="in_price")
    submitted = st.form_submit_button("Add car and check the deal")
if submitted:
    errors = dc.validate_car(brand, model, year, km, price, city)
    if errors:
        for e in errors:
            st.error(e)
    else:
        payload = (canon(brand, "brand"), canon(model, "model"), int(year), km, trans_in, canon(city, "city") if city.strip() else "Unknown", price)
        last = st.session_state.get("last_add")
        if last and last[0] == payload and time.time() - last[1] < 10:
            st.warning("This exact car was just added. Change a value to add another car.")
        else:
            verdict, n_sim, med_price, diff = an.deal_check(data, brand, model, year, price)
            if verdict is None:
                msg = ("info", "No cars of this brand in the data, so there is nothing to compare with. The car was added.")
            elif verdict == "Fair price":
                msg = ("info", f"Fair price: within 10% of the market median of {med_price:,.0f} EGP (median of {n_sim} similar listings).")
            else:
                word = "below" if diff < 0 else "above"
                kind = "success" if verdict == "Good deal" else "error"
                msg = (kind, f"{verdict}: {abs(diff):.0f}% {word} the market median of {med_price:,.0f} EGP (median of {n_sim} similar listings).")
            row = pd.DataFrame([{"brand": payload[0], "model": payload[1], "year": payload[2], "km": km, "trans": trans_in,
                                 "city": payload[5], "price": price, "date": pd.Timestamp.now().floor("s")}])
            dc.append_added(row)
            st.session_state["last_add"] = (payload, time.time())
            st.session_state["flash"] = msg
            st.rerun()

st.subheader("Or add many cars from a CSV file")
st.download_button("Download the CSV template", dc.TEMPLATE_CSV, "cars_template.csv", "text/csv", key="dl_template")
up = st.file_uploader("CSV with columns: brand, model, year, km, trans, city, price", type="csv", key="up_file")
if up is not None and st.button("Add the uploaded cars", key="up_btn"):
    raw_up, read_error = dc.read_upload(up)
    if read_error:
        st.error(read_error)
    else:
        valid, rejected, missing_cols = dc.validate_upload(raw_up)
        if missing_cols:
            st.error(f"Missing columns: {', '.join(missing_cols)}")
        elif valid.empty:
            st.error(f"No valid rows ({rejected} rejected).")
        else:
            for c in ["brand", "model", "city"]:
                valid[c] = canon_series(valid[c], c)
            dc.append_added(valid)
            st.session_state["flash"] = ("success", f"{len(valid)} cars added, {rejected} invalid rows rejected.")
            st.rerun()

st.subheader(f"Cars added by users ({len(added)})")
if len(added):
    st.dataframe(added[dc.ADDED_COLS].iloc[::-1].head(20), hide_index=True)
if st.button("Delete all added cars", key="reset_added"):
    dc.reset_added()
    st.rerun()
st.download_button("Download the full cleaned dataset (CSV)", csv_bytes(data), "cleaned_used_cars.csv", "text/csv", key="dl_data")
