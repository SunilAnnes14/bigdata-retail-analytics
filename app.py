"""
Step 4 - VISUALIZATION
ShopStream: Big Data Retail Sales Analytics dashboard.
Run:  streamlit run app.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
RES = BASE / "results"
RAW = BASE / "data" / "raw"
PALETTE = ["#4F46E5", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6", "#EC4899", "#14B8A6"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.set_page_config(page_title="ShopStream Analytics", page_icon="📊", layout="wide")
px.defaults.color_discrete_sequence = PALETTE
px.defaults.template = "plotly_white"

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.hero {background: linear-gradient(120deg, #4F46E5 0%, #0EA5E9 100%); color: #fff;
       padding: 22px 28px; border-radius: 16px; margin-bottom: 18px;}
.hero h1 {color: #fff; font-size: 1.75rem; margin: 0; padding: 0;}
.hero p {margin: 4px 0 0; opacity: .9; font-size: .95rem;}
.kpi {background: #fff; border: 1px solid #E5E7EB; border-radius: 14px; padding: 16px 18px;
      box-shadow: 0 1px 2px rgba(16,24,40,.05); height: 100%;}
.kpi .label {font-size: .74rem; color: #6B7280; text-transform: uppercase; letter-spacing: .06em; font-weight: 600;}
.kpi .value {font-size: 1.6rem; font-weight: 700; color: #111827; margin-top: 2px;}
.kpi .sub {font-size: .8rem; color: #10B981; margin-top: 2px;}
.kpi .sub.muted {color: #6B7280;}
.section {font-weight: 700; font-size: 1.05rem; margin: 10px 0 2px; color: #111827;}
div[data-testid="stSidebar"] {background: #F8FAFC;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def inr(x):
    if abs(x) >= 1e7:
        return f"₹{x / 1e7:,.2f} Cr"
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:,.2f} L"
    return f"₹{x:,.0f}"


def num(x):
    return f"{x / 1e6:.2f}M" if x >= 1e6 else f"{x / 1e3:.1f}K" if x >= 1e4 else f"{x:,.0f}"


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def kpis(items):
    cols = st.columns(len(items))
    for col, (label, value, sub) in zip(cols, items):
        muted = "" if sub.startswith(("▲", "+")) else " muted"
        col.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                     f'<div class="sub{muted}">{sub}</div></div>', unsafe_allow_html=True)


def show(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.15), font=dict(family="Inter, Segoe UI, sans-serif"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def table(df, **kw):
    st.dataframe(df, width="stretch", hide_index=True, **kw)


def run_script(args, label):
    with st.spinner(label):
        proc = subprocess.run([sys.executable, *args], cwd=BASE, capture_output=True, text=True)
    st.code((proc.stdout + proc.stderr)[-4000:] or "(no output)", language="text")
    return proc.returncode == 0


@st.cache_data(show_spinner="Loading analytics results ...")
def load(mtime):
    names = ["cube", "orders_cube", "hour_weekday", "payment", "device", "city", "product",
             "customer", "rules"]
    d = {n: pd.read_csv(RES / f"{n}.csv") for n in names}
    for n in ["cube", "orders_cube"]:
        d[n]["date"] = pd.to_datetime(d[n]["date"])
    for c in ["first_order", "last_order"]:
        d["customer"][c] = pd.to_datetime(d["customer"][c])
    stats = json.loads((RES / "pipeline_stats.json").read_text())
    return d, stats


@st.cache_data(show_spinner="Clustering customers with K-Means ...")
def segment(customers, k):
    ref = customers["last_order"].max() + pd.Timedelta(days=1)
    rfm = customers.assign(recency=(ref - customers["last_order"]).dt.days)
    X = StandardScaler().fit_transform(np.log1p(rfm[["recency", "frequency", "monetary"]]))
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    rfm["cluster"] = km.labels_
    score = pd.Series(-X[:, 0] + X[:, 1] + X[:, 2]).groupby(km.labels_).mean().sort_values(ascending=False)
    names = ["Champions", "Loyal Customers", "Potential Loyalists", "Need Attention", "At Risk", "Hibernating"]
    pick = np.linspace(0, len(names) - 1, k).round().astype(int)
    rfm["segment"] = rfm["cluster"].map({c: names[pick[i]] for i, c in enumerate(score.index)})
    order = [names[i] for i in pick]
    return rfm, order


@st.cache_data
def elbow(customers):
    s = customers.sample(min(20000, len(customers)), random_state=1)
    ref = s["last_order"].max() + pd.Timedelta(days=1)
    X = StandardScaler().fit_transform(np.log1p(pd.DataFrame({
        "r": (ref - s["last_order"]).dt.days, "f": s["frequency"], "m": s["monetary"]})))
    return pd.DataFrame({"k": range(2, 9), "inertia": [KMeans(k, n_init=5, random_state=0).fit(X).inertia_
                                                        for k in range(2, 9)]})


def forecast(monthly, horizon=6):
    """Linear trend + monthly seasonality regression (least squares)."""
    y = monthly.values
    t = np.arange(len(y))
    months = monthly.index.month.values

    def design(t, months):
        cols = [np.ones(len(t)), t]
        if len(y) >= 14:
            cols += [(months == m).astype(float) for m in range(2, 13)]
        return np.column_stack(cols)

    coef, *_ = np.linalg.lstsq(design(t, months), y, rcond=None)
    fit = design(t, months) @ coef
    fidx = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    pred = design(np.arange(len(y), len(y) + horizon), fidx.month.values) @ coef
    resid = np.std(y - fit)
    return pd.Series(fit, monthly.index), pd.Series(pred, fidx), resid


# ---------------------------------------------------------------- first-run screen
if not (RES / "pipeline_stats.json").exists():
    hero("📊 ShopStream — Big Data Retail Analytics",
         "Ingest → MapReduce processing → Analytics → Visualization")
    st.info("No processed results found yet. Generate the dataset and run the MapReduce pipeline to begin.")
    c1, c2 = st.columns(2)
    orders = c1.number_input("Orders to generate", 50_000, 5_000_000, 520_000, step=50_000,
                             help="~1.9 transaction rows per order; 520k orders ≈ 1 million rows")
    parts = c2.number_input("Partitions (HDFS-style blocks)", 2, 64, 16)
    if st.button("🚀 Generate data & run pipeline", type="primary"):
        if run_script(["generate_data.py", "--orders", str(orders), "--partitions", str(parts)], "Generating data ...") \
                and run_script(["process.py"], "Running MapReduce job ..."):
            st.cache_data.clear()
            st.rerun()
    st.stop()

D, STATS = load((RES / "pipeline_stats.json").stat().st_mtime)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 📊 ShopStream")
    st.caption("Big Data Retail Sales Analytics")
    page = st.radio("Navigate", ["🏠 Overview", "📈 Sales Trends & Forecast", "🛍️ Products",
                                 "👥 Customer Segments", "🧺 Market Basket", "⚙️ Big Data Pipeline",
                                 "🔎 Data Explorer"], label_visibility="collapsed")
    st.divider()
    st.markdown("**Filters**")
    dmin, dmax = D["cube"]["date"].min().date(), D["cube"]["date"].max().date()
    rng = st.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
    d0, d1 = (rng if isinstance(rng, (list, tuple)) and len(rng) == 2 else (dmin, dmax))
    all_regions = sorted(D["cube"]["region"].unique())
    all_cats = sorted(D["cube"]["category"].unique())
    regions = st.multiselect("Region", all_regions, default=all_regions) or all_regions
    cats = st.multiselect("Category", all_cats, default=all_cats) or all_cats
    st.divider()
    st.caption(f"📦 {STATS['rows']:,} rows · {STATS['partitions']} partitions\n\n"
               f"⏱️ processed in {STATS['total_seconds']}s on {STATS['workers']} workers\n\n"
               f"🕒 last run {STATS['finished_at']}")

d0, d1 = pd.Timestamp(d0), pd.Timestamp(d1)
cube = D["cube"]
cube_f = cube[cube["date"].between(d0, d1) & cube["region"].isin(regions) & cube["category"].isin(cats)]
oc = D["orders_cube"]
oc_f = oc[oc["date"].between(d0, d1) & oc["region"].isin(regions)]
n_days = (d1 - d0).days + 1

# ================================================================ OVERVIEW
if page.endswith("Overview"):
    hero("🏠 Business Overview",
         f"{d0:%d %b %Y} – {d1:%d %b %Y} · {len(regions)} regions · {len(cats)} categories")
    rev, orders = cube_f["revenue"].sum(), oc_f["orders"].sum()
    y = cube_f.groupby(cube_f["date"].dt.year)["revenue"].sum()
    growth = f"▲ {(y.iloc[-1] / y.iloc[-2] - 1) * 100:.1f}% YoY ({y.index[-1]})" if len(y) >= 2 else f"{n_days} days"
    cust = D["customer"]
    kpis([
        ("Total Revenue", inr(rev), growth),
        ("Orders", num(orders), f"{orders / n_days:,.0f} per day"),
        ("Avg Order Value", inr(oc_f["revenue"].sum() / max(orders, 1)), "per order"),
        ("Units Sold", num(cube_f["units"].sum()), f"{cube_f['units'].sum() / max(orders, 1):.2f} per order"),
        ("Customers", num(len(cust)), f"{(cust['frequency'] > 1).mean() * 100:.0f}% repeat buyers"),
    ])

    m = cube_f.groupby(pd.Grouper(key="date", freq="MS"))["revenue"].sum().reset_index()
    fig = px.area(m, x="date", y="revenue", title="Monthly revenue")
    fig.update_traces(line_color=PALETTE[0], fillcolor="rgba(79,70,229,.15)")
    fig.update_yaxes(title=None, tickprefix="₹")
    fig.update_xaxes(title=None)
    show(fig, 330)

    c1, c2 = st.columns(2)
    with c1:
        cat = cube_f.groupby("category", as_index=False)["revenue"].sum()
        fig = px.pie(cat, names="category", values="revenue", hole=.55, title="Revenue share by category")
        fig.update_traces(textinfo="percent+label", textposition="outside")
        show(fig)
    with c2:
        reg = cube_f.groupby("region", as_index=False)["revenue"].sum().sort_values("revenue")
        fig = px.bar(reg, x="revenue", y="region", orientation="h", title="Revenue by region", text_auto=".3s")
        fig.update_xaxes(title=None, tickprefix="₹")
        fig.update_yaxes(title=None)
        show(fig)

    c1, c2, c3 = st.columns([1.4, 1, 1])
    with c1:
        city = D["city"][D["city"]["region"].isin(regions)].nlargest(10, "revenue").sort_values("revenue")
        fig = px.bar(city, x="revenue", y="city", color="region", orientation="h", title="Top 10 cities (all time)")
        fig.update_xaxes(title=None, tickprefix="₹")
        fig.update_yaxes(title=None)
        show(fig)
    with c2:
        fig = px.pie(D["payment"], names="payment_method", values="orders", hole=.5, title="Payment methods")
        show(fig)
    with c3:
        fig = px.pie(D["device"], names="device", values="orders", hole=.5, title="Orders by device")
        show(fig)

# ================================================================ TRENDS
elif page.startswith("📈"):
    hero("📈 Sales Trends & Forecast", "Daily movement, seasonality, peak hours and a 6-month revenue forecast")
    daily = cube_f.groupby("date", as_index=False)["revenue"].sum()
    daily["7-day average"] = daily["revenue"].rolling(7, min_periods=1).mean()
    fig = go.Figure()
    fig.add_scatter(x=daily["date"], y=daily["revenue"], name="Daily revenue", line=dict(color="#CBD5E1", width=1))
    fig.add_scatter(x=daily["date"], y=daily["7-day average"], name="7-day moving average",
                    line=dict(color=PALETTE[0], width=2.5))
    top = daily.nlargest(3, "revenue")
    fig.add_scatter(x=top["date"], y=top["revenue"], mode="markers+text", name="Peak sale days",
                    text=top["date"].dt.strftime("%d %b %y"), textposition="top center",
                    marker=dict(color=PALETTE[4], size=9))
    fig.update_layout(title="Daily revenue (spikes = sale events)")
    fig.update_yaxes(tickprefix="₹")
    show(fig, 380)

    c1, c2 = st.columns(2)
    with c1:
        mc = cube_f.groupby([pd.Grouper(key="date", freq="MS"), "category"], as_index=False)["revenue"].sum()
        fig = px.bar(mc, x="date", y="revenue", color="category", title="Monthly revenue by category")
        fig.update_yaxes(title=None, tickprefix="₹")
        fig.update_xaxes(title=None)
        show(fig, 400)
    with c2:
        hw = D["hour_weekday"].pivot(index="weekday", columns="hour", values="orders").reindex(range(7))
        fig = px.imshow(hw.values, x=[f"{h:02d}" for h in hw.columns], y=WEEKDAYS, aspect="auto",
                        color_continuous_scale="Blues", title="When do customers order? (weekday × hour)",
                        labels=dict(x="Hour of day", y="", color="Orders"))
        show(fig, 400)

    c1, c2 = st.columns(2)
    with c1:
        yo = cube_f.assign(year=cube_f["date"].dt.year.astype(str), month=cube_f["date"].dt.month) \
            .groupby(["year", "month"], as_index=False)["revenue"].sum()
        fig = px.line(yo, x="month", y="revenue", color="year", markers=True, title="Year-over-year comparison")
        fig.update_xaxes(tickvals=list(range(1, 13)), ticktext=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul",
                                                                 "Aug", "Sep", "Oct", "Nov", "Dec"], title=None)
        fig.update_yaxes(title=None, tickprefix="₹")
        show(fig)
    with c2:
        monthly = cube_f.groupby(pd.Grouper(key="date", freq="MS"))["revenue"].sum()
        if len(monthly) >= 3:
            fit, pred, resid = forecast(monthly)
            fig = go.Figure()
            fig.add_bar(x=monthly.index, y=monthly.values, name="Actual", marker_color="#C7D2FE")
            fig.add_scatter(x=fit.index, y=fit.values, name="Model fit", line=dict(color=PALETTE[0]))
            fig.add_scatter(x=pred.index, y=pred.values, name="Forecast", mode="lines+markers",
                            line=dict(color=PALETTE[4], dash="dash"),
                            error_y=dict(type="constant", value=1.96 * resid, color="rgba(239,68,68,.35)"))
            fig.update_layout(title="6-month revenue forecast (trend + seasonality regression)")
            fig.update_yaxes(tickprefix="₹")
            show(fig)
            st.caption(f"Next month forecast: **{inr(pred.iloc[0])}** (±{inr(1.96 * resid)} at 95%). "
                       f"Total next 6 months: **{inr(pred.sum())}**.")
        else:
            st.info("Select at least 3 months to see a forecast.")

# ================================================================ PRODUCTS
elif page.endswith("Products"):
    hero("🛍️ Product Performance", "Best sellers, category mix and the 80/20 (Pareto) rule")
    prod = D["product"][D["product"]["category"].isin(cats)].copy()
    prod["avg_discount"] = prod["discount_sum"] / prod["orders"]
    prod["avg_price"] = prod["revenue"] / prod["units"]
    best = prod.nlargest(1, "revenue").iloc[0]
    kpis([("Products", str(len(prod)), f"in {prod['category'].nunique()} categories"),
          ("Best Seller", best["product_name"], inr(best["revenue"])),
          ("Most Units", prod.nlargest(1, "units").iloc[0]["product_name"], f"{num(prod['units'].max())} units"),
          ("Avg Discount", f"{prod['discount_sum'].sum() / prod['orders'].sum():.1f}%", "across all line items")])

    c1, c2 = st.columns([1, 3])
    metric = c1.radio("Rank by", ["revenue", "units", "orders"], horizontal=False)
    n = c1.slider("Show top", 5, 30, 12)
    with c2:
        t = prod.nlargest(n, metric).sort_values(metric)
        fig = px.bar(t, x=metric, y="product_name", color="category", orientation="h",
                     title=f"Top {n} products by {metric}")
        fig.update_yaxes(title=None)
        show(fig, 30 * n + 120)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.treemap(prod, path=["category", "product_name"], values="revenue", color="category",
                         title="Revenue treemap (category → product)")
        show(fig, 430)
    with c2:
        p = prod.sort_values("revenue", ascending=False).reset_index(drop=True)
        p["cum_share"] = p["revenue"].cumsum() / p["revenue"].sum() * 100
        k80 = int((p["cum_share"] < 80).sum()) + 1
        fig = go.Figure()
        fig.add_bar(x=p["product_name"], y=p["revenue"], name="Revenue", marker_color=PALETTE[1])
        fig.add_scatter(x=p["product_name"], y=p["cum_share"], name="Cumulative %", yaxis="y2",
                        line=dict(color=PALETTE[4]))
        fig.add_hline(y=80, line_dash="dot", yref="y2", line_color="#9CA3AF")
        fig.update_layout(title=f"Pareto: {k80} of {len(p)} products ({k80 / len(p) * 100:.0f}%) make 80% of revenue",
                          yaxis2=dict(overlaying="y", side="right", range=[0, 105], ticksuffix="%"),
                          xaxis=dict(showticklabels=False))
        show(fig, 430)

    fig = px.scatter(prod, x="avg_price", y="units", size="revenue", color="category", hover_name="product_name",
                     log_x=True, title="Price vs. units sold (bubble size = revenue)")
    fig.update_xaxes(title="Average selling price (₹, log scale)")
    show(fig, 420)
    with st.expander("📋 Full product table"):
        table(prod[["product_id", "product_name", "category", "revenue", "units", "orders", "avg_price", "avg_discount"]]
              .sort_values("revenue", ascending=False).round(2))

# ================================================================ CUSTOMERS
elif page.startswith("👥"):
    hero("👥 Customer Segmentation (RFM + K-Means)",
         "Recency · Frequency · Monetary value, clustered with unsupervised machine learning")
    k = st.select_slider("Number of segments (k)", options=[3, 4, 5, 6], value=4)
    rfm, order = segment(D["customer"], k)
    seg = rfm.groupby("segment").agg(customers=("customer_id", "size"), avg_recency_days=("recency", "mean"),
                                     avg_orders=("frequency", "mean"), avg_spend=("monetary", "mean"),
                                     revenue=("monetary", "sum")).reindex(order).reset_index()
    seg["revenue_share_%"] = seg["revenue"] / seg["revenue"].sum() * 100
    seg["customer_share_%"] = seg["customers"] / seg["customers"].sum() * 100
    colors = {s: PALETTE[i] for i, s in enumerate(order)}

    cols = st.columns(len(seg))
    for col, (_, r) in zip(cols, seg.iterrows()):
        col.markdown(f'<div class="kpi" style="border-top:4px solid {colors[r["segment"]]}">'
                     f'<div class="label">{r["segment"]}</div><div class="value">{num(r["customers"])}</div>'
                     f'<div class="sub muted">{r["revenue_share_%"]:.0f}% of revenue · avg {inr(r["avg_spend"])}'
                     f'</div></div>',
                     unsafe_allow_html=True)

    c1, c2 = st.columns([1.4, 1])
    with c1:
        sample = rfm.sample(min(6000, len(rfm)), random_state=0)
        fig = px.scatter(sample, x="frequency", y="monetary", color="segment", category_orders={"segment": order},
                         color_discrete_map=colors, log_y=True, opacity=.6, hover_data=["customer_id", "recency"],
                         title="Customers: frequency vs. spend (sample of 6,000)")
        fig.update_xaxes(title="Orders placed")
        fig.update_yaxes(title="Total spend (₹, log)")
        show(fig, 430)
    with c2:
        fig = go.Figure()
        fig.add_bar(x=seg["segment"], y=seg["customer_share_%"], name="% of customers", marker_color="#CBD5E1")
        fig.add_bar(x=seg["segment"], y=seg["revenue_share_%"], name="% of revenue", marker_color=PALETTE[0])
        fig.update_layout(title="Who brings the money?", barmode="group")
        fig.update_yaxes(ticksuffix="%")
        show(fig, 430)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(rfm.sample(min(15000, len(rfm)), random_state=0), x="segment", y="recency", color="segment",
                     category_orders={"segment": order}, color_discrete_map=colors,
                     title="Days since last purchase, per segment")
        fig.update_layout(showlegend=False)
        show(fig)
    with c2:
        e = elbow(D["customer"])
        fig = px.line(e, x="k", y="inertia", markers=True, title="Elbow method: choosing k")
        fig.add_vline(x=k, line_dash="dot", line_color=PALETTE[4])
        show(fig)

    st.markdown('<div class="section">Segment profile & suggested action</div>', unsafe_allow_html=True)
    actions = {"Champions": "Reward with loyalty perks & early access", "Loyal Customers": "Upsell premium products",
               "Potential Loyalists": "Offer membership / personalised recommendations",
               "Need Attention": "Limited-time offers to re-engage", "At Risk": "Win-back emails with discounts",
               "Hibernating": "Low-cost reactivation campaigns"}
    seg["suggested_action"] = seg["segment"].map(actions)
    table(seg.round(1))
    st.download_button("⬇️ Download segmented customers (CSV)",
                       rfm[["customer_id", "recency", "frequency", "monetary", "segment"]].to_csv(index=False),
                       "customer_segments.csv", "text/csv")

# ================================================================ MARKET BASKET
elif page.startswith("🧺"):
    hero("🧺 Market Basket Analysis", "Association rules (A → B) mined from product pairs across all orders")
    rules = D["rules"]
    c1, c2, c3 = st.columns(3)
    min_sup = c1.slider("Min support (%)", 0.0, 1.0, 0.05, 0.01)
    min_conf = c2.slider("Min confidence (%)", 0, 60, 5)
    min_lift = c3.slider("Min lift", 1.0, 10.0, 1.5, 0.1)
    r = rules[(rules["support"] * 100 >= min_sup) & (rules["confidence"] * 100 >= min_conf) & (rules["lift"] >= min_lift)]
    kpis([("Rules found", f"{len(r):,}", f"of {len(rules):,} candidate rules"),
          ("Strongest lift", f"{r['lift'].max():.1f}×" if len(r) else "–",
           f"{r.iloc[0]['antecedent']} → {r.iloc[0]['consequent']}" if len(r) else "no rule"),
          ("Orders analysed", num(STATS["orders"]), "pairs counted in MapReduce")])

    c1, c2 = st.columns([1.2, 1])
    with c1:
        t = r.head(15).assign(rule=lambda x: x["antecedent"] + " → " + x["consequent"]).iloc[::-1]
        fig = px.bar(t, x="lift", y="rule", orientation="h", color="confidence", color_continuous_scale="Blues",
                     title="Top 15 rules by lift", hover_data={"support": ":.3%", "confidence": ":.1%"})
        fig.update_yaxes(title=None)
        show(fig, 520)
    with c2:
        st.markdown('<div class="section">🎯 Product recommender</div>', unsafe_allow_html=True)
        item = st.selectbox("Customer added to cart:", sorted(rules["antecedent"].unique()))
        rec = rules[rules["antecedent"] == item].nlargest(5, "lift")
        for x in rec.itertuples():
            st.markdown(f"**{x.consequent}** — {x.confidence * 100:.1f}% also buy it · lift {x.lift:.1f}×")
            st.progress(min(x.confidence / max(rec["confidence"].max(), 1e-9), 1.0))
        with st.expander("What do the metrics mean?"):
            st.markdown("- **Support**: share of all orders containing both A and B\n"
                        "- **Confidence**: of orders with A, the share that also have B\n"
                        "- **Lift**: how much more likely B is when A is bought (> 1 = positive association)")
    table(r.assign(support=(r["support"] * 100).round(3), confidence=(r["confidence"] * 100).round(1),
                   lift=r["lift"].round(2)).rename(columns={"support": "support_%", "confidence": "confidence_%",
                                                            "orders": "orders_together"}).head(200))

# ================================================================ PIPELINE
elif page.startswith("⚙️"):
    hero("⚙️ Big Data Pipeline", "How the data is ingested, partitioned, processed in parallel and served")
    s = STATS
    kpis([("Records", num(s["rows"]), f"{s['bytes'] / 1e6:.0f} MB raw CSV"),
          ("Partitions", str(s["partitions"]), "HDFS-style blocks"),
          ("Workers", str(s["workers"]), f"{s['distinct_workers']} processes used"),
          ("Job time", f"{s['total_seconds']}s", f"map {s['map_seconds']}s · reduce {s['reduce_seconds']}s · "
                                                  f"worker start-up {s.get('worker_startup_seconds', 0)}s"),
          ("Throughput", f"{num(s['rows_per_second'])}/s", "rows processed")])

    st.graphviz_chart("""
    digraph {
      rankdir=LR; bgcolor="transparent";
      node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11 color="#C7D2FE" fillcolor="#EEF2FF"];
      edge [color="#94A3B8"];
      src [label="Transactions\\n(generate_data.py)" fillcolor="#E0F2FE" color="#7DD3FC"];
      subgraph cluster_p { label="Distributed storage (partitions)"; fontname="Helvetica"; color="#CBD5E1";
        p0 [label="part-00000"]; p1 [label="part-00001"]; pn [label="part-0000N"]; }
      subgraph cluster_m { label="MAP (parallel workers)"; fontname="Helvetica"; color="#CBD5E1";
        m0 [label="map task" fillcolor="#DCFCE7" color="#86EFAC"]; m1 [label="map task" fillcolor="#DCFCE7" color="#86EFAC"];
        mn [label="map task" fillcolor="#DCFCE7" color="#86EFAC"]; }
      r [label="SHUFFLE + REDUCE\\n(merge by key)" fillcolor="#FEF3C7" color="#FCD34D"];
      out [label="Serving layer\\nresults/*.csv"];
      ml [label="Analytics\\nK-Means · Assoc. rules · Forecast" fillcolor="#FCE7F3" color="#F9A8D4"];
      ui [label="Dashboard\\n(Streamlit)" fillcolor="#E0E7FF" color="#A5B4FC"];
      src -> {p0 p1 pn}; p0 -> m0; p1 -> m1; pn -> mn; {m0 m1 mn} -> r -> out -> ml -> ui;
    }""", width="stretch")

    per = pd.DataFrame(s["per_partition"])
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(per, x="partition", y="seconds", color="worker_pid", title="Map task time per partition",
                     color_continuous_scale="Viridis")
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(title=None, tickangle=-45)
        show(fig)
    with c2:
        if s.get("benchmark"):
            b = s["benchmark"]
            fig = px.bar(x=["Serial (1 worker)", f"Parallel ({s['workers']} workers)"],
                         y=[b["serial_seconds"], b["parallel_seconds"]], text_auto=".2f",
                         color=["serial", "parallel"], color_discrete_sequence=["#CBD5E1", PALETTE[0]],
                         title=f"Speed-up from parallel processing: {b['speedup']}×")
            fig.update_layout(showlegend=False)
            fig.update_yaxes(title="seconds")
            fig.update_xaxes(title=None)
            show(fig)
        else:
            est = s["cpu_seconds_in_mappers"] / max(s["map_seconds"], 1e-9)
            st.metric("Estimated parallel speed-up (CPU time ÷ wall time)", f"{est:.2f}×")
            st.caption("Run the pipeline with **benchmark** ticked below to measure serial vs. parallel exactly.")

    with st.expander("📄 Per-partition statistics"):
        table(per)

    st.markdown('<div class="section">Re-run the pipeline</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    workers = c1.slider("Workers (CPU processes)", 1, os.cpu_count() or 1, os.cpu_count() or 1)
    bench = c1.checkbox("Benchmark vs. 1 worker", value=True)
    if c1.button("▶️ Run MapReduce job", type="primary"):
        if run_script(["process.py", "--workers", str(workers)] + (["--benchmark"] if bench else []),
                      "Running MapReduce job ..."):
            st.cache_data.clear()
            st.rerun()
    g_orders = c2.number_input("Orders to generate", 50_000, 5_000_000, 520_000, step=50_000)
    g_parts = c2.number_input("Partitions", 2, 64, s["partitions"])
    if c2.button("🔄 Regenerate dataset + run"):
        if run_script(["generate_data.py", "--orders", str(g_orders), "--partitions", str(g_parts)], "Generating ...") \
                and run_script(["process.py", "--workers", str(workers)], "Processing ..."):
            st.cache_data.clear()
            st.rerun()
    c3.info("**Big Data 5 V's here**\n\n**Volume** – 1M+ rows, scalable to 10M\n\n"
            "**Velocity** – parallel processing\n\n**Variety** – time, geo, product, payment data\n\n"
            "**Veracity** – validated aggregates\n\n**Value** – segments, rules, forecast")

# ================================================================ EXPLORER
else:
    hero("🔎 Data Explorer", "Peek into the raw partitioned dataset")
    parts = sorted(RAW.glob("part-*.csv"))
    if not parts:
        st.warning("Raw partitions not found.")
        st.stop()
    c1, c2 = st.columns([1, 3])
    p = c1.selectbox("Partition", [x.name for x in parts])
    n = c1.slider("Rows to load", 100, 5000, 500, 100)
    df = pd.read_csv(RAW / p, nrows=n)
    c1.metric("File size", f"{(RAW / p).stat().st_size / 1e6:.1f} MB")
    q = c2.text_input("Filter rows (pandas query)", placeholder="e.g.  category == 'Electronics' and amount > 5000")
    if q:
        try:
            df = df.query(q)
        except Exception as e:  # noqa: BLE001 - show any query error to the user
            c2.error(f"Invalid query: {e}")
    with c2:
        table(df, height=380)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section">Schema</div>', unsafe_allow_html=True)
        table(pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values,
                            "example": df.iloc[0].astype(str).values if len(df) else ""}))
    with c2:
        st.markdown('<div class="section">Summary statistics</div>', unsafe_allow_html=True)
        table(df.describe().T.round(2).reset_index().rename(columns={"index": "column"}))
