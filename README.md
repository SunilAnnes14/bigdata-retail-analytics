# ShopStream — Big Data Retail Sales Analytics (Mini Project)

An end-to-end Big Data Analytics mini project. It ingests **1 million+ e-commerce
transactions**, stores them as **partitions** (like HDFS blocks), processes them in
parallel with a **MapReduce** engine, applies **analytics / machine learning**
(K-Means segmentation, association rules, forecasting), and presents everything in an
interactive **web dashboard**.

---

## 1. Abstract
Online retailers generate huge volumes of transaction data every day. This data is too large
to analyse comfortably as one file on one CPU core. This project shows the standard Big Data
workflow: **Ingest → Store (partitioned) → Process (MapReduce, parallel) → Analyse → Visualise**.
It turns raw transactions into business insight: sales trends, best-selling products, customer
segments, products that are bought together, and a revenue forecast.

## 2. Objectives
1. Generate and store a large dataset (1M+ rows, ~120 MB) in partitioned form.
2. Implement the MapReduce paradigm (map → shuffle → reduce) and run it in parallel on all CPU cores.
3. Measure scalability (serial vs. parallel speed-up, throughput in rows/sec).
4. Perform descriptive analytics (KPIs, trends, seasonality, geography, payment/device mix).
5. Perform predictive and prescriptive analytics:
   * **RFM + K-Means** customer segmentation
   * **Market Basket Analysis**: association rules with support, confidence and lift
   * **Revenue forecasting** with a trend + seasonality regression
6. Build an interactive dashboard UI for decision makers.

## 3. Architecture
```
 generate_data.py          engine/jobs.py + engine/mapreduce.py           app.py
┌──────────────┐   ┌───────────────┐   ┌───────────────┐   ┌──────────────┐   ┌─────────────────┐
│ Data source  │──►│ Partitioned   │──►│ MAP (parallel │──►│ SHUFFLE +    │──►│ Serving layer   │──► Dashboard
│ 1M+ txns     │   │ storage       │   │ worker procs) │   │ REDUCE       │   │ results/*.csv   │   (Streamlit)
└──────────────┘   │ part-00000..N │   └───────────────┘   └──────────────┘   └─────────────────┘
                   └───────────────┘
```
* **Map**: each worker reads one partition and computes *partial* aggregates for every analytic
  in a single scan (it also acts as a local combiner).
* **Reduce**: partial results are grouped by key and merged (sum, min, max).
* Each map task only sees one partition, so the data never needs to fit in one task's memory.
  Adding cores or machines scales the job out, the same principle Hadoop and Spark use.

## 4. Dataset (synthetic, realistic)
| Column | Description |
|---|---|
| order_id, line_no | order and line item |
| order_ts | timestamp (2024-01-01 → 2025-12-31) |
| customer_id | ~52,000 customers |
| product_id, product_name, category | 55 products in 8 categories |
| unit_price, quantity, discount_pct, amount | pricing |
| city, region | 18 Indian cities, 6 regions |
| payment_method, device | UPI / Card / COD / …, App / Web / Desktop |

The generator builds in realistic patterns for the analytics to discover: yearly growth,
festive-season peaks (Oct–Dec), sale-day spikes, weekend and evening peaks, loyal vs. churned
customers, and products that are frequently bought together.

## 5. Modules / Dashboard pages
| Page | What it shows | Technique |
|---|---|---|
| 🏠 Overview | KPIs, monthly revenue, category / region / city, payment & device mix | Aggregation |
| 📈 Trends & Forecast | daily trend + moving average, seasonality, weekday×hour heatmap, YoY, 6-month forecast | Time series, regression |
| 🛍️ Products | top-N, treemap, Pareto 80/20, price vs. volume | Ranking, Pareto analysis |
| 👥 Customer Segments | RFM clusters, elbow method, segment actions, CSV export | K-Means (scikit-learn) |
| 🧺 Market Basket | association rules, product recommender | Support / confidence / lift |
| ⚙️ Big Data Pipeline | architecture, per-partition timings, serial vs. parallel speed-up, re-run job | MapReduce, parallelism |
| 🔎 Data Explorer | browse raw partitions, query rows, schema, statistics | — |

Sidebar filters (date range, region, category) apply across the analytics pages.

## 6. Technology stack
Python 3 · Pandas · NumPy · multiprocessing (`ProcessPoolExecutor`) · scikit-learn · Plotly · Streamlit

## 7. How to run
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

python generate_data.py           # 1. ingest: ~1M rows in 16 partitions
python process.py --benchmark     # 2. MapReduce job (+ serial vs. parallel benchmark)
streamlit run app.py              # 3. open http://localhost:8501
```
On Windows you can just double-click **run.bat**. Scale up with
`python generate_data.py --orders 3000000 --partitions 32`.

## 8. Project structure
```
bigdata-retail-analytics/
├── generate_data.py     # data ingestion + partitioning
├── process.py           # runs MapReduce job, builds association rules, saves results
├── engine/
│   ├── mapreduce.py     # generic parallel MapReduce engine
│   └── jobs.py          # map & reduce functions for retail analytics
├── app.py               # Streamlit dashboard (7 pages)
├── data/raw/            # partitioned dataset (generated)
└── results/             # aggregated outputs (generated)
```

## 9. Results (sample run)
* About 1,000,000 rows and 520,000 orders processed in seconds on a laptop, with a speed-up
  from parallel workers shown on the Pipeline page.
* Market basket analysis finds the hidden pairs, e.g. *Laptop → Wireless Mouse*,
  *Tea → Biscuits*, *Smartphone → Phone Case*, all with lift well above 1.
* K-Means separates high-value *Champions* from *At Risk* and *Hibernating* customers. A small
  share of customers brings in a large share of revenue.
* Festive months (Oct–Nov) and sale days show clear revenue spikes. The forecast projects the
  next 6 months.

## 10. Conclusion & future scope
The project shows how partitioning plus MapReduce lets commodity hardware process large data,
and how analytics turns that data into decisions. Future scope: run the same jobs on
**Apache Spark / Hadoop** clusters, stream real-time data with **Kafka**, store results in
**Hive / Cassandra**, and use advanced forecasting models (ARIMA / Prophet / LSTM).
