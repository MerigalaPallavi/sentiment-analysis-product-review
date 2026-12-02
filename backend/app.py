
import os
import sys
import json
import shutil
import subprocess
import threading
from collections import Counter
from datetime import datetime

import pandas as pd
from flask import (
    Flask, request, jsonify, send_from_directory,
    Response
)

# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

BASE = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

def D(*paths):
    return os.path.join(BASE, *paths)

RSCRIPT = os.environ.get("RSCRIPT", "Rscript")

REQ = [
    "Product_ID",
    "Product_Name",
    "Customer_ID",
    "Review_Text",
    "Rating",
    "Review_Date"
]

for folder in ("datasets", "outputs"):
    os.makedirs(D(folder), exist_ok=True)

app = Flask(
    __name__,
    static_folder=D("frontend"),
    static_url_path=""
)

app.config["MAX_CONTENT_LENGTH"] = 2 * 1024**3

# Prevent simultaneous upload jobs.
JOB_LOCK = threading.Lock()

ST = {
    "stage": "idle",
    "mode": None,
    "log": [],
    "error": None,
    "started_at": None,
    "finished_at": None
}


# =========================================================
# 2. COMMON FUNCTIONS
# =========================================================

def log(message):
    ST["log"].append(
        f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
    )


def J(data):
    return Response(
        json.dumps(
            data,
            default=lambda x: (
                x.item() if hasattr(x, "item") else str(x)
            )
        ),
        mimetype="application/json"
    )


def run_command(command, input_data=None):
    return subprocess.run(
        command,
        input=input_data,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=BASE
    )


def image_exists(filename):
    return os.path.isfile(D("outputs", filename))


def get_summary_frame():
    path = D("outputs", "analyzed.csv")

    if not os.path.exists(path):
        return None

    return pd.read_csv(path)


# =========================================================
# 3. DATASET PROCESSING PIPELINE
# =========================================================

def pipeline(path, mode):

    try:
        ST.update(
            stage="validating",
            mode=mode,
            log=[],
            error=None,
            started_at=datetime.now().isoformat(),
            finished_at=None
        )

        log("Starting dataset validation.")

        if mode not in ("local", "hadoop"):
            raise ValueError("Invalid processing mode.")

        df = pd.read_csv(path)

        missing = [
            column for column in REQ
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Required columns are missing: {missing}"
            )

        original_count = len(df)

        df = df[REQ].dropna(
            subset=["Review_Text", "Product_Name"]
        ).copy()

        df["Review_Text"] = (
            df["Review_Text"]
            .astype(str)
            .str.replace(
                r"[\r\n\t]+",
                " ",
                regex=True
            )
            .str.strip()
        )

        df = df[df["Review_Text"] != ""]

        df["Rating"] = pd.to_numeric(
            df["Rating"],
            errors="coerce"
        )

        df = df.dropna(subset=["Rating"])

        if df.empty:
            raise ValueError(
                "No valid reviews found in the uploaded dataset."
            )

        if not df["Rating"].between(1, 5).all():
            raise ValueError(
                "Ratings must be between 1 and 5."
            )

        after_cleaning = len(df)

        df = df.drop_duplicates(
            subset=[
                "Customer_ID",
                "Product_ID",
                "Review_Text"
            ]
        )

        cleaned_count = len(df)

        log(f"Original records: {original_count}")
        log(f"Valid records: {after_cleaning}")
        log(f"Records after duplicate removal: {cleaned_count}")
        log(f"Removed records: {original_count - cleaned_count}")

        source = D(
            "datasets",
            "clean_for_hdfs.csv"
        )

        df.to_csv(source, index=False)

        processed = D(
            "outputs",
            "processed.tsv"
        )

        # -------------------------------------------------
        # LOCAL PYTHON MAPPER AND REDUCER
        # -------------------------------------------------

        if mode == "local":

            ST["stage"] = "local-mapreduce"

            log(
                "LOCAL MODE: Running Python Mapper and Reducer."
            )

            mapper = run_command(
                [
                    sys.executable,
                    D("hadoop", "mapper.py")
                ],
                input_data=df.to_csv(index=False)
            )

            if mapper.returncode != 0:
                raise RuntimeError(
                    "Mapper failed: " + mapper.stderr[-1000:]
                )

            sorted_output = "".join(
                sorted(mapper.stdout.splitlines(True))
            )

            reducer = run_command(
                [
                    sys.executable,
                    D("hadoop", "reducer.py")
                ],
                input_data=sorted_output
            )

            if reducer.returncode != 0:
                raise RuntimeError(
                    "Reducer failed: " + reducer.stderr[-1000:]
                )

            with open(
                processed,
                "w",
                encoding="utf-8"
            ) as file:
                file.write(reducer.stdout)

            log("Local Mapper completed.")
            log("Local Reducer completed.")

        # -------------------------------------------------
        # REAL HADOOP
        # -------------------------------------------------

        elif mode == "hadoop":

            ST["stage"] = "hadoop"

            if not shutil.which("hdfs"):
                raise RuntimeError(
                    "Hadoop command 'hdfs' was not found. "
                    "Configure Hadoop or select Local Mode."
                )

            script = D("hadoop", "run_hadoop.sh")

            if not os.path.exists(script):
                raise RuntimeError(
                    "Hadoop execution script not found."
                )

            log("Starting real Hadoop HDFS and MapReduce.")

            result = run_command(
                [
                    "bash",
                    script,
                    source,
                    processed
                ]
            )

            log(result.stdout[-3000:])
            log(result.stderr[-3000:])

            if result.returncode != 0:
                raise RuntimeError(
                    "Hadoop processing failed."
                )

            if not os.path.exists(processed):
                raise RuntimeError(
                    "Hadoop did not generate the expected output."
                )

            log("Hadoop MapReduce completed.")

        # -------------------------------------------------
        # R SENTIMENT ANALYSIS
        # -------------------------------------------------

        ST["stage"] = "R"

        log("Starting R sentiment analysis.")

        r_script = D(
            "r_scripts",
            "sentiment.R"
        )

        if not os.path.exists(r_script):
            raise RuntimeError(
                "R sentiment.R script was not found."
            )

        r = run_command(
            [
                RSCRIPT,
                r_script,
                processed,
                D("outputs")
            ]
        )

        if r.stdout.strip():
            log(r.stdout[-3000:])

        if r.stderr.strip():
            log(r.stderr[-3000:])

        if r.returncode != 0:
            raise RuntimeError(
                "R sentiment analysis failed. "
                "Check the execution log."
            )

        if not os.path.exists(
            D("outputs", "analyzed.csv")
        ):
            raise RuntimeError(
                "R script completed without generating analyzed.csv."
            )

        log("R sentiment analysis completed.")
        log("Charts and output files generated.")

        ST["stage"] = "done"
        ST["finished_at"] = datetime.now().isoformat()

        log("All processing stages completed successfully.")

    except Exception as error:

        ST["stage"] = "error"
        ST["error"] = str(error)
        ST["finished_at"] = datetime.now().isoformat()

        log("ERROR: " + str(error))

    finally:
        JOB_LOCK.release()


# =========================================================
# 4. HOME PAGE
# =========================================================

@app.route("/")
def index():
    return app.send_static_file("index.html")


# =========================================================
# 5. DATASET UPLOAD API
# =========================================================

@app.route("/api/upload", methods=["POST"])
def upload():

    f = request.files.get("file")

    if not f or not f.filename:
        return jsonify(
            error="Please select a CSV file."
        ), 400

    if not f.filename.lower().endswith(".csv"):
        return jsonify(
            error="Only CSV files are supported."
        ), 400

    mode = request.form.get("mode", "local")

    if mode not in ("local", "hadoop"):
        return jsonify(
            error="Invalid processing mode."
        ), 400

    if not JOB_LOCK.acquire(blocking=False):
        return jsonify(
            error="Another processing job is already running."
        ), 409

    try:

        uploaded_path = D(
            "datasets",
            "uploaded.csv"
        )

        f.save(uploaded_path)

        thread = threading.Thread(
            target=pipeline,
            args=(uploaded_path, mode),
            daemon=True
        )

        thread.start()

        return jsonify(
            ok=True,
            message="Dataset uploaded. Processing started."
        )

    except Exception as error:

        JOB_LOCK.release()

        return jsonify(
            error=str(error)
        ), 500


# =========================================================
# 6. PROCESSING STATUS API
# =========================================================

@app.route("/api/status")
def status():
    return J(ST)


@app.route("/api/health")
def health():
    return jsonify(
        status="online",
        application="ReviewIQ",
        processing_stage=ST["stage"]
    )


# =========================================================
# 7. LOAD ANALYZED DATA
# =========================================================

def load():
    return get_summary_frame()


# =========================================================
# 8. PRODUCT-WISE STATISTICS
# =========================================================

def prod_table(df):

    g = (
        df.groupby("Product_Name")
        .agg(
            reviews=("Sentiment", "size"),
            avg_rating=("Rating", "mean")
        )
        .round(2)
    )

    for sentiment in (
        "Positive",
        "Negative",
        "Neutral"
    ):

        counts = (
            df[df.Sentiment == sentiment]
            .groupby("Product_Name")
            .size()
        )

        g[sentiment] = counts

    g = g.fillna(0)

    for sentiment in (
        "Positive",
        "Negative",
        "Neutral"
    ):
        g[sentiment] = g[sentiment].astype(int)

    g = g.reset_index()

    g["pos_pct"] = (
        100 * g["Positive"] / g["reviews"]
    ).round(1)

    return g


# =========================================================
# 9. POSITIVE AND NEGATIVE WORD DATA
# =========================================================

def words(filename):

    path = D("outputs", filename)

    if not os.path.exists(path):
        return []

    try:
        df = pd.read_csv(path)

        return df.to_dict("records")

    except Exception:
        return []


# =========================================================
# 10. MAIN DASHBOARD SUMMARY API
# =========================================================

@app.route("/api/summary")
def summary():

    df = load()

    if df is None:
        return jsonify(ready=False)

    if df.empty:
        return jsonify(ready=False)

    if "Sentiment" not in df.columns:
        return jsonify(
            ready=False,
            error="Sentiment column is missing."
        ), 500

    counts = df["Sentiment"].value_counts()

    total = len(df)

    positive = int(counts.get("Positive", 0))
    negative = int(counts.get("Negative", 0))
    neutral = int(counts.get("Neutral", 0))

    products = prod_table(df)

    # Monthly sentiment trend
    df = df.copy()

    df["m"] = pd.to_datetime(
        df["Review_Date"],
        errors="coerce"
    ).dt.to_period("M").astype(str)

    trend = (
        df[df["m"] != "NaT"]
        .groupby(["m", "Sentiment"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .to_dict("records")
    )

    # Ensure all three sentiment columns are available.
    for row in trend:
        for sentiment in (
            "Positive",
            "Negative",
            "Neutral"
        ):
            row.setdefault(sentiment, 0)

    # Rating distribution
    ratings = (
        df["Rating"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    result = {
        "ready": True,
        "total": total,

        "positive": positive,
        "negative": negative,
        "neutral": neutral,

        "pos_pct": round(
            100 * positive / total, 1
        ),

        "neg_pct": round(
            100 * negative / total, 1
        ),

        "neutral_pct": round(
            100 * neutral / total, 1
        ),

        "most_reviewed": (
            products.nlargest(5, "reviews")
            .to_dict("records")
        ),

        "most_positive": (
            products[products.reviews >= 3]
            .nlargest(5, "pos_pct")
            .to_dict("records")
        ),

        "most_negative": (
            products.nlargest(5, "Negative")
            .to_dict("records")
        ),

        "ratings": ratings,
        "trend": trend,

        "pos_words": words("pos_words.csv"),
        "neg_words": words("neg_words.csv"),

        "products": products.to_dict("records"),

        "processing_mode": ST["mode"],
        "processing_status": ST["stage"]
    }

    return J(result)


# =========================================================
# 11. INDIVIDUAL PRODUCT ANALYSIS API
# =========================================================

@app.route("/api/product")
def product():

    df = load()

    name = request.args.get("name", "").strip()

    if df is None:
        return jsonify(
            error="No analysis is available. Upload a dataset first."
        ), 404

    if not name:
        return jsonify(
            error="Select a product."
        ), 400

    selected = df[
        df["Product_Name"].astype(str) == name
    ]

    if selected.empty:
        return jsonify(
            error="Product not found."
        ), 404

    def top_words(sentiment):

        if "Clean_Text" not in selected.columns:
            return []

        return Counter(
            word
            for text in selected[
                selected["Sentiment"] == sentiment
            ]["Clean_Text"].dropna()
            for word in str(text).split()
        ).most_common(8)

    result = {
        "name": name,

        "total": len(selected),

        "positive": int(
            (selected["Sentiment"] == "Positive").sum()
        ),

        "negative": int(
            (selected["Sentiment"] == "Negative").sum()
        ),

        "neutral": int(
            (selected["Sentiment"] == "Neutral").sum()
        ),

        "avg_rating": round(
            float(selected["Rating"].mean()), 2
        ),

        "top_positive": top_words("Positive"),
        "top_negative": top_words("Negative"),

        "sample": selected[
            ["Review_Text", "Sentiment", "Score"]
        ].head(10).to_dict("records")
    }

    return J(result)


# =========================================================
# 12. SINGLE REVIEW SENTIMENT ANALYSIS
# =========================================================

@app.route("/api/analyze", methods=["POST"])
def analyze():

    data = request.get_json(silent=True) or {}

    review = str(data.get("text", "")).strip()

    if not review:
        return jsonify(
            error="Please enter a review."
        ), 400

    if len(review) > 10000:
        return jsonify(
            error="Review is too long. Maximum 10,000 characters."
        ), 400

    script = D(
        "r_scripts",
        "single_review.R"
    )

    if not os.path.exists(script):
        return jsonify(
            error="single_review.R was not found."
        ), 500

    try:

        result = run_command(
            [
                RSCRIPT,
                script,
                review
            ]
        )

        if result.returncode != 0:
            return jsonify(
                error=result.stderr[-1000:]
            ), 500

        # Validate R JSON output.
        json.loads(result.stdout)

        return Response(
            result.stdout,
            mimetype="application/json"
        )

    except json.JSONDecodeError:
        return jsonify(
            error="R returned invalid JSON output."
        ), 500

    except Exception as error:
        return jsonify(
            error=str(error)
        ), 500


# =========================================================
# 13. OUTPUT IMAGE ACCESS
# =========================================================

@app.route("/outputs/<path:filename>")
def outputs(filename):

    return send_from_directory(
        D("outputs"),
        filename
    )


# =========================================================
# 14. PROFESSIONAL PRINTABLE REPORT
# =========================================================

@app.route("/api/report")
def report():

    df = load()

    if df is None or df.empty:
        return (
            "Please upload and process a dataset before "
            "generating the report.",
            404
        )

    counts = df["Sentiment"].value_counts()

    total = len(df)

    positive = int(counts.get("Positive", 0))
    negative = int(counts.get("Negative", 0))
    neutral = int(counts.get("Neutral", 0))

    pct = lambda n: round(
        100 * n / total, 1
    ) if total else 0.0

    products = prod_table(df)

    # Formal product ranking by review volume.
    ranked = (
        products.sort_values(
            ["reviews", "avg_rating"],
            ascending=[False, False]
        )
        .head(15)
        .copy()
    )

    ranked.insert(
        0,
        "Rank",
        range(1, len(ranked) + 1)
    )

    ranked = ranked.rename(
        columns={
            "Product_Name": "Product",
            "reviews": "Total reviews",
            "avg_rating": "Average rating",
            "Positive": "Positive",
            "Negative": "Negative",
            "Neutral": "Neutral",
            "pos_pct": "Positive %"
        }
    )

    table = ranked.to_html(
        index=False,
        classes="report-table",
        border=0,
        escape=True,
        float_format=lambda x: f"{x:.1f}"
    )

    # Report charts
    images = [
        (
            "sentiment_dist.png",
            "01. Sentiment Distribution",
            "Overall percentage of positive, negative and neutral reviews."
        ),
        (
            "product_sentiment.png",
            "02. Product-wise Sentiment Comparison",
            "Comparison of sentiment counts for individual products."
        ),
        (
            "rating_dist.png",
            "03. Customer Rating Distribution",
            "Distribution of customer ratings from one to five stars."
        ),
        (
            "trend.png",
            "04. Customer Sentiment Trend",
            "Monthly changes in customer sentiment where dates are available."
        ),
        (
            "positive_wordcloud.png",
            "05. Positive Review Word Cloud",
            "Frequently occurring words in positive customer reviews."
        ),
        (
            "negative_wordcloud.png",
            "06. Negative Review Word Cloud",
            "Frequently occurring words in negative customer reviews."
        ),
        (
            "wordcloud.png",
            "07. Combined Word Cloud",
            "Combined vocabulary from customer reviews."
        )
    ]

    chart_cards = ""

    for filename, title, description in images:

        if image_exists(filename):

            chart_cards += f"""
            <section class="chart-card">
                <h3>{title}</h3>
                <p>{description}</p>
                <img
                    src="/outputs/{filename}"
                    alt="{title}"
                >
            </section>
            """

        else:

            chart_cards += f"""
            <section class="chart-card missing">
                <h3>{title}</h3>
                <p>{description}</p>
                <p class="missing-note">
                    This visualization has not been generated.
                    Check the R script.
                </p>
            </section>
            """

    # Product highlights
    best_rating = (
        products.sort_values(
            "avg_rating",
            ascending=False
        ).iloc[0]
    )

    best_positive = (
        products.sort_values(
            "pos_pct",
            ascending=False
        ).iloc[0]
    )

    worst_negative = (
        products.sort_values(
            "Negative",
            ascending=False
        ).iloc[0]
    )

    mode = ST.get("mode") or "Not recorded"

    generated = datetime.now().strftime(
        "%d %B %Y, %I:%M %p"
    )

    # Formal HTML report
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">

<title>ReviewIQ - Sentiment Analysis Report</title>

<style>
:root {{
 --ink:#17243b;
 --muted:#718096;
 --line:#e5eaf1;
 --blue:#315bba;
 --green:#168b5c;
 --red:#d74747;
 --gray:#8792a2;
}}

* {{box-sizing:border-box}}

body {{
 margin:0;
 background:#f3f6fa;
 color:var(--ink);
 font-family:Arial,Helvetica,sans-serif;
 font-size:14px;
 line-height:1.55;
}}

.page {{
 width:100%;
 max-width:none;
 margin:0;
 padding:0 16px;
}}
header {{
 background:linear-gradient(120deg,#17243b,#345da9);
 color:white;
 padding:36px;
 border-radius:15px 15px 0 0;
}}

header h1 {{
 margin:0 0 8px;
 font-size:29px;
}}

header p {{
 margin:0;
 color:#d7e3f6;
}}

.toolbar {{
 display:flex;
 justify-content:flex-end;
 gap:10px;
 padding:15px 0;
}}

button {{
 border:0;
 border-radius:8px;
 padding:11px 17px;
 background:var(--blue);
 color:white;
 font-weight:700;
 cursor:pointer;
}}

.secondary {{
 background:white;
 color:var(--blue);
 border:1px solid var(--line);
}}

main {{
 background:white;
 width:100%;
 padding:36px;
 border:1px solid var(--line);
 border-top:0;
 border-radius:0 0 15px 15px;
}}

h2 {{
 font-size:21px;
 margin:32px 0 13px;
 padding-bottom:9px;
 border-bottom:2px solid var(--line);
}}

h3 {{
 font-size:16px;
 margin:0 0 5px;
}}

.muted {{color:var(--muted)}}

.kpis {{
 display:grid;
 grid-template-columns:repeat(4,1fr);
 gap:13px;
 margin:22px 0 26px;
}}

.kpi {{
 background:#fafbfd;
 border:1px solid var(--line);
 border-radius:11px;
 padding:17px;
}}

.kpi small {{
 display:block;
 color:var(--muted);
}}

.kpi strong {{
 display:block;
 font-size:26px;
 margin-top:5px;
}}

.green {{color:var(--green)}}
.red {{color:var(--red)}}
.gray {{color:var(--gray)}}

.distribution {{
 display:flex;
 height:15px;
 border-radius:30px;
 overflow:hidden;
 margin:12px 0 20px;
 background:#eee;
}}

.distribution .pos {{
 background:#20a36d;
 width:{pct(positive)}%;
}}

.distribution .neg {{
 background:#dc5353;
 width:{pct(negative)}%;
}}

.distribution .neu {{
 background:#9aa5b4;
 width:{pct(neutral)}%;
}}

.legend {{
 display:flex;
 gap:20px;
 flex-wrap:wrap;
 font-size:12px;
 margin-bottom:22px;
}}

.legend span:before {{
 content:"";
 width:9px;
 height:9px;
 border-radius:50%;
 display:inline-block;
 margin-right:7px;
 background:currentColor;
}}

.charts {{
 display:grid;
 grid-template-columns:repeat(2,minmax(0,1fr));
 gap:24px;
 width:100%;
}}

.chart-card {{
 width:100%;
 min-width:0;
 padding:22px;
}}

.chart-card img {{
 display:block;
 width:100%;
 max-height:450px;
 object-fit:contain;
}}

.chart-card {{
 border:1px solid var(--line);
 border-radius:11px;
 padding:16px;
 break-inside:avoid;
}}

.chart-card p {{
 color:var(--muted);
 font-size:12px;
 margin:0 0 12px;
}}

.chart-card img {{
 display:block;
 width:100%;
 max-height:350px;
 object-fit:contain;
}}

.missing-note {{
 padding:15px;
 background:#fff7e8;
 color:#956b25;
 border-radius:8px;
}}

.insights {{
 display:grid;
 grid-template-columns:repeat(3,1fr);
 gap:12px;
 margin:18px 0;
}}

.insight {{
 border:1px solid var(--line);
 border-left:4px solid var(--blue);
 background:#f8faff;
 padding:15px;
 border-radius:8px;
}}

.insight b {{
 display:block;
 margin:5px 0;
 font-size:15px;
}}

.table-wrap {{
 overflow-x:auto;
}}

.report-table {{
 width:100%;
 border-collapse:collapse;
 font-size:12px;
}}

.report-table th {{
 background:#1d304d;
 color:white;
 padding:12px 9px;
 text-align:left;
 white-space:nowrap;
}}

.report-table td {{
 padding:11px 9px;
 border-bottom:1px solid var(--line);
}}

.report-table tbody tr:nth-child(even) {{
 background:#f5f8fc;
}}

.method {{
 background:#f6f8fc;
 border:1px solid var(--line);
 border-radius:9px;
 padding:16px;
 color:#536176;
}}

footer {{
 text-align:center;
 color:var(--muted);
 padding:20px;
 font-size:11px;
}}

@media(max-width:760px) {{
 .charts {{grid-template-columns:1fr}}
 .kpis {{grid-template-columns:repeat(2,1fr)}}
 .insights {{grid-template-columns:1fr}}
 main {{padding:18px}}
 header {{padding:24px}}
}}

@media print {{
 @page {{size:A4 portrait;margin:10mm}}

 body {{background:white;font-size:10px}}

 .page {{width:100%;max-width:none;margin:0;padding:0}}

 header {{border-radius:0;padding:20px}}

 main {{width:100%;border:0;padding:17px}}

 .toolbar {{display:none !important}}

 .charts {{gap:10px}}

 .chart-card {{
  break-inside:avoid;
  page-break-inside:avoid;
 }}

 .chart-card img {{max-height:260px}}

 h2 {{break-after:avoid}}

 .report-table {{font-size:9px}}

 .report-table th,
 .report-table td {{padding:6px}}

 footer {{padding:8px}}
}}
</style>
</head>

<body>
<div class="page">

<header>
 <div style="font-size:11px;letter-spacing:2px;color:#c7d8f7;font-weight:bold">
  REVIEWIQ · PRODUCT REVIEW INTELLIGENCE
 </div>

 <h1>Customer Review Sentiment Analysis</h1>

 <p>
  Comprehensive Product Review Analysis Report
  &nbsp; | &nbsp;
  Mode: {mode}
  &nbsp; | &nbsp;
  Reviews: {total:,}
 </p>
</header>

<div class="toolbar">
 <button class="secondary" onclick="window.close()">
  Close Report
 </button>

 <button onclick="window.print()">
  Print Report / Save as PDF
 </button>
</div>

<main>

<p class="muted">
This report presents customer sentiment, product performance,
rating distribution, review trends and frequently occurring
positive and negative vocabulary.
</p>

<h2>1. Executive Summary</h2>

<div class="kpis">

 <div class="kpi">
  <small>Total reviews analyzed</small>
  <strong>{total:,}</strong>
 </div>

 <div class="kpi">
  <small>Positive reviews</small>
  <strong class="green">{positive:,}</strong>
  <small>{pct(positive)}% of total reviews</small>
 </div>

 <div class="kpi">
  <small>Negative reviews</small>
  <strong class="red">{negative:,}</strong>
  <small>{pct(negative)}% of total reviews</small>
 </div>

 <div class="kpi">
  <small>Neutral reviews</small>
  <strong class="gray">{neutral:,}</strong>
  <small>{pct(neutral)}% of total reviews</small>
 </div>

</div>

<h3>Sentiment percentage distribution</h3>

<div class="distribution">
 <div class="pos"></div>
 <div class="neg"></div>
 <div class="neu"></div>
</div>

<div class="legend">
 <span style="color:#20a36d">Positive: {pct(positive)}%</span>
 <span style="color:#dc5353">Negative: {pct(negative)}%</span>
 <span style="color:#9aa5b4">Neutral: {pct(neutral)}%</span>
</div>

<h2>2. Visual Analysis</h2>

<div class="charts">
 {chart_cards}
</div>

<h2>3. Top Products Analysis</h2>

<p class="muted">
Products are ranked by total review volume.
Average rating is calculated on a scale of 1 to 5.
Positive percentage represents the share of positive reviews
for each product.
</p>

<div class="insights">

 <div class="insight">
  <small class="muted">HIGHEST AVERAGE RATING</small>
  <b>{best_rating['Product_Name']}</b>
  <span>{best_rating['avg_rating']:.2f} / 5</span>
 </div>

 <div class="insight">
  <small class="muted">HIGHEST POSITIVE SHARE</small>
  <b>{best_positive['Product_Name']}</b>
  <span>{best_positive['pos_pct']:.1f}% positive</span>
 </div>

 <div class="insight">
  <small class="muted">MOST NEGATIVE REVIEWS</small>
  <b>{worst_negative['Product_Name']}</b>
  <span>{int(worst_negative['Negative'])} negative reviews</span>
 </div>

</div>

<div class="table-wrap">
 {table}
</div>

<h2>4. Methodology</h2>

<div class="method">
 <p>
 <b>Data cleaning:</b>
 Missing review text, invalid ratings and duplicate
 customer-product-review records are removed before analysis.
 </p>

 <p>
 <b>Python processing:</b>
 Python and pandas validate and prepare the review dataset.
 The Mapper and Reducer scripts process records in local mode,
 or the Hadoop execution script processes them when real
 Hadoop mode is selected.
 </p>

 <p>
 <b>R sentiment analysis:</b>
 R applies lexicon-based sentiment scoring using the
 Bing sentiment lexicon. Positive, negative and neutral
 labels are determined from the resulting score.
 </p>

 <p class="mb-0">
 <b>Limitation:</b>
 Lexicon-based classification evaluates individual words
 and may not fully understand sarcasm, context, negation
 or complex expressions.
 </p>
</div>

<h2>5. Processing Information</h2>

<div class="method">
 <p><b>Processing mode:</b> {mode}</p>
 <p><b>Processing status:</b> {ST.get("stage", "Unknown")}</p>
 <p><b>Report generated:</b> {datetime.now().strftime("%d %B %Y, %I:%M %p")}</p>
 <p class="mb-0"><b>Application:</b> ReviewIQ – Sentiment Analysis of Product Reviews</p>
</div>

</main>

<footer>
 Generated by ReviewIQ · Product Review Intelligence Platform
</footer>

</div>
</body>
</html>
"""

    return Response(
        html,
        mimetype="text/html"
    )


# =========================================================
# 15. CSV DOWNLOAD API
# =========================================================

@app.route("/api/download/<name>")
def download(name):

    allowed = (
        "analyzed.csv",
        "processed.tsv",
        "pos_words.csv",
        "neg_words.csv"
    )

    if name not in allowed:
        return "File not found.", 404

    path = D("outputs", name)

    if not os.path.isfile(path):
        return "Requested output has not been generated yet.", 404

    return send_from_directory(
        D("outputs"),
        name,
        as_attachment=True
    )


# =========================================================
# 16. APPLICATION ERROR HANDLERS
# =========================================================

@app.errorhandler(413)
def too_large(error):
    return jsonify(
        error="Uploaded file is too large."
    ), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify(
        error="Requested resource was not found."
    ), 404


# =========================================================
# 17. START FLASK SERVER
# =========================================================

if __name__ == "__main__":

    print("=" * 55)
    print("       REVIEWIQ - SENTIMENT ANALYSIS")
    print("=" * 55)
    print("Application: http://127.0.0.1:5000")
    print("Backend: Flask")
    print("Processing: Python Mapper + Reducer")
    print("Sentiment: R and Bing Lexicon")
    print("=" * 55)

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True
    )
