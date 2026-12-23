"""ParkWise — parking availability prediction dashboard."""
from __future__ import annotations

import json
from datetime import date, time
import joblib
import pandas as pd
import streamlit as st

from core import ROOT, make_feature_row, clip_predictions

st.set_page_config(
    page_title="ParkWise — Parking Availability",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e4e4e7;
    }
    .page-header {
        padding-bottom: 1.25rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid #e4e4e7;
    }
    .eyebrow {
        font-size: 0.72rem;
        font-weight: 500;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #71717a;
        margin-bottom: 0.3rem;
    }
    .page-title {
        font-size: 1.9rem;
        font-weight: 600;
        letter-spacing: -0.03em;
        color: #18181b;
        margin: 0;
        line-height: 1.15;
    }
    .page-subtitle {
        font-size: 0.92rem;
        color: #52525b;
        margin: 0.35rem 0 0 0;
    }
    .section-title {
        font-size: 0.95rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: #18181b;
        margin: 0.25rem 0 0.75rem 0;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e4e4e7;
        padding: 16px 18px;
        border-radius: 10px;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.78rem;
        color: #71717a;
        font-weight: 500;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.65rem;
        font-weight: 600;
        color: #18181b;
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stForm"], [data-testid="stExpander"] {
        background: #ffffff;
        border: 1px solid #e4e4e7;
        border-radius: 10px;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 500;
        min-height: 2.5rem;
    }
    .stButton > button[kind="primary"] {
        background: #18181b;
        border-color: #18181b;
        color: #ffffff;
    }
    .status-row {
        font-size: 0.9rem;
        color: #18181b;
        background: #ffffff;
        border: 1px solid #e4e4e7;
        border-radius: 8px;
        padding: 11px 14px;
        margin: 0.75rem 0;
    }
    .dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        margin-right: 8px;
        vertical-align: middle;
    }
    .dot-ok { background: #16a34a; }
    .dot-mid { background: #d97706; }
    .dot-low { background: #dc2626; }
    .footer {
        border-top: 1px solid #e4e4e7;
        margin-top: 2rem;
        padding-top: 1rem;
        color: #71717a;
        font-size: 0.78rem;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #e4e4e7;
        border-radius: 10px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_FILE = ROOT / "models" / "best_model.joblib"
METRICS_FILE = ROOT / "results" / "metrics.json"
DATA_FILE = ROOT / "data" / "cleaned_dataset.csv"


@st.cache_resource(show_spinner="Loading prediction model...")
def get_model():
    return joblib.load(MODEL_FILE)


@st.cache_data(show_spinner="Loading parking metadata...")
def get_metadata():
    return json.loads(METRICS_FILE.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Loading dataset...")
def get_data():
    return pd.read_csv(DATA_FILE, parse_dates=["LastUpdated"])


if not MODEL_FILE.exists() or not METRICS_FILE.exists() or not DATA_FILE.exists():
    st.error("Project files are incomplete. Run `python train.py` from the project folder first.")
    st.code("python train.py\npython -m streamlit run app.py", language="powershell")
    st.stop()

try:
    model = get_model()
    meta = get_metadata()
    data = get_data()
except Exception as exc:
    st.error("The saved model or project data could not be loaded.")
    st.exception(exc)
    st.info("Run `python train.py` again using the Python environment in requirements.txt.")
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### ParkWise")
    st.caption("Parking Availability Predictor")
    st.divider()
    page = st.radio(
        "Navigation",
        ["Predict availability", "Overview", "Model performance", "Explore dataset", "About the project"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"Model: **{meta['best_model']}**")
    st.caption("COMSATS University · AI Lab")

# ---------- Header ----------
st.markdown(
    """
    <div class="page-header">
      <div class="eyebrow">AI Lab &middot; Semester Project</div>
      <h1 class="page-title">ParkWise</h1>
      <p class="page-subtitle">Estimated parking availability for Birmingham lots based on day, time, and seasonal patterns.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metrics = meta["metrics"]
best_scores = metrics[meta["best_model"]]

if page == "Predict availability":
    st.markdown('<div class="section-title">Plan your parking visit</div>', unsafe_allow_html=True)
    st.caption("Choose a parking area, arrival date, and arrival time to estimate available spaces.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            area = st.selectbox("Parking area", meta["parking_areas"])
            chosen_date = st.date_input("Arrival date", value=date.today())
        with col2:
            chosen_time = st.time_input("Arrival time", value=time(10, 0), step=900)
            capacity = int(meta["capacities"][area])
            st.metric("Lot capacity", f"{capacity:,} spaces")

        submitted = st.form_submit_button("Estimate available spaces", type="primary", use_container_width=True)

    available_months = meta.get("available_months", [10, 11, 12])
    if chosen_date.month not in available_months:
        st.caption("Note: training data covers Oct–Dec; other months extrapolate from those patterns.")

    if submitted:
        row = make_feature_row(
            area, capacity, chosen_date.weekday(), chosen_time.hour, chosen_time.minute, chosen_date.month
        )
        estimate = int(round(float(clip_predictions(model.predict(row), [capacity])[0])))
        occupied = max(0, capacity - estimate)
        free_ratio = estimate / capacity if capacity else 0
        st.session_state["last_prediction"] = {
            "area": area,
            "date": chosen_date.strftime("%a, %b %d, %Y"),
            "time": chosen_time.strftime("%H:%M"),
            "capacity": capacity,
            "free": estimate,
            "occupied": occupied,
            "ratio": free_ratio,
            "model": meta["best_model"],
        }
        history = st.session_state.setdefault("prediction_history", [])
        history.insert(0, st.session_state["last_prediction"].copy())
        st.session_state["prediction_history"] = history[:20]

    result = st.session_state.get("last_prediction")
    if result:
        st.markdown('<div class="section-title">Prediction result</div>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        r1.metric("Estimated free spaces", f"{result['free']:,}")
        r2.metric("Estimated occupied", f"{result['occupied']:,}")
        r3.metric("Free capacity", f"{result['ratio']:.1%}")

        if result["ratio"] <= 0.05:
            st.markdown(
                '<div class="status-row"><span class="dot dot-low"></span>'
                'Very limited availability — lot is expected to be nearly full.</div>',
                unsafe_allow_html=True,
            )
        elif result["ratio"] <= 0.25:
            st.markdown(
                '<div class="status-row"><span class="dot dot-mid"></span>'
                'Limited availability — some spaces expected.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-row"><span class="dot dot-ok"></span>'
                f'Availability expected — about <strong>{result["free"]:,}</strong> free spaces.</div>',
                unsafe_allow_html=True,
            )
        st.progress(float(result["ratio"]), text=f"{result['ratio']:.0%} of capacity predicted free")
        st.caption(f"{result['area']} · {result['date']} at {result['time']} · {result['model']}")
    else:
        st.markdown(
            '<div class="status-row" style="color:#71717a;">Submit the form above to generate an estimate.</div>',
            unsafe_allow_html=True,
        )

    history = st.session_state.get("prediction_history", [])
    if history:
        st.markdown('<div class="section-title">Recent predictions</div>', unsafe_allow_html=True)
        hist = pd.DataFrame(history)
        st.dataframe(hist[["area", "date", "time", "capacity", "free", "occupied"]], hide_index=True, use_container_width=True)
        st.download_button(
            "Download prediction history (CSV)",
            hist.to_csv(index=False).encode("utf-8"),
            "parkwise_prediction_history.csv",
            "text/csv",
        )

elif page == "Overview":
    st.markdown('<div class="section-title">Dataset overview</div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Observations", f"{meta['records_after_cleaning']:,}")
    b.metric("Parking areas", len(meta["parking_areas"]))
    c.metric("Best model MAE", f"{best_scores['MAE']:.1f}")
    d.metric("Model R²", f"{best_scores['R2']:.4f}")

    st.markdown(" ")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown('<div class="section-title">Average free spaces by hour</div>', unsafe_allow_html=True)
        hourly = data.groupby("hour", as_index=False)["Available_Spaces"].mean().set_index("hour")
        st.bar_chart(hourly, height=300, color="#18181b")
        st.caption("Average vacancy across all parking areas.")
    with right:
        st.markdown('<div class="section-title">Average free spaces by day</div>', unsafe_allow_html=True)
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekday = data.groupby("weekday")["Available_Spaces"].mean().reindex(range(7))
        weekday.index = day_names
        st.bar_chart(weekday, height=300, color="#52525b")
        st.caption("Historical weekday averages.")

elif page == "Model performance":
    st.markdown('<div class="section-title">Model comparison</div>', unsafe_allow_html=True)
    st.caption("Calculated on the chronological held-out test split. Lower MAE/RMSE is better; higher R² is better.")
    score_df = pd.DataFrame([{"Model": name, **vals} for name, vals in metrics.items()])
    st.dataframe(score_df, hide_index=True, use_container_width=True)
    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.markdown("**Mean absolute error (MAE)**")
        st.bar_chart(score_df.set_index("Model")[["MAE"]], color="#18181b")
    with chart_right:
        st.markdown("**Root mean squared error (RMSE)**")
        st.bar_chart(score_df.set_index("Model")[["RMSE"]], color="#52525b")
    st.caption(f"Selected model: {meta['best_model']} (lowest MAE).")

elif page == "Explore dataset":
    st.markdown('<div class="section-title">Explore dataset</div>', unsafe_allow_html=True)
    st.caption(f"Historical observations from {meta['time_range'][0]} to {meta['time_range'][1]}.")
    f1, f2 = st.columns(2)
    with f1:
        chosen_area = st.selectbox("Filter parking area", ["All areas"] + meta["parking_areas"])
    with f2:
        chosen_month = st.selectbox(
            "Filter month",
            ["All months"] + meta["available_months"],
            format_func=lambda m: m if m == "All months" else pd.Timestamp(2024, int(m), 1).strftime("%B"),
        )
    view = data.copy()
    if chosen_area != "All areas":
        view = view[view["SystemCodeNumber"] == chosen_area]
    if chosen_month != "All months":
        view = view[view["month"] == int(chosen_month)]
    k1, k2, k3 = st.columns(3)
    k1.metric("Filtered records", f"{len(view):,}")
    k2.metric("Mean free spaces", f"{view['Available_Spaces'].mean():,.1f}" if len(view) else "—")
    k3.metric("Mean occupancy", f"{view['Occupancy'].mean():,.1f}" if len(view) else "—")
    if len(view):
        st.dataframe(
            view[["SystemCodeNumber", "Capacity", "Occupancy", "Available_Spaces", "LastUpdated"]].head(500),
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "Download filtered records (CSV)",
            view.to_csv(index=False).encode("utf-8"),
            "parkwise_filtered_data.csv",
            "text/csv",
        )
    else:
        st.info("No records match these filters.")

elif page == "About the project":
    st.markdown('<div class="section-title">Methodology</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - **Models:** Decision Tree Regressor and Random Forest Regressor compared against a historical-area-mean baseline.
        - **Target:** `Available_Spaces = Capacity - Occupancy`.
        - **Features:** Parking area, capacity, weekday, hour, minute, and month.
        - **Split:** Chronological 80/20 split by unique timestamp.
        - **Limitation:** Trained on UCI Parking Birmingham data (Oct–Dec 2016); estimates reflect historical patterns rather than live sensors.
        """
    )
    st.markdown('<div class="section-title">Project team</div>', unsafe_allow_html=True)
    team = pd.DataFrame(
        [
            ["Muhammad Ali", "SP25-BSE-048"],
            ["Shuja", "SP25-BSE-012"],
            ["Ahmad Salaar", "FA24-BSE-025"],
            ["Raja Sudais Mehmood", "SP25-BSE-154"],
        ],
        columns=["Member", "Registration number"],
    )
    st.dataframe(team, hide_index=True, use_container_width=True)
    st.caption("Reference: Stolfi, D. (2017). Parking Birmingham. UCI Machine Learning Repository. https://doi.org/10.24432/C51K5Z")

st.markdown(
    "<div class='footer'>ParkWise · COMSATS University AI Lab Semester Project · Historical pattern estimates (UCI Birmingham 2016 dataset), not live availability.</div>",
    unsafe_allow_html=True,
)
