"""ParkWise AI — historical parking availability prediction dashboard."""
from __future__ import annotations

import json
from datetime import date, datetime, time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from core import ROOT, make_feature_row, clip_predictions

st.set_page_config(
    page_title="ParkWise AI | Smart Parking Insights",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Visual system ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fb; }
    [data-testid="stHeader"] { background: rgba(245,247,251,.88); }
    .block-container { max-width: 1440px; padding-top: 1.7rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #101a2b; }
    [data-testid="stSidebar"] * { color: #edf3ff !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #b8c5d8 !important; }
    .hero { background: linear-gradient(120deg,#101a2b 0%,#17365d 58%,#176b78 100%); padding: 30px 34px; border-radius: 22px; color: white; margin-bottom: 22px; box-shadow: 0 14px 35px rgba(16,26,43,.12); }
    .hero-kicker { text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; font-weight: 700; color: #9edce2; }
    .hero h1 { font-family: 'Space Grotesk',sans-serif; color: white; font-size: 2.55rem; line-height: 1.1; margin: 8px 0; }
    .hero p { color: #d5e2f1; margin: 0; font-size: 1rem; max-width: 760px; }
    .section-title { font-family: 'Space Grotesk',sans-serif; color: #14243a; font-size: 1.22rem; font-weight: 700; margin: 5px 0 12px; }
    .subtle { color: #718096; font-size: .84rem; }
    [data-testid="stMetric"] { background: white; border: 1px solid #e5eaf2; padding: 17px 19px; border-radius: 15px; box-shadow: 0 5px 18px rgba(30,50,80,.035); }
    [data-testid="stMetricLabel"] { color: #64748b; }
    [data-testid="stMetricValue"] { color: #14243a; font-family: 'Space Grotesk',sans-serif; }
    [data-testid="stForm"], [data-testid="stExpander"] { background: white; border: 1px solid #e5eaf2; border-radius: 15px; }
    .stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 700; min-height: 2.7rem; }
    .stButton > button[kind="primary"] { background: #087e8b; border-color: #087e8b; }
    .result-card { background: white; border: 1px solid #e5eaf2; border-radius: 18px; padding: 22px; min-height: 155px; }
    .result-number { font-family: 'Space Grotesk',sans-serif; color: #10243c; font-size: 2.5rem; font-weight: 700; line-height: 1.1; }
    .result-label { color: #64748b; font-size: .84rem; margin-top: 7px; }
    .status { border-radius: 12px; padding: 12px 15px; font-weight: 600; margin: 12px 0; }
    .status-good { color: #087443; background: #e8f7ef; border: 1px solid #bce8ce; }
    .status-mid { color: #93620a; background: #fff6df; border: 1px solid #f3df9d; }
    .status-low { color: #a33333; background: #fff0f0; border: 1px solid #f2caca; }
    .footer { border-top: 1px solid #e2e8f0; margin-top: 28px; padding-top: 15px; color: #718096; font-size: .78rem; }
    div[data-testid="stDataFrame"] { border: 1px solid #e5eaf2; border-radius: 12px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_FILE = ROOT / "models" / "best_model.joblib"
METRICS_FILE = ROOT / "results" / "metrics.json"
DATA_FILE = ROOT / "data" / "cleaned_dataset.csv"


@st.cache_resource(show_spinner="Loading the trained prediction model…")
def get_model():
    return joblib.load(MODEL_FILE)


@st.cache_data(show_spinner="Loading parking data…")
def get_metadata():
    return json.loads(METRICS_FILE.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Preparing dataset insights…")
def get_data():
    return pd.read_csv(DATA_FILE, parse_dates=["LastUpdated"])


if not MODEL_FILE.exists() or not METRICS_FILE.exists() or not DATA_FILE.exists():
    st.error("Project files are incomplete. Please run `python train.py` from the project folder first.")
    st.code("python train.py\npython -m streamlit run app.py", language="powershell")
    st.stop()

try:
    model = get_model()
    meta = get_metadata()
    data = get_data()
except Exception as exc:
    st.error("The saved model or project data could not be loaded.")
    st.exception(exc)
    st.info("Run `python train.py` again using the Python environment described in requirements.txt.")
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🅿️ ParkWise AI")
    st.caption("INTELLIGENT PARKING ANALYTICS")
    st.divider()
    st.markdown("**Project navigation**")
    page = st.radio(
        "Open section",
        ["Overview", "Predict availability", "Model performance", "Explore dataset", "About the project"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Model currently selected**")
    st.markdown(f"### {meta['best_model']}")
    st.caption("Trained on historical UCI Parking Birmingham observations.")
    st.divider()
    st.caption("COMSATS University · AI Lab Semester Project")

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Artificial Intelligence · Machine Learning</div>
      <h1>ParkWise AI</h1>
      <p>Understand parking patterns and estimate how many spaces may be available before you arrive.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

metrics = meta["metrics"]
best_scores = metrics[meta["best_model"]]

if page == "Overview":
    st.markdown('<div class="section-title">Parking intelligence at a glance</div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Usable observations", f"{meta['records_after_cleaning']:,}")
    b.metric("Parking areas", len(meta["parking_areas"]))
    c.metric("Best model MAE", f"{best_scores['MAE']:.1f} spaces")
    d.metric("Model R²", f"{best_scores['R2']:.4f}")

    st.markdown(" ")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown('<div class="section-title">Average available spaces by hour</div>', unsafe_allow_html=True)
        hourly = data.groupby("hour", as_index=False)["Available_Spaces"].mean().set_index("hour")
        st.bar_chart(hourly, height=300, color="#087e8b")
        st.caption("Average vacancy across all parking areas and available historical observations.")
    with right:
        st.markdown('<div class="section-title">Availability by day</div>', unsafe_allow_html=True)
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        weekday = data.groupby("weekday")["Available_Spaces"].mean().reindex(range(7))
        weekday.index = day_names
        st.bar_chart(weekday, height=300, color="#4776b8")
        st.caption("A descriptive view of historical weekday patterns.")

    st.markdown('<div class="section-title">Project snapshot</div>', unsafe_allow_html=True)
    x, y, z = st.columns(3)
    x.info("**Input features**\n\nParking area, capacity, weekday, hour, minute and month.")
    y.info("**Prediction target**\n\nEstimated free spaces, calculated as capacity minus occupancy.")
    z.info("**AI approach**\n\nSupervised regression using Decision Tree and Random Forest.")

elif page == "Predict availability":
    st.markdown('<div class="section-title">Plan your parking time</div>', unsafe_allow_html=True)
    st.markdown("Choose a parking area and a date/time within the dataset's historical period.")

    min_date = pd.Timestamp(meta["time_range"][0]).date()
    max_date = pd.Timestamp(meta["time_range"][1]).date()

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            area = st.selectbox("Parking area", meta["parking_areas"])
            chosen_date = st.date_input(
                "Arrival date",
                value=date(2016, 11, 15),
                min_value=min_date,
                max_value=max_date
            )

        with col2:
            chosen_time = st.time_input(
                "Arrival time",
                value=time(10, 0),
                step=900
            )

        if not (time(7, 45) <= chosen_time <= time(16, 30)):
            st.error("Please select a time between 07:45 AM and 04:30 PM.")
            st.stop()

        capacity = int(meta["capacities"][area])
        st.metric("Recorded parking capacity", f"{capacity:,} spaces")


        submitted = st.form_submit_button(
            "Estimate available spaces",
            type="primary",
            use_container_width=True
        )

    if submitted:
        row = make_feature_row(
            area, capacity, chosen_date.weekday(), chosen_time.hour, chosen_time.minute, chosen_date.month
        )
        estimate = int(round(float(clip_predictions(model.predict(row), [capacity])[0])))
        occupied = max(0, capacity - estimate)
        free_ratio = estimate / capacity if capacity else 0
        st.session_state["last_prediction"] = {
            "area": area, "date": chosen_date.isoformat(), "time": chosen_time.strftime("%H:%M"),
            "capacity": capacity, "free": estimate, "occupied": occupied, "ratio": free_ratio,
            "model": meta["best_model"],
        }
        history = st.session_state.setdefault("prediction_history", [])
        history.insert(0, st.session_state["last_prediction"].copy())
        st.session_state["prediction_history"] = history[:20]

    result = st.session_state.get("last_prediction")
    if result:
        st.markdown("### Prediction result")
        r1, r2, r3 = st.columns(3)
        r1.metric("Estimated free spaces", f"{result['free']:,}")
        r2.metric("Estimated occupied", f"{result['occupied']:,}")
        r3.metric("Free capacity", f"{result['ratio']:.1%}")
        if result["ratio"] <= 0.05:
            st.markdown('<div class="status status-low">● Very limited availability — the model estimates the parking area may be nearly full.</div>', unsafe_allow_html=True)
        elif result["ratio"] <= 0.25:
            st.markdown('<div class="status status-mid">● Limited availability — some spaces may be available.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status status-good">● Availability expected — the model estimates a reasonable number of free spaces.</div>', unsafe_allow_html=True)
        st.progress(float(result["ratio"]), text="Estimated percentage of parking capacity available")
        st.caption(f"{result['area']} · {result['date']} at {result['time']} · {result['model']}")
        st.warning("This is a historical-pattern estimate, not live parking availability. The dataset contains Birmingham observations from October–December 2016, mainly during daytime hours.")
    else:
        st.info("Your prediction will appear here after you submit the form.")

    history = st.session_state.get("prediction_history", [])
    if history:
        st.markdown("### Recent predictions in this session")
        hist = pd.DataFrame(history)
        st.dataframe(hist[["area", "date", "time", "capacity", "free", "occupied"]], hide_index=True, use_container_width=True)
        st.download_button("Download prediction history (CSV)", hist.to_csv(index=False).encode("utf-8"), "parkwise_prediction_history.csv", "text/csv")

elif page == "Model performance":
    st.markdown('<div class="section-title">Compare machine learning models</div>', unsafe_allow_html=True)
    st.caption("All scores below come from the saved chronological test evaluation. Lower MAE/RMSE is better; higher R² is better.")
    score_df = pd.DataFrame([{"Model": name, **vals} for name, vals in metrics.items()])
    st.dataframe(score_df, hide_index=True, use_container_width=True)
    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.markdown("**Mean absolute error (MAE)**")
        st.bar_chart(score_df.set_index("Model")[["MAE"]], color="#087e8b")
    with chart_right:
        st.markdown("**Root mean squared error (RMSE)**")
        st.bar_chart(score_df.set_index("Model")[["RMSE"]], color="#4776b8")
    st.markdown("### What do these metrics mean?")
    st.markdown("- **MAE:** average absolute prediction error in number of spaces.\n- **RMSE:** penalizes larger prediction errors more strongly.\n- **R²:** proportion of target variation explained by the model; closer to 1 is generally better.")
    st.success(f"Selected model: {meta['best_model']} (lowest MAE among the two trained regressors).")
    st.warning("The test set was used to compare and select the best model, so these reported test scores are useful for this course project but are not an untouched final deployment estimate.")

elif page == "Explore dataset":
    st.markdown('<div class="section-title">Explore the Birmingham parking dataset</div>', unsafe_allow_html=True)
    st.caption(f"Historical observations from {meta['time_range'][0]} to {meta['time_range'][1]}.")
    f1, f2 = st.columns(2)
    with f1:
        chosen_area = st.selectbox("Filter parking area", ["All areas"] + meta["parking_areas"])
    with f2:
        chosen_month = st.selectbox("Filter month", ["All months"] + meta["available_months"], format_func=lambda m: m if m == "All months" else pd.Timestamp(2024, int(m), 1).strftime("%B"))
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
        st.markdown("**Records preview**")
        st.dataframe(view[["SystemCodeNumber", "Capacity", "Occupancy", "Available_Spaces", "LastUpdated"]].head(500), hide_index=True, use_container_width=True)
        st.download_button("Download filtered records (CSV)", view.to_csv(index=False).encode("utf-8"), "parkwise_filtered_data.csv", "text/csv")
    else:
        st.info("No records match these filters.")

elif page == "About the project":
    st.markdown('<div class="section-title">Project overview and methodology</div>', unsafe_allow_html=True)
    st.markdown("""
    **Problem:** Drivers can waste time and fuel searching for a free parking space. ParkWise AI studies historical occupancy patterns to estimate parking availability for a selected area and time.

    **AI technique:** Supervised machine learning regression. The project trains a Decision Tree Regressor and a Random Forest Regressor, then compares them with a historical-area-mean baseline.

    **Target variable:** `Available_Spaces = Capacity - Occupancy`.

    **Feature set:** Parking-area identifier, capacity, weekday, hour, minute and month. Occupancy is not passed to the prediction model because it is used to calculate the target.

    **Evaluation:** Records are ordered by timestamp. The first 80% of unique timestamps are used for training and the later 20% for testing, preventing records from the same timestamp crossing the split.

    **Important limitation:** The dataset is from Birmingham, UK, in 2016. The application does not connect to parking sensors or a live parking API. It provides historical estimates only.
    """)
    st.markdown("### Project team")
    team = pd.DataFrame([
        ["Muhammad Ali", "SP25-BSE-048"], ["Shuja", "SP25-BSE-012"],
        ["Ahmad Salaar", "FA24-BSE-025"], ["Raja Sudais Mehmood", "SP25-BSE-154"],
    ], columns=["Member", "Registration number"])
    st.dataframe(team, hide_index=True, use_container_width=True)
    st.markdown("### Dataset reference")
    st.markdown("Stolfi, D. (2017). *Parking Birmingham*. UCI Machine Learning Repository. [https://doi.org/10.24432/C51K5Z](https://doi.org/10.24432/C51K5Z)")

st.markdown(
    "<div class='footer'>ParkWise AI · COMSATS University AI Lab Semester Project · Historical estimates only — not live parking information.</div>",
    unsafe_allow_html=True,
)
