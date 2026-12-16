"""Streamlit dashboard for historical parking availability predictions."""
import json
from datetime import time
import joblib
import pandas as pd
import streamlit as st
from core import ROOT, make_feature_row, clip_predictions

st.set_page_config(page_title='ParkWise — Parking Availability', layout='wide')

st.markdown('''<style>
.block-container {
    max-width: 1080px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}
.page-header {
    padding-bottom: 1.5rem;
    margin-bottom: 1.75rem;
    border-bottom: 1px solid #e4e4e7;
}
.eyebrow {
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #71717a;
    margin-bottom: 0.35rem;
}
.page-title {
    font-size: 2rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #18181b;
    margin: 0;
    line-height: 1.15;
}
.page-subtitle {
    font-size: 0.95rem;
    color: #52525b;
    margin: 0.4rem 0 0 0;
}
.section-label {
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #18181b;
    margin: 0 0 0.75rem 0;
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
    font-size: 1.75rem;
    font-weight: 600;
    color: #18181b;
    font-variant-numeric: tabular-nums;
}
[data-testid="stForm"], .card {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 10px;
    padding: 18px;
}
div.stButton > button[kind="primary"] {
    border-radius: 8px;
    font-weight: 500;
    padding: 0.55rem 1rem;
    border: 1px solid #18181b;
}
[data-testid="stImage"] img {
    border: 1px solid #e4e4e7;
    border-radius: 10px;
    background: #ffffff;
}
.muted {
    font-size: 0.8rem;
    color: #71717a;
}
.status-row {
    font-size: 0.9rem;
    color: #18181b;
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 8px;
    padding: 10px 14px;
    margin: 0.75rem 0;
}
.status-dot-ok {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #16a34a;
    margin-right: 8px;
    vertical-align: middle;
}
.status-dot-full {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #dc2626;
    margin-right: 8px;
    vertical-align: middle;
}
hr {
    border-color: #e4e4e7 !important;
    margin: 2rem 0 1.5rem 0 !important;
}
</style>''', unsafe_allow_html=True)

st.markdown('''
<div class="page-header">
    <div class="eyebrow">AI Lab &middot; Semester Project</div>
    <h1 class="page-title">ParkWise</h1>
    <p class="page-subtitle">Historical parking availability estimates for Birmingham lots, trained on the UCI Parking Birmingham dataset (Oct–Dec 2016).</p>
</div>
''', unsafe_allow_html=True)

model_file = ROOT / 'models' / 'best_model.joblib'
metrics_file = ROOT / 'results' / 'metrics.json'
if not model_file.exists() or not metrics_file.exists():
    st.error('Model not trained yet. Run `python train.py` in the project folder.')
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(model_file)


@st.cache_data
def load_metadata():
    return json.loads(metrics_file.read_text(encoding='utf-8'))


model = load_model()
meta = load_metadata()

left, right = st.columns([1, 1.25], gap='large')

with left:
    st.markdown('<div class="section-label">Estimate availability</div>', unsafe_allow_html=True)
    area = st.selectbox('Parking location', meta['parking_areas'])
    names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    weekday_name = st.selectbox('Day of week', names)
    selected_time = st.time_input('Arrival time', value=time(10, 0), step=1800)
    available_months = meta.get('available_months', [10, 11, 12])
    month = st.selectbox(
        'Month',
        available_months,
        format_func=lambda x: pd.Timestamp(2024, x, 1).strftime('%B'),
    )
    capacity = meta['capacities'][area]
    st.markdown(f'<p class="muted">Dataset capacity: {capacity:,} spaces</p>', unsafe_allow_html=True)

    if st.button('Predict availability', type='primary', use_container_width=True):
        features = make_feature_row(
            area, capacity, names.index(weekday_name), selected_time.hour, selected_time.minute, month
        )
        estimate = int(round(float(clip_predictions(model.predict(features), [capacity])[0])))
        st.session_state['prediction'] = (area, capacity, weekday_name, selected_time.strftime('%H:%M'), estimate)

with right:
    st.markdown('<div class="section-label">Prediction</div>', unsafe_allow_html=True)
    if 'prediction' in st.session_state:
        pa, cap, pday, ptime, free = st.session_state['prediction']
        c1, c2 = st.columns(2)
        with c1:
            st.metric('Free spaces', f'{free:,}')
        with c2:
            st.metric('Occupied spaces', f'{cap - free:,}')

        ratio = min(1.0, max(0.0, free / max(1, cap)))
        if free > 0:
            st.markdown(
                f'<div class="status-row"><span class="status-dot-ok"></span>'
                f'About <strong>{free:,}</strong> spaces expected at {pa} on {pday} at {ptime}.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="status-row"><span class="status-dot-full"></span>'
                f'Lot expected to be full at {pa} on {pday} at {ptime}.</div>',
                unsafe_allow_html=True,
            )
        st.progress(ratio, text=f'{ratio:.0%} of capacity predicted free')
    else:
        st.markdown(
            '<div class="status-row muted">Choose a location, day, and arrival time to generate an estimate.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height: 1.25rem;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Model comparison</div>', unsafe_allow_html=True)
    score = pd.DataFrame([{'Model': k, **v} for k, v in meta['metrics'].items()])
    st.dataframe(score, hide_index=True, use_container_width=True)
    st.markdown(
        f'<p class="muted">Selected: {meta["best_model"]} &middot; '
        f'Train: {meta["train_rows"]:,} rows &middot; Test: {meta["test_rows"]:,} rows (chronological split; lower MAE/RMSE is better)</p>',
        unsafe_allow_html=True,
    )

st.divider()
st.markdown('<div class="section-label">Dataset insights</div>', unsafe_allow_html=True)
plots = sorted((ROOT / 'graphs').glob('*.png'))
for idx in range(0, len(plots), 2):
    cols = st.columns(2, gap='medium')
    for j, p in enumerate(plots[idx:idx + 2]):
        with cols[j]:
            st.image(str(p), use_container_width=True)

st.divider()
st.markdown(
    '<p class="muted">'
    'Muhammad Ali (SP25-BSE-048) &middot; Shuja (SP25-BSE-012) &middot; '
    'Ahmad Salaar (FA24-BSE-025) &middot; Raja Sudais Mehmood (SP25-BSE-154)<br>'
    'Educational demonstration based on historical 2016 data — not live parking availability.'
    '</p>',
    unsafe_allow_html=True,
)
