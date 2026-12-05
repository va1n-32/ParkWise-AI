"""Streamlit dashboard for historical parking availability predictions."""
from pathlib import Path
import json
from datetime import time
import joblib
import pandas as pd
import streamlit as st
from core import ROOT, make_feature_row, clip_predictions

st.set_page_config(page_title='ParkWise | AI Parking Predictor',page_icon='🅿️',layout='wide')
st.markdown('''<style>
.stApp {background-color: #0b1220; color:#e9f2ff;}
[data-testid="stMetric"] {background:#14243a;border:1px solid #2b4562;padding:18px;border-radius:14px;}
h1,h2,h3 {letter-spacing:-.03em;}
.hero {padding:24px 28px;border-radius:18px;background:linear-gradient(125deg,#193b6a,#102039);border:1px solid #34527c;margin-bottom:24px;}
.small {font-size:12px;opacity:.72;}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="hero"><div class="small">ARTIFICIAL INTELLIGENCE LAB • SEMESTER PROJECT</div><h1>🅿️ ParkWise</h1><p>Intelligent Parking Availability Predictor — historical machine learning estimates for Birmingham parking areas.</p></div>',unsafe_allow_html=True)
model_file = ROOT/'models'/'best_model.joblib'
metrics_file = ROOT/'results'/'metrics.json'
if not model_file.exists() or not metrics_file.exists():
    st.error('Model not trained yet. Open a terminal in the project folder and run: python train.py')
    st.stop()
@st.cache_resource
def load_model(): return joblib.load(model_file)
@st.cache_data
def load_metadata(): return json.loads(metrics_file.read_text(encoding='utf-8'))
model=load_model(); meta=load_metadata()
st.caption('Source: UCI Parking Birmingham dataset, Oct–Dec 2016. This is NOT live parking availability.')
left,right=st.columns([1,1.2],gap='large')
with left:
    st.subheader('Plan a parking visit')
    area=st.selectbox('Parking location',meta['parking_areas'])
    names=['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    weekday_name=st.selectbox('Day of the week',names)
    selected_time=st.time_input('Expected arrival time',value=time(10,0),step=1800)
    available_months=meta.get('available_months',[10,11,12])
    month=st.selectbox('Month (historical season)',available_months,format_func=lambda x:pd.Timestamp(2024,x,1).strftime('%B'))
    capacity=meta['capacities'][area]
    st.caption(f'Known dataset capacity for this lot: {capacity} spaces')
    if st.button('Predict available parking',type='primary',use_container_width=True):
        features=make_feature_row(area,capacity,names.index(weekday_name),selected_time.hour,selected_time.minute,month)
        estimate=int(round(float(clip_predictions(model.predict(features),[capacity])[0])))
        st.session_state['prediction']=(area,capacity,weekday_name,selected_time.strftime('%H:%M'),estimate)
with right:
    st.subheader('AI prediction')
    if 'prediction' in st.session_state:
        pa,cap,pday,ptime,free=st.session_state['prediction']
        c1,c2=st.columns(2)
        with c1:st.metric('Estimated free spaces',free)
        with c2:st.metric('Estimated occupied',cap-free)
        if free>0:st.success(f'AVAILABLE — about {free} spaces predicted at {pa} on {pday} at {ptime}.')
        else:st.error(f'FULL — model estimates no free spaces at {pa}.')
        st.progress(min(1,max(0,free/max(1,cap))),text=f'{free/max(1,cap):.0%} capacity predicted free')
    else:
        st.info('Select an area, day and arrival time, then click Predict.')
    st.subheader('Model performance')
    st.caption('Calculated on the chronological held-out test set. Lower MAE and RMSE are better.')
    score=pd.DataFrame([{'Model':k,**v} for k,v in meta['metrics'].items()])
    st.dataframe(score,hide_index=True,use_container_width=True)
    st.caption(f"Selected model: {meta['best_model']} | Train: {meta['train_rows']:,} | Test: {meta['test_rows']:,}")
st.divider()
st.subheader('Dataset insights')
plots=sorted((ROOT/'graphs').glob('*.png'))
for idx in range(0,len(plots),2):
    cols=st.columns(2)
    for j,p in enumerate(plots[idx:idx+2]):
        with cols[j]:st.image(str(p),use_container_width=True)
st.divider()
st.caption('Project team: Muhammad Ali (SP25-BSE-048) • Shuja (SP25-BSE-012) • Ahmad Salaar (FA24-BSE-025) • Raja Sudais Mehmood (SP25-BSE-154)')
st.caption('Educational demonstration. Predictions are estimates based on historical data, not current occupancy.')
