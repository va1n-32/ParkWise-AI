"""Train, evaluate and save both models using the REAL Birmingham dataset."""
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from core import ROOT, FEATURES, load_clean_data, time_split, clip_predictions


def pipeline(model):
    transformer = ColumnTransformer([
        ('parking_area', OneHotEncoder(handle_unknown='ignore'), ['SystemCodeNumber']),
        ('numeric', 'passthrough', [x for x in FEATURES if x != 'SystemCodeNumber'])
    ])
    return Pipeline([('features', transformer), ('model', model)])


def scores(y, pred):
    return {'MAE': round(float(mean_absolute_error(y, pred)), 3),
            'RMSE': round(float(np.sqrt(mean_squared_error(y, pred))), 3),
            'R2': round(float(r2_score(y, pred)), 4)}


def charts(df, test, predictions, chosen):
    path = ROOT / 'graphs'; path.mkdir(exist_ok=True)
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(9,4))
    df.groupby('hour')['Available_Spaces'].mean().plot(kind='bar', ax=ax, color='#2865b6')
    ax.set(title='Mean available spaces by hour', xlabel='Hour of day', ylabel='Available spaces')
    fig.tight_layout(); fig.savefig(path/'01_hourly_pattern.png', dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,4))
    df.groupby('weekday')['Available_Spaces'].mean().reindex(range(7)).plot(kind='bar', ax=ax, color='#159a99')
    ax.set(title='Mean available spaces by weekday', xlabel='Monday (0) to Sunday (6)', ylabel='Available spaces')
    fig.tight_layout(); fig.savefig(path/'02_weekday_pattern.png', dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,4))
    df.groupby('SystemCodeNumber')['Available_Spaces'].mean().sort_values().plot(kind='bar', ax=ax, color='#64748b')
    ax.set(title='Mean available spaces by parking area', xlabel='Parking area', ylabel='Available spaces')
    fig.tight_layout(); fig.savefig(path/'03_parking_areas.png', dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,6))
    actual = test['Available_Spaces'].to_numpy()
    ax.scatter(actual, predictions, s=7, alpha=.25, color='#2865b6')
    lim=max(1, float(np.max([actual.max(), predictions.max()])))
    ax.plot([0,lim],[0,lim],color='#dd6b20',linestyle='--')
    ax.set(xlabel='Actual available spaces', ylabel='Predicted available spaces',title=f'Actual vs predicted ({chosen})')
    fig.tight_layout(); fig.savefig(path/'04_actual_vs_predicted.png', dpi=140); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11,4))
    n = min(120, len(test)); ax.plot(np.arange(n), actual[:n],label='Actual',lw=1.4)
    ax.plot(np.arange(n), predictions[:n],label='Predicted',lw=1.2)
    ax.set(title='First 120 chronological test observations',xlabel='Observation',ylabel='Available spaces')
    ax.legend(); fig.tight_layout(); fig.savefig(path/'05_prediction_series.png', dpi=140); plt.close(fig)


def main():
    (ROOT/'models').mkdir(exist_ok=True); (ROOT/'results').mkdir(exist_ok=True)
    print('Loading real UCI Parking Birmingham data...')
    df = load_clean_data()
    train, test = time_split(df)
    xtrain, ytrain = train[FEATURES], train['Available_Spaces']
    xtest, ytest = test[FEATURES], test['Available_Spaces']
    # Baseline: per-area training historical mean, falling back to global training mean.
    area_means = train.groupby('SystemCodeNumber')['Available_Spaces'].mean()
    baseline = test['SystemCodeNumber'].map(area_means).fillna(ytrain.mean()).to_numpy()
    baseline = clip_predictions(baseline, test['Capacity'])
    metrics = {'Historical area mean (baseline)': scores(ytest, baseline)}
    models = {
        'Decision Tree': DecisionTreeRegressor(max_depth=12, min_samples_leaf=8, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=120, max_depth=16, min_samples_leaf=3,
                                                random_state=42, n_jobs=-1)
    }
    preds = {}; fitted = {}
    for name, algorithm in models.items():
        print('Training:', name)
        trained = pipeline(algorithm); trained.fit(xtrain, ytrain)
        pred = clip_predictions(trained.predict(xtest), test['Capacity'])
        metrics[name] = scores(ytest, pred)
        fitted[name] = trained; preds[name] = pred
    best = min(models, key=lambda m: metrics[m]['MAE'])
    joblib.dump(fitted[best], ROOT/'models'/'best_model.joblib')
    metadata = {
        'best_model': best, 'records_after_cleaning': len(df), 'train_rows': len(train), 'test_rows': len(test),
        'train_last_date': str(train['LastUpdated'].max()), 'test_first_date':str(test['LastUpdated'].min()),
        'metrics':metrics, 'parking_areas':sorted(df['SystemCodeNumber'].astype(str).unique().tolist()),
        'capacities': {str(k):int(v) for k,v in df.groupby('SystemCodeNumber')['Capacity'].median().items()},
        'available_months':sorted(int(v) for v in df['month'].unique()),
        'time_range': [str(df['LastUpdated'].min()),str(df['LastUpdated'].max())],
        'data_source':'UCI Parking Birmingham (Stolfi, 2017)',
        'limitations':'Historical estimates only; no real-time sensor information.'
    }
    (ROOT/'results'/'metrics.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    df.to_csv(ROOT/'data'/'cleaned_dataset.csv',index=False)
    pd.DataFrame([{'Model':k,**v} for k,v in metrics.items()]).to_csv(ROOT/'results'/'comparison.csv',index=False)
    charts(df,test,preds[best],best)
    print('\nMODEL RESULTS (real chronological test data)')
    print(pd.read_csv(ROOT/'results'/'comparison.csv').to_string(index=False))
    print('\nSelected:',best)
    print('Saved models/best_model.joblib, graphs/, and results/.')

if __name__=='__main__':
    main()
