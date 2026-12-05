"""Shared data preparation and feature engineering for parking prediction."""
from pathlib import Path
import io
import zipfile
import urllib.request
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'data' / 'dataset.csv'
URLS = [
    'https://archive.ics.uci.edu/static/public/482/parking+birmingham.zip',
    'https://archive.ics.uci.edu/ml/machine-learning-databases/00482/dataset.zip',
]
COLS = ['SystemCodeNumber', 'Capacity', 'Occupancy', 'LastUpdated']
FEATURES = ['SystemCodeNumber', 'Capacity', 'weekday', 'hour', 'minute', 'month']


def download_dataset():
    """Download UCI's actual ZIP; no fabricated training data."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DATA_PATH.exists():
        return DATA_PATH
    errors = []
    for url in URLS:
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 ParkingPredictorStudent/1.0'})
            with urllib.request.urlopen(request, timeout=35) as response:
                payload = response.read()
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                matches = [n for n in archive.namelist() if n.lower().endswith('.csv')]
                if not matches:
                    raise ValueError('No CSV found in the downloaded ZIP')
                DATA_PATH.write_bytes(archive.read(matches[0]))
            return DATA_PATH
        except Exception as exc:
            errors.append(f'{url}: {exc}')
    raise RuntimeError('Could not download UCI dataset. Download dataset.zip manually from '
                       'https://archive.ics.uci.edu/dataset/482/parking+birmingham, extract dataset.csv '
                       f'into {DATA_PATH}. Details: ' + ' / '.join(errors))


def load_clean_data(path=None):
    source = Path(path) if path else download_dataset()
    df = pd.read_csv(source)
    df.columns = df.columns.str.strip()
    missing = set(COLS) - set(df.columns)
    if missing:
        raise ValueError(f'Dataset missing columns: {sorted(missing)}; found {list(df.columns)}')
    df = df[COLS].copy()
    df['SystemCodeNumber'] = df['SystemCodeNumber'].astype('string').str.strip()
    for col in ('Capacity', 'Occupancy'):
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df['LastUpdated'] = pd.to_datetime(df['LastUpdated'], errors='coerce', dayfirst=False)
    df = df.dropna(subset=COLS)
    df = df[(df['Capacity'] > 0) & (df['Occupancy'] >= 0) & (df['Occupancy'] <= df['Capacity'])]
    df = df.drop_duplicates(subset=['SystemCodeNumber', 'LastUpdated'], keep='last')
    df['Available_Spaces'] = df['Capacity'] - df['Occupancy']
    df['weekday'] = df['LastUpdated'].dt.dayofweek
    df['hour'] = df['LastUpdated'].dt.hour
    df['minute'] = df['LastUpdated'].dt.minute
    df['month'] = df['LastUpdated'].dt.month
    df = df.sort_values(['LastUpdated', 'SystemCodeNumber']).reset_index(drop=True)
    if len(df) < 20:
        raise ValueError('Too few usable observations after cleaning.')
    return df


def time_split(df, train_ratio=.8):
    """Split by unique timestamp so equal-time rows never cross boundary."""
    stamps = df['LastUpdated'].drop_duplicates().sort_values().to_numpy()
    if len(stamps) < 3:
        raise ValueError('At least three different timestamps needed.')
    boundary_idx = min(max(int(len(stamps) * train_ratio), 1), len(stamps)-1)
    boundary = stamps[boundary_idx]
    train = df[df['LastUpdated'] < boundary].copy()
    test = df[df['LastUpdated'] >= boundary].copy()
    assert train['LastUpdated'].max() < test['LastUpdated'].min()
    return train, test


def make_feature_row(area, capacity, weekday, hour, minute, month):
    return pd.DataFrame([{'SystemCodeNumber': str(area), 'Capacity': float(capacity),
                          'weekday': int(weekday), 'hour': int(hour),
                          'minute': int(minute), 'month': int(month)}], columns=FEATURES)


def clip_predictions(values, capacities):
    return np.minimum(np.maximum(np.asarray(values, dtype=float), 0), np.asarray(capacities, dtype=float))
