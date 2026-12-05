"""Offline smoke tests using tiny SYNTHETIC data ONLY; never used as final metrics."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from core import load_clean_data, time_split, FEATURES, make_feature_row, clip_predictions
from train import pipeline, scores

def main():
    rng = pd.date_range('2016-10-04 08:00', periods=90, freq='h')
    data=[]
    for d in rng:
        for a,c in [('LOT-A',100),('LOT-B',180)]:
            occupied = round(c*(.4+.2*np.sin(d.hour/24*np.pi)))
            data.append({'SystemCodeNumber':a,'Capacity':c,'Occupancy':occupied,'LastUpdated':d})
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'synthetic_test_only.csv'
        pd.DataFrame(data).to_csv(path,index=False)
        df=load_clean_data(path)
        train,test=time_split(df)
        assert len(df)==180
        assert train['LastUpdated'].max()<test['LastUpdated'].min()
        model=pipeline(DecisionTreeRegressor(random_state=42))
        model.fit(train[FEATURES],train['Available_Spaces'])
        prediction=clip_predictions(model.predict(test[FEATURES]),test['Capacity'])
        assert np.all(prediction>=0)
        assert np.all(prediction<=test['Capacity'])
        assert scores(test['Available_Spaces'],prediction)['MAE']>=0
        assert list(make_feature_row('LOT-A',100,0,8,0,10).columns)==FEATURES
    print('PASS: data cleaning, chronological split, encoding, training, scoring and bounds.')
    print('Synthetic smoke-test values are not project results.')
if __name__=='__main__':main()
