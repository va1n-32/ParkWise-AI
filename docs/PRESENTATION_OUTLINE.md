# 8-slide presentation outline

1. **Title:** Intelligent Parking Availability Predictor Using Machine Learning. Team: Muhammad Ali, Shuja, Ahmad Salaar, Raja Sudais Mehmood and registration numbers (see README).
2. **Problem:** Drivers waste time looking for spaces. Goal: predict estimated free spaces from historical patterns, not provide live updates.
3. **Dataset:** UCI Parking Birmingham; 35,717 raw records, original four columns, October–December 2016. Target = Capacity − Occupancy.
4. **Preprocessing:** Remove invalid rows; derive weekday/month/hour/minute; one-hot encode parking ID; chronological split by timestamp.
5. **Models:** Decision Tree vs Random Forest regression; historical per-parking-area mean baseline.
6. **Evaluation:** Insert actual metrics comparison table from `results/comparison.csv` after running `python train.py`. Explain MAE, RMSE, R² and selected model.
7. **Demo:** Streamlit screenshot, user selects parking lot, day, arrival time and month, prediction count and Available/Full status.
8. **Limitations and closing:** 2016 historical data, daytime coverage, not real time. Future: live sensors, weather/event data.

**Presentation rule:** Don't quote a measured model accuracy until the actual dataset has been processed.
