# Intelligent Parking Availability Predictor Using Machine Learning

**AI Lab — Semester Project**

**Members:** Muhammad Ali (SP25-BSE-048); Shuja (SP25-BSE-012); Ahmad Salaar (FA24-BSE-025); Raja Sudais Mehmood (SP25-BSE-154)

## Abstract
Finding parking during busy periods is difficult. This project investigates whether historical car park occupancy records can estimate the number of available parking spaces for a selected parking location and arrival time. Using UCI's Parking Birmingham data, we engineer calendar and capacity predictors and compare supervised regression methods. Our implementation includes an interactive Streamlit demonstration and reports model accuracy on chronologically held-out observations. It is not a real-time parking monitoring application.

## 1. Introduction
Describe the time and fuel costs of searching for parking, and why a historical predictor can support planning. Explain that predictions are only historical estimates.

## 2. Dataset and problem statement
Source: UCI Parking Birmingham by Daniel Stolfi, 2017. The original file contains 35,717 observations with `SystemCodeNumber`, `Capacity`, `Occupancy`, and `LastUpdated`. Derive `Available_Spaces = Capacity - Occupancy`. Describe the observed historical dates and limited daytime collection coverage.

## 3. Data preparation and feature engineering
Explain parsing dates, removing incomplete/invalid observations, excluding `Occupancy` from model inputs, extracting weekday/month/hour/minute, and one-hot encoding car park names. Include exact rows remaining from `results/metrics.json`.

## 4. Methodology
The first 80% of unique time points train models, and the last 20% test them. Train a Decision Tree Regressor and Random Forest Regressor. Compare to an area-specific historical-average baseline. MAE gives average parking-count error; RMSE emphasizes large errors; R² compares fit against a constant predictor. Note that model selection on the test period is a simplification for this lab and not ideal for deployment.

## 5. Experimental results
**After `python train.py` runs on the real dataset**, paste the real values from `results/comparison.csv` and record the selected model from `results/metrics.json`. Do not fill in guessed scores. Insert `graphs/01_hourly_pattern.png`, `02_weekday_pattern.png`, `03_parking_areas.png`, `04_actual_vs_predicted.png`, and `05_prediction_series.png`. Discuss strengths and failures visible in results.

## 6. Streamlit user interface
The dashboard accepts lot ID, day, arrival time, and month; capacity comes from dataset. The selected trained pipeline predicts vacant spaces; output is clamped to 0–capacity and reports Available (positive prediction) or Full (zero prediction).

## 7. Limitations and future work
Data is old and measured largely in daytime, predictions are not current live readings. Future improvements: real-time sensors, weather/events, richer time-series feature engineering, and validation on new cities.

## 8. Conclusion
Conclude *after reviewing measured metrics*, explaining whether models beat the baseline and what limitations remain.

## References
Stolfi, D. (2017). Parking Birmingham [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51K5Z
