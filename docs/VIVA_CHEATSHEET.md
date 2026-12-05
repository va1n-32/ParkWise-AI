# Viva cheat sheet — 15 common questions

**1. What is the project?** A model predicting the estimated number of vacant spaces in Birmingham parking lots based on historical observations.

**2. Which dataset?** UCI Parking Birmingham, 35,717 raw observations, four original columns, dated October–December 2016.

**3. Inputs?** Parking area ID, capacity, weekday, hour, minute, and month.

**4. Target?** `Available_Spaces = Capacity - Occupancy`.

**5. Why regression?** The target is a numeric count, not a category.

**6. Why Decision Tree?** It learns interpretable conditional splits and nonlinear relationships.

**7. Why Random Forest?** It combines many trees and often reduces variance.

**8. What is training vs testing?** We fit on earlier 80% of unique timestamps and evaluate on later 20%.

**9. Why chronological split?** Random splits could leak neighboring observations in a time series.

**10. What is MAE?** Average absolute error measured in parking spaces; lower is better.

**11. What is RMSE?** Square root of mean squared error; strongly penalizes large mistakes.

**12. What is R²?** Measure of fit compared to predicting a constant mean; can be negative.

**13. What is the baseline?** For each lot, predict its average vacancy from training records; fallback to overall train mean.

**14. Is this live parking data?** No. It predicts patterns learned from 2016, not sensor readings today.

**15. What are weaknesses?** Old dataset, day-hour coverage limits, and no holiday, weather, events or live sensors.

**Demo:** Run `python train.py`, show actual metrics CSV, start `python -m streamlit run app.py`, change parking area/time/day, predict, show charts.
