# LightGBM Model Results

## Model

LightGBM regression was used to predict systolic blood pressure (SBP) and diastolic blood pressure (DBP). Separate LightGBM models were trained for SBP and DBP.

## Data and Preprocessing

- Dataset: `Part_1.mat` only
- Sampling rate: 125 Hz
- Window size: 5 seconds (625 samples)
- 130,869 valid windows
- 2,992 recordings contributed valid windows
- PPG and ECG signals were cleaned using NeuroKit2 and normalized before feature extraction
- SBP = median of ABP peaks in each window
- DBP = median of ABP valleys in each window
- Windows were removed if SBP was outside 60–220 mmHg, DBP was outside 30–130 mmHg, or SBP − DBP was less than 10 mmHg

## Features

The model used 12 statistical features:

- PPG: mean, standard deviation, minimum, maximum, median, and range
- ECG: mean, standard deviation, minimum, maximum, median, and range

The most important SBP features for LightGBM were ECG median, ECG minimum, ECG maximum, and ECG range.

## Train/Test Split

`GroupShuffleSplit` was used with:

- 80% training recordings
- 20% testing recordings
- `random_state = 42`
- Split by recording rather than individual windows
- 0 recordings overlapped between the training and testing sets

This produced:

- 103,469 training windows
- 27,400 testing windows

## Model Settings

- `n_estimators = 200`
- `learning_rate = 0.05`
- `num_leaves = 31`
- `random_state = 42`

## Results

### SBP

- MAE: **13.38 mmHg**
- RMSE: **17.33 mmHg**
- R²: **0.392**

### DBP

- MAE: **6.83 mmHg**
- RMSE: **9.13 mmHg**
- R²: **0.302**

## Plot Findings

The predicted-vs-actual plots show that the model follows the overall blood pressure trend but tends to predict values closer to the average. This causes lower blood pressures to often be overpredicted and higher blood pressures to be underpredicted.

The Bland-Altman plots showed an average bias of **+1.89 mmHg for SBP** and **+0.25 mmHg for DBP**, indicating relatively little overall systematic bias. However, individual prediction errors still had a wide spread.

SBP MAE by blood pressure range was approximately:

- Low: **32.30 mmHg**
- Normal: **15.28 mmHg**
- Elevated: **8.79 mmHg**
- Stage 1: **7.22 mmHg**
- Stage 2: **15.05 mmHg**

The model performed best around the Elevated and Stage 1 ranges and had greater error at the lowest and highest blood pressure ranges.

## Key Takeaways

LightGBM provided a useful tree-based baseline for cuffless blood pressure estimation. DBP prediction was more accurate than SBP prediction based on MAE and RMSE.

The model had relatively small average prediction bias, but the plots show that it tends to compress predictions toward the middle blood pressure ranges. Performance was weaker at extreme blood pressure values, suggesting that additional physiological features or further model tuning could improve future results.
