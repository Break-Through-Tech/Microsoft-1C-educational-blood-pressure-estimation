# PPG-Only Random Forest Blood Pressure Estimation

## Overview

This project uses a Random Forest regression model to estimate systolic blood pressure (SBP) and diastolic blood pressure (DBP) from PPG signal features. This is a PPG-only model and does not use ECG features.

## Dataset and Preprocessing

- Dataset: Part 1
- Sampling frequency: 125 Hz
- Window length: 5 seconds (625 samples)
- Total usable windows: 130,849
- Recordings with usable windows: 2,990 out of 3,000
- SBP labels: Median of detected arterial blood pressure (ABP) peaks within each window
- DBP labels: Median of detected ABP valleys within each window
- Windows were excluded if SBP was outside 60–220, DBP was outside 30–130, or pulse pressure (SBP - DBP) was below 10.

## Model and Features

Two separate Random Forest regression models were trained: one for SBP and one for DBP.

The models use 12 features extracted from the PPG signal. Each model uses 100 trees and random state 42.

Only PPG features were used as model inputs. ABP was used to create the target labels, not as an input feature.

## Data Split

Recordings were split into training, validation, and test sets using a 70/15/15 split and random seed 42. Windows from the same recording were kept in only one split.

| Split | Recordings | Windows |
|---|---:|---:|
| Training | 2,093 | 91,312 |
| Validation | 448 | 19,583 |
| Test | 449 | 19,954 |

## Test Results

| Target | MAE | RMSE | R² |
|---|---:|---:|---:|
| SBP | 15.45 | 20.24 | 0.252 |
| DBP | 8.23 | 11.42 | 0.193 |

### Training Mean Baseline

| Target | Baseline Test MAE | Random Forest Test MAE |
|---|---:|---:|
| SBP | 19.47 | 15.45 |
| DBP | 9.82 | 8.23 |

The Random Forest model achieved lower test MAE than the training-mean baseline for both SBP and DBP.

## Feature Importance

For SBP, the most important features were mean heart rate, PPG standard deviation, and mean peak amplitude.

For DBP, the most important features were mean peak amplitude, PPG standard deviation, and mean heart rate.

See `features.md` for the full feature list.

## Error by Blood Pressure Category

The test predictions were also evaluated across five blood pressure categories: Low, Normal, Elevated, Stage 1, and Stage 2.

| Category | SBP MAE | DBP MAE | Windows |
|---|---:|---:|---:|
| Low | 15.64 | 7.74 | 6,652 |
| Normal | 13.42 | 4.42 | 2,332 |
| Elevated | 8.83 | 4.63 | 1,440 |
| Stage 1 | 9.96 | 7.24 | 2,100 |
| Stage 2 | 18.74 | 10.85 | 7,430 |

These categories use the thresholds defined in the plotting script. They are an evaluation grouping for this experiment, not categories specified in the team's shared dataset instructions.

## Limitations

- This experiment uses only Part 1 of the dataset.
- The model uses PPG features only and does not include ECG.
- Results depend on the signal processing and ABP peak/valley detection used to create the labels.
- The model is an educational research prototype and has not been clinically validated. It should not be used for medical decisions.
