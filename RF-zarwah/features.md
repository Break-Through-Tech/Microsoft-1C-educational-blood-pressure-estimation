# PPG Features

The Random Forest models use 12 features extracted from each 5-second PPG window.

| Feature | Description |
|---|---|
| `ppg_mean` | Average value of the PPG signal |
| `ppg_std` | Standard deviation of the PPG signal |
| `ppg_min` | Minimum PPG signal value |
| `ppg_max` | Maximum PPG signal value |
| `ppg_range` | Difference between the maximum and minimum PPG values |
| `ppg_peak_count` | Number of detected PPG peaks |
| `mean_peak_interval` | Average time interval between detected PPG peaks |
| `std_peak_interval` | Standard deviation of the intervals between detected PPG peaks |
| `mean_heart_rate` | Average heart rate estimated from the PPG signal |
| `std_heart_rate` | Standard deviation of the estimated heart rate |
| `mean_quality` | Average PPG signal quality value |
| `mean_peak_amplitude` | Average amplitude of detected PPG peaks |

ABP peak and valley counts were retained for dataset inspection but were not used as model input features.
