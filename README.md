# Microsoft 1C – Cuffless Blood Pressure Estimation Model

Estimating blood pressure from photoplethysmography (PPG) signals using machine learning — a Break Through Tech AI Studio project hosted by Microsoft.

🔗 **Live demo:** [cufflessai.onrender.com](https://cufflessai.onrender.com/)

---

## 👥 Team Members

| Name           | GitHub Handle                                          | Contribution                                                            |
|----------------|--------------------------------------------------------|-------------------------------------------------------------------------|
| Claire Zhu     | [@czhu1231](https://github.com/czhu1231)               | Exploratory data analysis (EDA), feature engineering, model evaluation, results interpretation, application development      |
| Katherine Shih | [@katherineShih113](https://github.com/katherineShih113) | Data preprocessing, feature engineering, data validation              |
| Sri Lakshmi Anbarasan| [@srilakshmi-anbarasan](https://github.com/srilakshmi-anbarasan) | Data preprocessing, feature engineering, data validation|
| Charis Xiong   | [@karrixxa](https://github.com/karrixxa)               | Data preprocessing, exploration, visualization, model evaluation        |
| Emily Ta      | [@emilyta788](https://github.com/emilyta788)             | Model evaluation, performance analysis, results interpretation          |
| Sophia Lu     | [@ssophiaa-lu](https://github.com/ssophiaa-lu)          | Data visualization, model evaluation, results interpretation            |

---

## 🎯 Project Highlights

- Explored PPG, arterial blood pressure (ABP), and ECG recordings from the UCI cuffless blood-pressure dataset
- Divided recordings into five-second windows (625 samples at 125 Hz) for analysis
- Examined signal quality, pulse characteristics, and blood-pressure labels using NeuroKit2

---

## 👩🏽‍💻 Setup and Installation

> 🚧 *To be completed.*

```bash
# 1. Clone the repository
git clone https://github.com/<org-or-user>/<repo-name>.git
cd <repo-name>

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

**Dataset:** Download the [UCI Cuff-Less Blood Pressure Estimation dataset](https://archive.ics.uci.edu/dataset/340/cuff+less+blood+pressure+estimation) and place the `.mat` files in a `data/` folder.

**Run:** Open `<notebook-name>.ipynb` in Jupyter or VS Code and run all cells.

---

## 🏗️ Project Overview

This project explores whether blood pressure can be estimated from **photoplethysmography (PPG)**, an optical pulse signal that can be captured by wearable devices. PPG serves as the model input, while the corresponding arterial blood-pressure (ABP) waveform provides systolic and diastolic pressure targets. Before building models, we focused on understanding the recordings and assessing their quality.

### Connection to Break Through Tech AI
This work is part of the **Break Through Tech AI Studio** program, in which student teams tackle real-world machine learning problems with an industry host company.

### Host Company: Microsoft
Microsoft builds AI-powered platforms and tools to meet evolving customer needs and is committed to expanding access to AI responsibly.

### Why It Matters
High blood pressure (hypertension) raises the risk of heart attack, heart disease, and stroke [CDC]. It affects roughly 1.3 billion people worldwide, and many are unaware they have it because it often causes few or no symptoms [1]. Standard cuff-based measurement is reliable but uncomfortable and impractical for continuous monitoring. Cuffless approaches based on signals like PPG could make frequent, convenient blood-pressure tracking possible — supporting earlier detection and treatment.

---

## 📊 Data Exploration

We used the **UCI Cuff-Less Blood Pressure Estimation dataset**, stored in four MATLAB (`.mat`) files containing PPG, ABP, and ECG signals. Our exploration so far focuses on **Part 1 (3,000 recordings)**, with plans to expand to the remaining parts.

- **Sampling rate:** 125 Hz → each 5-second window = 625 samples
- **Data type:** continuous physiological waveforms
- **Checks performed:** recording lengths, signal distributions, missing values, zero values, example waveforms
- **NeuroKit2 analysis:** filtering, pulse detection, signal-quality metrics
- **Features computed:** pulse rate, amplitude, approximate pulse width, and other waveform statistics, compared against draft blood-pressure targets

### Visualizations

**PPG, ABP, and ECG — first 5 seconds** 

(<img width="528" height="370" alt="image" src="https://github.com/user-attachments/assets/48e5c581-d107-4a6f-a123-ca1d25bad7c6" />
)

**Distribution of recording lengths**
<img width="1161" height="469" alt="image (1)" src="https://github.com/user-attachments/assets/aad7cc96-34f4-4809-b1e3-ff21b229da9f" />

**NeuroKit2 analysis of a PPG signal**
<img width="1416" height="843" alt="Screenshot 2026-09-22 at 10 50 04 PM" src="https://github.com/user-attachments/assets/7d032e17-cf3e-4155-86e8-f32b895b5a1b" />



---

## 🧠 Model Development

Each team member built a different model to predict systolic (SBP) and diastolic (DBP) blood pressure from short PPG windows. As a stretch goal, some models also took ECG as a second input. The full comparison is in [`notebooks/model_evaluation.ipynb`](notebooks/model_evaluation.ipynb).

### Preprocessing

- **Windowing:** recordings were cut into non-overlapping 5-second windows (625 samples). The PPG+ECG ResNet used 8-second windows (1,000 samples).
- **Labels:** SBP and DBP are the medians of the ABP peaks and valleys in each window. ABP is used only to make labels and is never given to a model.
- **Filtering:** we dropped windows with physiologically impossible labels: SBP outside 60–220 mmHg, DBP outside 30–130 mmHg, or a pulse pressure below 10 mmHg.
- **Cleaning:** PPG and ECG were cleaned with NeuroKit2 for the feature-based models. The ResNets z-score each window so they learn waveform shape rather than amplitude.

### Models

| Model | Inputs | Features |
|-------|--------|----------|
| 1D ResNet (CNN) | PPG + ECG | Raw 8 s waveforms, 2 channels |
| Random Forest | PPG + ECG | 68 handcrafted features (PPG, VPG/APG, pulse shape, ECG timing) |
| **1D ResNet (CNN)** ⭐ | **PPG** | **Raw 5 s waveform, 1 channel** |
| SVR (RBF kernel) | PPG | 44 PPG features (pulse shape, fiducial timings, derivatives) |
| LightGBM | PPG + ECG | 12 statistical features (6 PPG + 6 ECG) |
| AdaBoost | PPG + ECG | Same 68 features as the Random Forest |
| Random Forest | PPG | 12 PPG features (heart rate, amplitude, statistics) |

Features for the feature-based models were statistics of the PPG and its first and second derivatives (VPG and APG), heart rate and beat-to-beat variability, pulse amplitude, width and area, and, for the ECG models, R-peak timing and the delay between the ECG R-peak and the PPG peak. The ResNets learn their own features from the raw waveform.

### Training Setup

- **Train/test split:** by recording, not by window, so every model is tested on recordings it never saw during training (seed 42). Imputation and target scaling were fitted on training data only.
- **Metrics:** MAE, RMSE, R², bias, error SD, and Bland–Altman limits of agreement.
- **Baseline:** a naive model that always predicts the training-set average BP. MASE is model MAE divided by baseline MAE.
- **Clinical standard:** AAMI / ISO 81060-2, which requires |bias| ≤ 5 mmHg and error SD ≤ 8 mmHg.

---

## 📈 Results & Key Findings

### Overall Results (test set, mmHg)

| Model | Inputs | SBP MAE | DBP MAE | SBP RMSE | DBP RMSE | SBP R² | DBP R² | SBP MASE | DBP MASE | AAMI (SBP / DBP) |
|-------|--------|--------:|--------:|---------:|---------:|-------:|-------:|---------:|---------:|:----------------:|
| ResNet-1D | PPG + ECG | **9.44** | **4.99** | **14.15** | **7.64** | – | – | 53% | 57% | Fail / **Pass** |
| Random Forest | PPG + ECG | 9.91 | 5.34 | 14.36 | 8.21 | **0.63** | **0.59** | **51%** | **54%** | Fail / Fail |
| **ResNet-1D** ⭐ | **PPG** | **12.12** | **6.25** | 16.90 | 9.51 | 0.43 | 0.34 | 66% | 69% | Fail / Fail |
| SVR | PPG | 13.12 | 6.80 | 17.68 | 9.80 | 0.46 | 0.28 | 66% | 75% | Fail / Fail |
| LightGBM | PPG + ECG | 13.38 | 6.83 | 17.33 | 9.13 | 0.39 | 0.30 | – | – | Fail / Fail |
| AdaBoost | PPG + ECG | 13.65 | 7.59 | 17.68 | 10.43 | 0.44 | 0.33 | 70% | 77% | Fail / Fail |
| Random Forest | PPG | 15.45 | 8.23 | 20.24 | 11.42 | 0.25 | 0.19 | 79% | 84% | Fail / Fail |

⭐ = final model. A dash means that model didn't report the metric.

### Final Model: 1D ResNet (PPG only)

Our project focuses on estimating blood pressure from **PPG alone**, so we chose the **PPG-only 1D ResNet** as our final model: **12.12 mmHg MAE for SBP and 6.25 mmHg for DBP**.

- It is our best PPG-only model, beating the SVR by 1.0 / 0.55 mmHg and the PPG-only Random Forest by 3.3 / 2.0 mmHg.
- It matches how cuffless BP would be measured in practice: one 5-second PPG window in, SBP and DBP out, with no extra sensors. PPG is already recorded by smartwatches, fitness trackers and pulse oximeters, whereas continuous ECG needs skin electrodes and is rarely available outside a hospital.
- 57% of its SBP predictions and 82% of its DBP predictions are within 10 mmHg. It puts readings in the correct AHA category 54% of the time.

### Key Findings

- **Every model beats the naive baseline.** The best models cut baseline error roughly in half (49% lower SBP MAE for the PPG+ECG Random Forest).
- **Adding ECG helps (stretch goal).** The PPG+ECG ResNet had the lowest error of any model (9.44 / 4.99 mmHg) and is the only model to meet the AAMI standard on either target (DBP, SD 7.64 mmHg). Training the same models with and without ECG on the same windows lowered Random Forest MAE from 11.82 / 6.47 to 9.91 / 5.34 mmHg.
- **Features matter as much as the model.** The same model type (Random Forest) ranked 2nd with 68 detailed features and last with 12 basic ones.
- **Bias is small, but spread is large.** Every model's average error is within ±2 mmHg, but SBP error SD ranges from 14 to 20 mmHg, about double the AAMI limit of 8 mmHg.
- **Predictions are squashed toward the average.** Low pressures are over-predicted and high pressures under-predicted (slope of predicted vs. actual about 0.5 for SBP). As a result, errors follow a U-shape: smallest in the Elevated and Stage 1 categories and largest at Low and Stage 2, the readings a BP monitor most needs to get right.
- **Pulse shape is informative.** In the SVR, the most important features were the skew and kurtosis of the PPG's first derivative (VPG) and the APG statistics. In LightGBM, ECG summary statistics mattered most for SBP.

### Limitations

- None of the models is accurate enough for clinical use yet, mainly because of large SBP errors at very low and very high blood pressures.
- The dataset has no patient IDs, so one patient may appear in several recordings, and results may be somewhat optimistic for new patients.
- The data comes from ICU patients (MIMIC-II), whose signals may differ from those of healthy people wearing smartwatches.

---

## 🚀 Next Steps

- [ ] Improve the PPG-only model: feed handcrafted pulse-shape features into the ResNet, or ensemble it with another PPG model
- [ ] Reduce squashing at BP extremes by re-weighting or oversampling Low and Stage 2 windows, or by calibrating predictions after training
- [ ] Improve ECG timing features (the ECG-to-PPG delay is missing for about 63% of windows)
- [ ] Validate on new patients from a different dataset, ideally with cuff measurements as the reference

---

## 📝 License

> 🚧 *License pending Challenge Advisor approval.* (e.g., This project is licensed under the [MIT License](LICENSE).)

---

## 📄 References

1. *A benchmark for machine-learning based non-invasive blood pressure estimation using photoplethysmogram.* Scientific Data (Nature).
2. *Estimating Blood Pressure from the Photoplethysmogram Signal and Demographic Features Using Machine Learning Techniques.*
3. *Exploring supervised machine learning models to estimate blood pressure using non-fiducial features of the photoplethysmogram (PPG) and its derivatives.*
4. *A continuous cuffless blood pressure measurement from optimal PPG characteristic features using machine learning algorithms.*
5. Kaggle – *Blood Pressure Analysis.*
6. Centers for Disease Control and Prevention (CDC) – High Blood Pressure.
7. Kachuee, M., et al. *Cuff-Less Blood Pressure Estimation* dataset. UCI Machine Learning Repository.

---

## 🙏 Acknowledgements

Thank you to Fatima Rafiqui, Wee Hyong Tok, Anshul Rehpade, the Microsoft team, Break Through Tech staff, and everyone else who supported our project.
