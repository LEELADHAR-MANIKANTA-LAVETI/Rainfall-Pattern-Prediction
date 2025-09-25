# Rainfall Pattern Prediction Project (LSTM + XGBoost Hybrid)

## Project Overview

The **Rainfall Pattern Prediction Project** is a machine learning system designed to predict rainfall occurrence using a hybrid approach combining **LSTM** and **XGBoost**. LSTM captures temporal patterns in sequential weather data, while XGBoost leverages structured tabular features. This hybrid approach improves prediction accuracy by combining the strengths of both models.

---

## Table of Contents

1. [Dataset](#dataset)
2. [Data Preprocessing](#data-preprocessing)
3. [Feature Engineering](#feature-engineering)
4. [Target Variable](#target-variable)
5. [Modeling](#modeling)
6. [Hybrid LSTM + XGBoost Approach](#hybrid-lstm--xgboost-approach)
7. [Evaluation Metrics](#evaluation-metrics)
8. [Installation](#installation)
9. [Usage](#usage)
10. [Results](#results)
11. [Future Enhancements](#future-enhancements)
12. [Folder Structure](#folder-structure)
13. [Team](details)

---

## Dataset

The dataset contains **historical weather data**, including temperature, humidity, wind speed, pressure, precipitation, and other meteorological features. Sources include [NOAA](https://www.noaa.gov/) or [Kaggle](https://www.kaggle.com/).

**Key features:**

* Temperature (°C)
* Humidity (%)
* Wind Speed (km/h)
* Pressure (hPa)
* Precipitation (mm)
* Additional weather indicators (sunshine hours, cloud cover, dew point, visibility)

---

## Data Preprocessing

1. **Missing Value Handling** – Impute missing values with mean, median, or mode.
2. **Feature Selection** – Remove irrelevant or highly correlated features.
3. **Encoding Categorical Variables** – One-hot or label encoding.
4. **Scaling** – Standardization/normalization for numeric features.
5. **Train/Test Split** – Typically 80/20.
6. **Sequence Generation for LSTM** – Create sequences of previous days' features to predict rainfall.

---

## Feature Engineering

* Lag features: Previous day/week measurements
* Rolling averages: 3-day, 7-day moving averages of key features
* Seasonal indicators: Categorical variable for season
* Derived features: Temperature differences, humidity variability

---

## Target Variable

* **Binary Classification:**

  * 1 – Rain occurs
  * 0 – No rain
* Threshold applied on precipitation (e.g., rainfall > 0.1 mm)
* Regression target (optional): Actual rainfall amount (mm)

---

## Modeling

1. **LSTM Model:** Captures sequential dependencies in weather data.
2. **XGBoost Model:** Handles structured tabular features.
3. **Hybrid Model:** Combines LSTM and XGBoost predictions using averaging or stacking.

---

## Hybrid LSTM + XGBoost Approach

* **Step 1: Train LSTM** on sequential features to predict rainfall probability.
* **Step 2: Train XGBoost** on structured tabular features.
* **Step 3: Combine Predictions**

  * Simple average: `0.5 * lstm_pred + 0.5 * xgb_pred`
  * Stacking with Logistic Regression or another meta-classifier.

**Training Example:**

```python
lstm_model.fit(X_seq_train, y_seq_train, epochs=50, batch_size=32)
xgb_model.fit(X_train, y_train)

# Hybrid Predictions
hybrid_preds = 0.5 * lstm_preds.flatten() + 0.5 * xgb_preds
hybrid_labels = (hybrid_preds > 0.5).astype(int)
```

---

## Evaluation Metrics

* Accuracy
* Precision, Recall, F1-Score
* Confusion Matrix

**Example:**

```
[[6479  469]
 [1113  556]]
```

---

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
```

2. Navigate to project folder:

```bash
cd Rainfall_Prediction_Project
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

**Dependencies include:** pandas, numpy, scikit-learn, xgboost, tensorflow, joblib

---

## Usage

1. Preprocess data and generate sequences for LSTM.
2. Split data into training and test sets.
3. Train LSTM and XGBoost models.
4. Generate hybrid predictions.
5. Save models:

```python
joblib.dump(xgb_model, 'xgb_model.pkl')
lstm_model.save('lstm_model.h5')
```

6. Load models for prediction and evaluation.

---

## Results

* Hybrid LSTM + XGBoost model improves accuracy over individual models.
* Captures both temporal patterns and complex feature interactions.
* Suitable for agriculture planning, water management, and disaster mitigation.

---

## Future Enhancements

* Incorporate additional weather station data for generalization
* Deploy as REST API for real-time predictions
* Add visualization dashboards for predictions and trends
* Experiment with advanced time-series models (GRU, Transformer)

---

---

## Team

Laveti Leeladhar Manikanta - leeladharmanikanta.laveti@gmail.com - 9392663833
Yerava Anthony Niharika - anthonyniharikayerava@gmail.com - 9515821811
Sourav Chowhan - souravchowhan542@gmail.com - 7207067905
Prithi Karrahe - prithikarrahe@gmail.com - 7879247681
