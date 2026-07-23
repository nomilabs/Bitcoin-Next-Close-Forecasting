# ₿ Bitcoin Next Close Forecasting using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0%2B-orange.svg)
![Pandas](https://img.shields.io/badge/Pandas-1.3%2B-red.svg)
![NumPy](https://img.shields.io/badge/NumPy-1.21%2B-lightblue.svg)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen.svg)
![ML](https://img.shields.io/badge/Machine-Learning-red.svg)
![Regression](https://img.shields.io/badge/Regression-Time%20Series-yellow.svg)

A machine learning regression project that predicts the **next Bitcoin closing price** using historical market data and technical indicators.

This project compares **Linear Regression** and **Random Forest Regressor** to evaluate how linear and ensemble models perform on financial time-series data.

---

# 📌 Project Overview

The objective of this project is to predict the **next day's Bitcoin closing price (`target_next_close`)** from historical Bitcoin market features.

The project includes:

- Exploratory Data Analysis (EDA)
- Feature Correlation Analysis
- Data Preprocessing
- Time-based Train/Test Split
- Machine Learning Model Training
- Model Evaluation
- Residual Analysis
- Feature Importance Analysis

---

# 📂 Dataset

The dataset contains historical Bitcoin market information with engineered technical indicators.

### Features include:

- Open
- High
- Low
- Close
- Volume
- RSI
- MACD
- EMA
- SMA
- Bollinger Bands
- Volatility
- Returns
- Log Returns
- And more...

### Target

```
target_next_close
```

---

# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn

---

# 📊 Exploratory Data Analysis

The following analyses were performed:

- Dataset inspection
- Missing value check
- Duplicate check
- Correlation analysis
- Target distribution
- Histograms
- Boxplots
- Scatter plots
- Correlation heatmap

---

# 🤖 Models Used

## 1. Linear Regression

A simple baseline regression model.

---

## 2. Random Forest Regressor

An ensemble learning model capable of capturing non-linear relationships in the data.

---

# ⏳ Time Series Split

Instead of randomly splitting the data, the dataset was divided chronologically:

- First 80% → Training Set
- Last 20% → Testing Set

This prevents future information from leaking into the training process and better simulates real-world forecasting.

---

# 📈 Model Evaluation Metrics

The following regression metrics were used:

- R² Score
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)

---

# 📉 Results

| Model | Train R² | Test R² | MAE | RMSE |
|-------|----------:|---------:|---------:|---------:|
| Linear Regression | 1.000 | 1.000 | 32.703 | 45.795 |
| Random Forest | 1.000 | 0.999 | 34.720 | 48.069 |

---

# 📷 Visualizations

## Correlation Heatmap
*Feature correlation analysis to identify relationships between variables*

![Correlation Heatmap](images/heatmap.png)

---

## Actual vs Predicted
*Comparison of model predictions against actual Bitcoin closing prices*

![Actual vs Predicted](images/actual-vs-predicted.png)

---

## Residual Analysis
*Model residuals distribution and diagnostic plots*

![Residuals Report](images/residuals-report.png)

---

# 📌 Feature Importance

Random Forest assigned almost all importance to the **Close** price.

This is expected because:

- The next day's closing price is highly correlated with today's closing price.
- Many technical indicators (EMA, SMA, MACD, Bollinger Bands, etc.) are derived from the closing price.
- Strong multicollinearity causes Random Forest to treat **Close** as the primary representative feature.

This does **not** imply that the remaining features are useless; rather, they contain highly overlapping information.

---

# ⚙ Optional Hyperparameter Tuning

A `RandomizedSearchCV` configuration is included in the source code but is commented out by default.

It can be enabled by users who wish to experiment with hyperparameter optimization.

The tuning process was disabled during development because:

- The dataset contains approximately **150,000 rows**.
- Hyperparameter optimization is computationally expensive.

---

# 📁 Project Structure

```
Bitcoin-Next-Close-Forecasting/
│
├── data/
│   └── bitcoin_price_dataset.csv
│
├── images/
│   ├── actual-vs-predicted.png
│   ├── heatmap.png
│   └── residuals-report.png
│
├── bitcoin_forecasting.py
├── LICENSE
├── README.md
└── requirements.txt
```

---

# 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/nomilabs/Bitcoin-Next-Close-Forecasting.git
```

Navigate to the project directory:

```bash
cd Bitcoin-Next-Close-Forecasting
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python bitcoin_forecasting.py
```

---

# 🚀 Future Improvements

- XGBoost Regressor
- LightGBM
- CatBoost
- LSTM-based forecasting
- Prophet
- Feature Selection
- Hyperparameter Optimization
- Cross Validation using TimeSeriesSplit

---

# 📚 Key Concepts Practiced

- Regression
- Time Series Data
- Feature Engineering
- Correlation Analysis
- Pipelines
- StandardScaler
- Random Forest Regression
- Linear Regression
- Residual Analysis
- Feature Importance
- Model Evaluation

---

# 👨‍💻 Author

**Nouman Masood**

Aspiring AI / Robotics Engineer 

GitHub: *(https://github.com/nomilabs)*

---

https://img.shields.io/badge/GitHub-nomilabs-black?style=flat&logo=github

⭐ If you found this project useful, consider giving it a star.
