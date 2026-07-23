import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
# from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.read_csv("data/bitcoin_price_dataset.csv")

# print(df.head())
# print(df.shape)
# print(df.info())
# print(df.describe())
# print(df.isnull().sum())
# print(df.duplicated().sum())

# sns.histplot(x="target_next_close", bins=20, color="skyblue", edgecolor="black", kde=True, data=df)
# plt.title("Target Distribution")
# plt.xlabel("Target Next Close")
# plt.ylabel("Frequency")
# plt.tight_layout()
# plt.show()

corr = df.corr(numeric_only=True)
target_corr = corr["target_next_close"].sort_values(ascending=False)
print("\nCorrelation with Target: ")
print(np.round(target_corr, 3))

# sns.heatmap(corr, cmap="coolwarm")
# plt.title("Correlation Heatmap")
# plt.tight_layout()
# plt.savefig("images/heatmap.png", dpi=300)
# plt.show()

# df.hist(figsize=(14,8), bins=30, edgecolor="black", grid=False)
# plt.tight_layout()
# plt.show()

# columns = ["close", "volume", "rsi_14", "volatility_20", "target_next_close"]
# for col in columns:
#     plt.figure(figsize=(12,8))
#     sns.boxplot(x=col, data=df)
#     plt.title(col.title())
#     plt.show()

# cols = ["close", "volume", "rsi_14"]
# for col in cols:
#     plt.figure(figsize=(12,8))
#     sns.scatterplot(x=col, y="target_next_close", color="royalblue", alpha=0.2, data=df)
#     plt.title(f"{col.title()} vs Target Next Close")
#     plt.show()

# sample = df.sample(1000, random_state=42)
# sns.pairplot(sample[["close", "volume", "rsi_14", "target_next_close"]])
# plt.tight_layout()
# plt.show()

# cols = ["open", "high", "low", "close", "volume", "rsi_14", "macd", "volatility_20", "target_next_close"]
# plt.figure(figsize=(12,8))
# sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
# plt.tight_layout()
# plt.show()

X = df.drop(columns=["timestamp", "target_next_close"])
y = df["target_next_close"]

# print(X.shape, y.shape)

split_idx = int(len(df) * 0.8)

X_train = X.iloc[:split_idx]
X_test = X.iloc[split_idx:]

y_train = y.iloc[:split_idx]
y_test = y.iloc[split_idx:]

scaler = StandardScaler()

lr_pipe = Pipeline([
    ("preprocessing", scaler),
    ("model", LinearRegression())
])

rf_pipe = Pipeline([
    ("preprocessing", scaler),
    ("model", RandomForestRegressor(n_jobs=-1, random_state=42))
])

# param_grid = {
#     "model__n_estimators": [100, 200, 300],
#     "model__max_depth": [None, 3, 5, 7, 10],
#     "model__min_samples_split": [3, 5, 10, 20],
#     "model__min_samples_leaf": [2, 4, 8, 10]
# }

# rf_grid = RandomizedSearchCV(rf_pipe, param_distributions=param_grid, cv=TimeSeriesSplit(n_splits=5), n_iter=50, n_jobs=-1, scoring="r2", random_state=42)

# rf_grid.fit(X_train, y_train)

# print("\nBest Parameters for Random Forest: ")
# best_params = rf_grid.best_params_
# for key, value in best_params.items():
#     print(f"{key}: {value}")    
# print(f"\nBest Grid CV Score: {rf_grid.best_score_}")

lr_pipe.fit(X_train, y_train)
rf_pipe.fit(X_train, y_train)

lr_pred = lr_pipe.predict(X_test)
rf_pred = rf_pipe.predict(X_test)

def evaluate(name, model, y_pred):
    print(f"\n{name} Evaluation: ")
    print(f"Train R2: {model.score(X_train, y_train):.3f}")
    print(f"Test R2: {model.score(X_test, y_test):.3f}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.3f}")
    print(f"MSE: {mean_squared_error(y_test, y_pred):.3f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")
    
evaluate("Linear Regression", lr_pipe, lr_pred)
evaluate("Random Forest", rf_pipe, rf_pred)

imp = rf_pipe["model"].feature_importances_

imp_df = pd.DataFrame({
    "Features": X.columns,
    "Importances": imp
}).sort_values(by="Importances", ascending=False).reset_index(drop=True)

print("\nTop 10 Feature Importances: ")
print(imp_df.head(10))

# plt.figure(figsize=(12,8))

# plt.subplot(1,2,1)
# sns.scatterplot(x=y_test, y=lr_pred, color="gray", alpha=0.4)
# plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="black", linestyle="dashed")
# plt.title("Linear Regression Actual vs Predicted")
# plt.xlabel("Actual")
# plt.ylabel("Predicted")

# plt.subplot(1,2,2)
# sns.scatterplot(x=y_test, y=rf_pred, color="gray", alpha=0.4)
# plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="black", linestyle="dashed")
# plt.title("Random Forest Actual vs Predicted")
# plt.xlabel("Actual")
# plt.ylabel("Predicted")

# plt.tight_layout()
# plt.savefig("images/actual-vs-predicted.png", dpi=300)
# plt.show()


plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
lr_residuals = y_test - lr_pred
sns.scatterplot(x=lr_pred, y=lr_residuals, color="red", alpha=0.4)
plt.axhline(y=0, color="gray", linestyle="dashed")
plt.title("Linear Regression Residuals")
plt.xlabel("Predicted")
plt.ylabel("Residuals")

plt.subplot(2,2,2)
rf_residuals = y_test - rf_pred
sns.scatterplot(x=rf_pred, y=rf_residuals, color="red", alpha=0.4)
plt.axhline(y=0, color="gray", linestyle="dashed")
plt.title("Random Forest Residuals")
plt.xlabel("Predicted")
plt.ylabel("Residuals")

plt.subplot(2,2,3)
sns.histplot(x=lr_residuals, bins=40, color="lightgreen", edgecolor="black", kde=True)
plt.title("Linear Regression Residuals Distribution")

plt.subplot(2,2,4)
sns.histplot(x=rf_residuals, bins=40, color="lightgreen", edgecolor="black", kde=True)
plt.title("Random Forest Residuals Distribution")

plt.tight_layout()
# plt.savefig("images/residuals-report.png", dpi=300)
plt.show()




