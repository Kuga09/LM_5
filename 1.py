# Импорт библиотек
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor

# Загрузка данных
X_train = pd.read_csv("X_train.csv", index_col=0).drop(columns=["Id"]) 
X_test = pd.read_csv("X_test.csv", index_col=0).drop(columns=["Id"])
y_train = pd.read_csv("y_train.csv", index_col=0)["Price"] 
y_test = pd.read_csv("y_test.csv", index_col=0)["Price"]  

# Определение признаков
categorical_features = ["Location", "Condition", "Garage"]
numeric_features = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]

# Создание новых признаков
def add_features(df):
    df = df.copy()
    df["Age"] = 2025 - df["YearBuilt"]
    df["Area_per_bed"] = df["Area"] / (df["Bedrooms"] + 1)
    df["Area_per_bath"] = df["Area"] / (df["Bathrooms"] + 1)
    df["Total_rooms"] = df["Bedrooms"] + df["Bathrooms"]
    df["Rooms_ratio"] = (df["Bedrooms"] + 1) / (df["Bathrooms"] + 1)
    return df

X_train = add_features(X_train)
X_test = add_features(X_test)

# Обновление списка числовых признаков
numeric_features = numeric_features + ["Age", "Area_per_bed", "Area_per_bath", "Total_rooms", "Rooms_ratio"]

# Предобработка
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

# Логарифмирование целевой переменной
y_train_log = np.log1p(y_train)
y_test_log = np.log1p(y_test)

# Улучшенная модель XGBoost
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    ))
])

# Обучение и предсказание
model.fit(X_train, y_train_log)
y_pred_log = model.predict(X_test)
y_pred = np.expm1(y_pred_log).round().astype(int)

# График
plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label="Реальные значения", color="blue")
plt.plot(y_pred, label="Предсказания", color="red", linestyle="--")
plt.title("Сравнение предсказаний и реальных значений (XGBoost)")
plt.ylabel("Цена")
plt.legend()
plt.show()

# Метрика RMSE
rmse = np.sqrt(mean_squared_error(y_test, y_pred)) 
print(f"Среднеквадратичное отклонение (RMSE): {rmse:,.0f}")

# Сравнение с медианой по Location
median_by_loc = y_train.groupby(X_train["Location"]).median()
y_pred_baseline = X_test["Location"].map(median_by_loc).fillna(y_train.median()).round().astype(int)
rmse_baseline = np.sqrt(mean_squared_error(y_test, y_pred_baseline))
print(f"RMSE (медиана по Location): {rmse_baseline:,.0f}")
