# Импорт библиотек
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error


# Загрузка данных
X_train = pd.read_csv("X_train.csv", index_col=0).drop(columns=["Id"]) 
X_test = pd.read_csv("X_test.csv", index_col=0).drop(columns=["Id"])
y_train = pd.read_csv("y_train.csv", index_col=0)["Price"] 
y_test = pd.read_csv("y_test.csv", index_col=0)["Price"]  

# Определение признаков
categorical_features = ["Location", "Condition", "Garage"]
numeric_features = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]

# Предобработка
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

# Модель
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=50, random_state=42))
])

# Обучение и предсказание
model.fit(X_train, y_train)
y_pred = np.round(model.predict(X_test)).astype(int)

# График
plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label="Реальные значения", color="blue")
plt.plot(y_pred, label="Предсказания", color="red", linestyle="--")
plt.title("Сравнение предсказаний и реальных значений")
plt.ylabel("Цена")
plt.legend()
plt.show()

mse = mean_squared_error(y_test, y_pred) 
rmse = np.sqrt(mse) 
print("Среднеквадратичное отклонение (RMSE):", rmse)

y_medium = np.full((200, 1), 324348)
mse = mean_squared_error(y_test, y_medium) 
rmse = np.sqrt(mse) 
print("Среднеквадратичное отклонение (RMSE):", rmse)