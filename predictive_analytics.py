
# Predictive Analytics Using Historical Data
# Author: P. Axaysree

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Create Historical Sales Dataset
sales = [
    1200, 1350, 1280, 1500, 1600, 1550,
    1700, 1800, 1750, 1900, 2000, 2100,
    2050, 2200, 2300, 2250, 2400, 2500,
    2450, 2600, 2700, 2650, 2800, 3000
]

df = pd.DataFrame({
    "Month": range(1, 25),
    "Sales": sales
})

# 2. Save Historical Data
df.to_csv("historical_sales.csv", index=False)

# 3. Prepare Data
X = df[["Month"]]
y = df["Sales"]

# 4. Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train Machine Learning Model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Predict Test Data
y_pred = model.predict(X_test)

# 7. Evaluate Model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("MODEL EVALUATION")
print("----------------")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# 8. Save Prediction Results
results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

results.to_csv("prediction_results.csv", index=False)

# 9. Forecast Future Sales
future_months = pd.DataFrame({
    "Month": range(25, 31)
})

future_predictions = model.predict(future_months)

forecast = pd.DataFrame({
    "Month": future_months["Month"],
    "Predicted Sales": future_predictions
})

forecast.to_csv("future_sales_forecast.csv", index=False)

print("\nFUTURE SALES FORECAST")
print(forecast)

# 10. Plot Historical Sales
plt.figure(figsize=(8, 5))
plt.plot(df["Month"], df["Sales"], marker="o")
plt.title("Historical Sales Analysis")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(True)
plt.savefig("historical_sales_graph.png")
plt.show()

# 11. Plot Actual vs Predicted Sales
plt.figure(figsize=(8, 5))
plt.plot(y_test.values, label="Actual Sales", marker="o")
plt.plot(y_pred, label="Predicted Sales", marker="x")
plt.title("Actual vs Predicted Sales")
plt.xlabel("Test Data")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.savefig("prediction_graph.png")
plt.show()

# 12. Plot Future Forecast
plt.figure(figsize=(8, 5))
plt.plot(df["Month"], df["Sales"], label="Historical Sales")
plt.plot(
    forecast["Month"],
    forecast["Predicted Sales"],
    label="Future Forecast",
    marker="o"
)
plt.title("Future Sales Forecast")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.savefig("future_forecast_graph.png")
plt.show()

print("\nProject completed successfully!")
