
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# LOAD SAVED MODEL
model = joblib.load("employee_salary_model.pkl")

print("MODEL LOADED SUCCESSFULLY!")

# LOAD TRAINING AND TESTING DATA
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")

y_train = pd.read_csv("y_train.csv").squeeze("columns")
y_test = pd.read_csv("y_test.csv").squeeze("columns")

print("X TRAIN COLUMNS:")
print(X_train.dtypes)

print("\nX TEST COLUMNS:")
print(X_test.dtypes)

print("\nTEXT COLUMNS IN TRAIN:")
print(X_train.select_dtypes(include="object").columns)

print("\nTEXT COLUMNS IN TEST:")
print(X_test.select_dtypes(include="object").columns)

# TRAIN MODEL
model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY!")

# PREDICT SALARY
y_pred = model.predict(X_test)

print("\nPREDICTED SALARIES:")
print(np.round(y_pred, 2))

print("\nACTUAL SALARIES:")
print(y_test.values) 




# MODEL EVALUATION
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION RESULTS")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 SCORE:", r2)

# ACTUAL VS PREDICTED SALARY
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Actual vs Predicted Salary")
plt.show()

# SALARY COMPARISON
comparison = pd.DataFrame({
    "Actual Salary": y_test.values,
    "Predicted Salary": y_pred
})

comparison.plot(kind="bar", figsize=(10, 5))
plt.title("Actual vs Predicted Salary Comparison")
plt.xlabel("Employee Index")
plt.ylabel("Annual Salary")
plt.show()

# RESIDUAL PLOT
residuals = y_test.values - y_pred

plt.figure(figsize=(8, 5))
sns.scatterplot(x=y_pred, y=residuals)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Salary")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.show()

print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")
