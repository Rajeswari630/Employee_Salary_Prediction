import pandas as pd

from sklearn.model_selection import train_test_split

# LOAD DATASET
df = pd.read_csv("employee_salary_dataset.csv")

print("FIRST 5 RECORDS")
print(df.head())

# FEATURE SELECTION
X = df.drop(["Annual_Salary", "Employee_ID"], axis=1)
y = df["Annual_Salary"]

# HANDLE MISSING VALUES
for col in X.select_dtypes(include="number").columns:
    X[col] = X[col].fillna(X[col].median())

for col in X.select_dtypes(include="object").columns:
    X[col] = X[col].fillna(X[col].mode()[0])

# ENCODING
X = pd.get_dummies(X, drop_first=True, dtype=int)


# SPLIT DATASET
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTRAINING DATA SHAPE:", X_train.shape)
print("TESTING DATA SHAPE:", X_test.shape)

print("Y TRAIN SHAPE:", y_train.shape)
print("Y TEST SHAPE:", y_test.shape)


# SAVE DATA
X_test.to_csv("X_test.csv", index=False)
y_test.to_csv("y_test.csv", index=False)
X_train.to_csv("X_train.csv", index=False)
y_train.to_csv("y_train.csv", index=False)

print("\nTEST DATA SAVED SUCCESSFULLY!")
print("TRAIN DATA SAVED SUCCESSFULLY!")