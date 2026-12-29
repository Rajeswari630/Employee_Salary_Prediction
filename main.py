
import pandas as pd
import numpy as np

df = pd.read_csv("employee_salary_dataset.csv")

print("FIRST 5 RECORDS")
print(df.head())

print("DATASET SHAPE")
print(df.shape)

print("COLUMN NAMES")
print(df.columns)

print("DATA TYPES")
print(df.dtypes)

print("DATASET INFORMATION")
df.info()

print("MISSING VALUES")
print(df.isnull().sum())

print("DUPLICATE RECORDS")
print(df.duplicated().sum())

print("REMOVE DUPLICATE RECORDS")
df = df.drop_duplicates()

print("FILLING MISSING VALUES")

numeric_col = df.select_dtypes(include="number").columns

for col in numeric_col:
    df[col] = df[col].fillna(df[col].median())

categorical_col = df.select_dtypes(include="object").columns

for col in categorical_col:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

print("AFTER CLEANING")
print(df.isnull().sum())
print(df.shape)

print("OUTLIER DETECTION")

numerical_columns = df.select_dtypes(include="number").columns

for col in numerical_columns:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_limit) |
        (df[col] > upper_limit)
    ]

    print("Column:", col)
    print("Number of outliers:", len(outliers))

df.to_csv("Cleaned_Employee_Salary.csv", index=False)
print("Cleaned dataset saved successfully!")

# Encoding

categorical_columns = df.select_dtypes(include="object").columns

# Employee_ID is an identifier, not a prediction feature
df = df.drop("Employee_ID", axis=1)

categorical_columns = df.select_dtypes(include="object").columns

print("CATEGORICAL COLUMNS:")
print(categorical_columns)

df_encoded = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)

print("DATASET AFTER FEATURE ENCODING:")
print(df_encoded.head())

print("NEW DATASET SHAPE:")
print(df_encoded.shape)

print("NEW DATA TYPES:")
print(df_encoded.dtypes)

# Feature Selection

X = df_encoded.drop("Annual_Salary", axis=1)
y = df_encoded["Annual_Salary"]

print("INPUT COLUMNS")
print(X.columns)

print("OUTPUT COLUMN")
print(y.name)

print("INPUT SHAPE")
print(X.shape)

print("OUTPUT SHAPE")
print(y.shape)


df_encoded.to_csv("Encoded_Employee_Salary.csv", index=False)
print("Encoded dataset saved successfully!")
