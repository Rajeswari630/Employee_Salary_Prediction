
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Cleaned_Employee_Salary.csv")

print("FIRST 5 RECORDS")
print(df.head())

# 1. Annual Salary Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Annual_Salary"], kde=True)
plt.title("Employee Annual Salary Distribution")
plt.xlabel("Annual Salary")
plt.ylabel("Number of Employees")
plt.show()

# 2. Experience Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Experience_Years"], kde=True)
plt.title("Employee Experience Distribution")
plt.xlabel("Experience in Years")
plt.ylabel("Number of Employees")
plt.show()

# 3. Experience vs Salary
plt.figure(figsize=(8, 5))
sns.scatterplot(x=df["Experience_Years"], y=df["Annual_Salary"])
plt.title("Experience vs Annual Salary")
plt.xlabel("Experience in Years")
plt.ylabel("Annual Salary")
plt.show()

# 4. Job Role vs Salary
plt.figure(figsize=(10, 5))
sns.boxplot(x=df["Job_Role"], y=df["Annual_Salary"])
plt.title("Job Role vs Annual Salary")
plt.xlabel("Job Role")
plt.ylabel("Annual Salary")
plt.show()

# 5. Education vs Salary
plt.figure(figsize=(8, 5))
sns.barplot(x=df["Education_Level"], y=df["Annual_Salary"])
plt.title("Education Level vs Annual Salary")
plt.xlabel("Education Level")
plt.ylabel("Average Annual Salary")
plt.show()


# 6. Job Role Count Plot
plt.figure(figsize=(8, 5))
sns.countplot(x=df["Job_Role"])
plt.title("Employee Count by Job Role")
plt.xlabel("Job Role")
plt.ylabel("Number of Employees")
plt.xticks(rotation=30)
plt.show()

# 7. Education Level Count Plot
plt.figure(figsize=(8, 5))
sns.countplot(x=df["Education_Level"])
plt.title("Employee Count by Education Level")
plt.xlabel("Education Level")
plt.ylabel("Number of Employees")
plt.show()

# 8. Skills Level Count Plot
plt.figure(figsize=(8, 5))
sns.countplot(x=df["Skills_Level"])
plt.title("Employee Count by Skills Level")
plt.xlabel("Skills Level")
plt.ylabel("Number of Employees")
plt.show()

# 9. Department Count Plot
plt.figure(figsize=(8, 5))
sns.countplot(x=df["Department"])
plt.title("Employee Count by Department")
plt.xlabel("Department")
plt.ylabel("Number of Employees")
plt.show()

# 10. Location Count Plot
plt.figure(figsize=(8, 5))
sns.countplot(x=df["Location"])
plt.title("Employee Count by Location")
plt.xlabel("Location")
plt.ylabel("Number of Employees")
plt.xticks(rotation=30)
plt.show()

# 11. Correlation Analysis
correlation = df.select_dtypes(include="number").corr()

print("CORRELATION WITH ANNUAL SALARY:")
print(correlation["Annual_Salary"].sort_values(ascending=False))

# 12. Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Employee Salary Correlation Heatmap")
plt.show()


print("EDA COMPLETED SUCCESSFULLY!")
