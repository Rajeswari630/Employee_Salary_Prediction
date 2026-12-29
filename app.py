
import streamlit as st
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="Employee Salary Prediction",
    page_icon="🌸",
    layout="wide"
)

# Apply CSS
with open("style.css", "r", encoding="utf-8") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# Load model and dataset
model = joblib.load("employee_salary_model.pkl")
df = pd.read_csv("Cleaned_Employee_Salary.csv")

# Project heading
st.title("🌸 Employee Salary Predictor")
st.caption("AI-Powered Employee Compensation Intelligence System")

st.divider()

# Dataset information
col1, col2 = st.columns(2)

col1.metric("Total Employees", len(df))
col2.metric("Average Salary", f"₹ {df['Annual_Salary'].mean():,.0f}")

st.divider()

# Features used during model training
features = [
    "Age",
    "Education_Level",
    "Job_Role",
    "Department",
    "Experience_Years",
    "Skills_Level",
    "Company_Size",
    "Location",
    "Performance_Rating",
    "Working_Hours",
    "Certifications",
    "Previous_Salary"
]

st.subheader("👩‍💻 Enter Employee Details")

# Input form
with st.form("salary_form"):

    data = {}

    col1, col2 = st.columns(2)

    for i, name in enumerate(features):

        with (col1 if i % 2 == 0 else col2):

            # Check whether the column is numeric
            if pd.api.types.is_numeric_dtype(df[name]):

                values = pd.to_numeric(
                    df[name], errors="coerce"
                ).dropna()

                data[name] = st.number_input(
                    name.replace("_", " "),
                    min_value=float(values.min()),
                    max_value=float(values.max()),
                    value=float(values.median())
                )

            # Text columns
            else:

                options = (
                    df[name]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                data[name] = st.selectbox(
                    name.replace("_", " "),
                    options
                )

    submit = st.form_submit_button("🌸 Predict Salary")


# Prediction result
if submit:

    # CREATE INPUT DATAFRAME
    input_df = pd.DataFrame([data], columns=features)

    # APPLY ONE HOT ENCODING
    input_df = pd.get_dummies(
        input_df,
        drop_first=True,
        dtype=int
    )

    # MATCH MODEL TRAINING COLUMNS
    input_df = input_df.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    # PREDICT SALARY
    salary = model.predict(input_df)[0]

    st.divider()
    st.subheader("🎯 Salary Prediction Result")

    st.markdown(
        f"""
        <div class="result">
            <h3>Predicted Annual Salary</h3>
            <h1>₹ {salary:,.2f}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.success("Salary prediction completed successfully!")
