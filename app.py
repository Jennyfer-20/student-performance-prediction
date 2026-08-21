import streamlit as st
import pickle
import pandas as pd


# Load trained model
model = pickle.load(open("model.pkl", "rb"))


# Page title
st.title("Student Performance Prediction")

st.write("Enter student details to predict the final score.")


# Input fields
study_hours = st.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=15.0,
    value=5.0
)

attendance = st.number_input(
    "Attendance (%)",
    min_value=0.0,
    max_value=100.0,
    value=80.0
)

previous_score = st.number_input(
    "Previous Score",
    min_value=0.0,
    max_value=100.0,
    value=70.0
)

assignments = st.number_input(
    "Assignments Completed",
    min_value=0,
    max_value=10,
    value=7
)

sleep_hours = st.number_input(
    "Sleep Hours",
    min_value=0.0,
    max_value=12.0,
    value=7.0
)


# Prediction button
if st.button("Predict Performance"):

    input_data = pd.DataFrame([[
        study_hours,
        attendance,
        previous_score,
        assignments,
        sleep_hours
    ]], columns=[
        "study_hours",
        "attendance",
        "previous_score",
        "assignments",
        "sleep_hours"
    ])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted Final Score: {prediction:.2f}"
    )

    if prediction >= 80:
        st.info("Performance: Excellent")

    elif prediction >= 60:
        st.info("Performance: Good")

    else:
        st.warning("Performance: Needs Improvement")