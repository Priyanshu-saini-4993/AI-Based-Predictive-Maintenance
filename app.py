import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")

st.title("🔧 AI-Powered Predictive Maintenance System")

# =========================
# CHECK MODEL
# =========================
if not os.path.exists("models/model.pkl"):
    st.error("❌ Model not found! Run main.py first.")
    st.stop()

model = joblib.load("models/model.pkl")

# =========================
# SIDEBAR
# =========================
st.sidebar.title("⚙️ Control Panel")

option = st.sidebar.radio(
    "Navigation",
    [
        "Prediction ",
        "Dataset ",
        "Visualizations ",
        "Model Info ",
        "System Status ",
        "About Project "
    ]
)

# =========================
# 1. PREDICTION
# =========================
if option == "Prediction ":
    st.header(" Machine Failure Prediction")

    col1, col2, col3 = st.columns(3)

    with col1:
        temp = st.number_input("Temperature (°C)", value=70.0)
    with col2:
        vibration = st.number_input("Vibration (m/s²)", value=0.3)
    with col3:
        pressure = st.number_input("Pressure (kPa)", value=30.0)

    if st.button("Predict"):
        ratio = temp / vibration

        input_data = pd.DataFrame(
            [[temp, vibration, pressure, ratio]],
            columns=["temperature", "vibration", "pressure", "temp_vibration_ratio"]
        )

        prediction = model.predict(input_data)[0]

        # Result
        if prediction == 1:
            st.error("⚠️ Machine likely to FAIL")
        else:
            st.success("✅ Machine is operating normally")

        # =========================
        # GRAPHS BELOW PREDICTION
        # =========================
        st.subheader("📊 Data Insights")

        df = pd.read_csv("data/machine_data.csv")

        col1, col2 = st.columns(2)

        # Temperature graph
        with col1:
            st.write("Temperature Distribution")
            fig, ax = plt.subplots()
            sns.histplot(df["temperature"], kde=True, ax=ax)
            ax.axvline(temp, color='red', linestyle='--')
            st.pyplot(fig)

        # Failure count
        with col2:
            st.write("Failure Count")
            fig, ax = plt.subplots()
            sns.countplot(x=df["failure"], ax=ax)
            st.pyplot(fig)

        # Heatmap
        st.subheader("Correlation Heatmap")
        fig, ax = plt.subplots()
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

# =========================
# 2. DATASET
# =========================
elif option == "Dataset 📊":
    st.header("📊 Dataset Preview")

    df = pd.read_csv("data/machine_data.csv")

    st.write("First 50 rows:")
    st.dataframe(df.head(50))

    st.write("Dataset Shape:", df.shape)

# =========================
# 3. VISUALIZATIONS
# =========================
elif option == "Visualizations 📈":
    st.header("📈 Data Visualizations")

    df = pd.read_csv("data/machine_data.csv")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Temperature Distribution")
        fig, ax = plt.subplots()
        sns.histplot(df["temperature"], kde=True, ax=ax)
        st.pyplot(fig)

    with col2:
        st.subheader("Failure Count")
        fig, ax = plt.subplots()
        sns.countplot(x=df["failure"], ax=ax)
        st.pyplot(fig)

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

# =========================
# 4. MODEL INFO
# =========================
elif option == "Model Info 🧠":
    st.header("🧠 Model Information")

    st.write("**Model Used:** Random Forest Classifier")

    st.write("**Features Used:**")
    st.write("- Temperature (°C)")
    st.write("- Vibration (m/s²)")
    st.write("- Pressure (kPa)")
    st.write("- Temp/Vibration Ratio")

    st.write("**Target:**")
    st.write("0 = Safe, 1 = Machine Failure")

# =========================
# 5. SYSTEM STATUS
# =========================
elif option == "System Status ⚙️":
    st.header("⚙️ System Status")

    if os.path.exists("models/model.pkl"):
        st.success("✅ Model Loaded Successfully")
    else:
        st.error("❌ Model Not Found")

    if os.path.exists("data/machine_data.csv"):
        st.success("✅ Dataset Available")
    else:
        st.error("❌ Dataset Missing")

# =========================
# 6. ABOUT PROJECT
# =========================
elif option == "About Project 📘":
    st.header("📘 About This Project")

    st.write("""
    This is an AI-powered Predictive Maintenance System.

    It predicts machine failures based on sensor data such as:
    - Temperature
    - Vibration
    - Pressure

    Features:
    - Machine Learning Prediction
    - Real-time User Input
    - Data Visualization
    - Interactive Dashboard

    Technologies Used:
    - Python
    - Scikit-learn
    - Streamlit
    - Pandas & NumPy
    """)               