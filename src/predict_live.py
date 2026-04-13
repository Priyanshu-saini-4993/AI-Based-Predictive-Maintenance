import joblib
import pandas as pd
import os

# Ensure outputs folder exists
os.makedirs("outputs", exist_ok=True)

# Check if model exists
if not os.path.exists("models/model.pkl"):
    print("❌ Model not found!")
    print("👉 Run: python main.py first")
    exit()

# Load model
model = joblib.load("models/model.pkl")


def get_user_input():
    print("\nEnter Machine Sensor Values:")

    temp = float(input("Temperature: "))
    vibration = float(input("Vibration: "))
    pressure = float(input("Pressure: "))

    return temp, vibration, pressure


def make_prediction(temp, vibration, pressure):
    ratio = temp / vibration

    data = pd.DataFrame([[temp, vibration, pressure, ratio]],
                        columns=["temperature", "vibration", "pressure", "temp_vibration_ratio"])

    prediction = model.predict(data)[0]

    return prediction


def show_result(prediction):
    if prediction == 1:
        print("\n⚠️ ALERT: Machine likely to FAIL")
    else:
        print("\n✅ Machine is operating normally")


# =========================
# MAIN EXECUTION (IMPORTANT)
# =========================
if __name__ == "__main__":
    temp, vib, pres = get_user_input()
    result = make_prediction(temp, vib, pres)
    show_result(result)
