import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix

from src.preprocess import load_data, clean_data, feature_engineering
from src.train_model import train_model, split_data, save_model

# Create folders automatically
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Load data
data = load_data("data/machine_data.csv")
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Create graphs folder
os.makedirs("outputs/graphs", exist_ok=True)

# =========================
# GRAPH 1: Temperature Distribution
# =========================
plt.figure()
sns.histplot(data["temperature"], kde=True)
plt.title("Temperature Distribution")
plt.savefig("outputs/graphs/temperature_distribution.png")
plt.close()

# =========================
# GRAPH 2: Vibration Distribution
# =========================
plt.figure()
sns.histplot(data["vibration"], kde=True)
plt.title("Vibration Distribution")
plt.savefig("outputs/graphs/vibration_distribution.png")
plt.close()

# =========================
# GRAPH 3: Failure Count
# =========================
plt.figure()
sns.countplot(x=data["failure"])
plt.title("Failure Count")
plt.savefig("outputs/graphs/failure_count.png")
plt.close()

# Preprocess
data = clean_data(data)
data = feature_engineering(data)

# Split
X = data.drop("failure", axis=1)
y = data["failure"]

X_train, X_test, y_train, y_test = split_data(X, y)

# Train
model = train_model(X_train, y_train)
import pandas as pd

importance = model.feature_importances_
features = X.columns

imp_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

imp_df = imp_df.sort_values(by="Importance", ascending=False)

plt.figure()
sns.barplot(x="Importance", y="Feature", data=imp_df)
plt.title("Feature Importance")

plt.savefig("outputs/feature_importance.png")
plt.close()

# Predict
y_pred = model.predict(X_test)

# Report
report = classification_report(y_test, y_pred)
print(report)

# Save report
with open("outputs/report.txt", "w") as f:
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True)
plt.title("Confusion Matrix")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# Save model
save_model(model)

print("Project executed successfully!")
import shutil
import os

# Create images folder if not exists
os.makedirs("images", exist_ok=True)

# Copy important outputs to images folder
try:
    shutil.copy("outputs/confusion_matrix.png", "images/confusion_matrix.png")
    shutil.copy("outputs/feature_importance.png", "images/feature_importance.png")
    shutil.copy("outputs/graphs/temperature_distribution.png", "images/temperature.png")
    shutil.copy("outputs/graphs/failure_count.png", "images/failure.png")
    print("Images copied to images/ folder ✅")
except Exception as e:
    print("Error copying images:", e)