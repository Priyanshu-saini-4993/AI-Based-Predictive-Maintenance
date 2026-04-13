from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

def train_model(X, y):
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    return model

def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42)

def save_model(model):
    joblib.dump(model, "models/model.pkl")