import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def clean_data(df):
    df = df.ffill()
    return df

def feature_engineering(df):
    df['temp_vibration_ratio'] = df['temperature'] / df['vibration']
    return df