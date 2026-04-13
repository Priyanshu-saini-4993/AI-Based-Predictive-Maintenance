import pandas as pd
import numpy as np

# Set random seed
np.random.seed(42)

rows = 1000

data = {
    "temperature": np.random.normal(75, 10, rows),
    "vibration": np.random.normal(0.4, 0.15, rows),
    "pressure": np.random.normal(32, 5, rows),
}

df = pd.DataFrame(data)

# Create failure condition (realistic logic)
df["failure"] = (
    (df["temperature"] > 85) |
    (df["vibration"] > 0.6) |
    (df["pressure"] > 38)
).astype(int)

# Save dataset
df.to_csv("data/machine_data.csv", index=False)

print("Dataset generated successfully!")
print(df.head())