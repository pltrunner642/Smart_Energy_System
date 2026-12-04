import pandas as pd
import numpy as np

# Create valid Dataset for simulation
dates = pd.date_range(start="2024-01-01", periods=24, freq="h")
data = pd.DataFrame({
    "timestamp": dates,
    "load": np.random.uniform(20, 50, size=24), # kW
    "renewable": np.random.uniform(0, 40, size=24), # kW
    "price": np.random.uniform(0.10, 0.30, size=24) * 1000, # $/MWh ? (env divides by 1000)
    "carbon_intensity": np.random.uniform(0.2, 0.8, size=24)
})

data.to_excel("CIP_mini_dataset.xlsx", index=False)
print("Created valid CIP_mini_dataset.xlsx")
