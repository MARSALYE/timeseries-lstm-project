import numpy as np
import pandas as pd

np.random.seed(42)
timesteps = 500
t = np.arange(timesteps)

data = (
    10 * np.sin(2 * np.pi * t / 50) +
    5 * np.sin(2 * np.pi * t / 15) +
    t * 0.05 +
    np.random.normal(0, 2, timesteps)
)

df = pd.DataFrame({'value': data})
df.to_csv('./data/synthetic_timeseries.csv', index=False)
print("Synthetic data generated at: data/synthetic_timeseries.csv")
