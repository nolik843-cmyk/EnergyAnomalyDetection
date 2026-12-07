import numpy as np
import pandas as pd


def synthetic_demo():
    rng = np.random.default_rng(42)
    steps = np.arange(14 * 24)
    values = 2 + 0.65 * np.sin(2 * np.pi * (steps - 8) / 24) + rng.normal(0, .12, len(steps))
    labels = np.zeros(len(steps), dtype=int)
    indices = [28, 59, 104, 155, 199, 243, 295, 309]
    values[indices] = [5.7, .06, 6.1, .12, 5.3, .09, 6.4, .03]
    labels[indices] = 1
    values[[32, 89, 249]] = np.nan
    return pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=len(steps), freq="h"),
                         "value": values, "label": labels})
