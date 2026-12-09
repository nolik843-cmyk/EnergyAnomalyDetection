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


def generate_readings(days, anomalies, seed):
    # Генератор контрольных данных для проверки алгоритмов.
    steps = np.arange(days * 24)
    if days < 1 or not 0 <= anomalies < len(steps):
        raise ValueError("Нужен хотя бы один день, а число аномалий должно быть меньше числа показаний.")
    rng = np.random.default_rng(seed)
    # Обычное потребление: суточный профиль и случайный шум.
    daily = 2 + 0.65 * np.sin(2 * np.pi * (steps - 8) / 24)
    values = np.maximum(0, daily + rng.normal(0, 0.12, len(steps)))
    indices = rng.choice(len(steps), anomalies, replace=False)
    # В случайные моменты добавляем всплески и резкие провалы потребления.
    spikes, drops = np.array_split(indices, 2)
    values[spikes] = daily[spikes] + rng.uniform(2, 4, len(spikes))
    values[drops] = rng.uniform(0.02, 0.2, len(drops))
    labels = np.zeros(len(steps), dtype=int)
    # Истинные метки для вычисления метрик после обнаружения аномалий.
    labels[indices] = 1
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=len(steps), freq="h"),
        "value": values.round(3),
        "label": labels,
    })
