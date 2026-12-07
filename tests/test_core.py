import numpy as np
import pandas as pd
import pytest

from energy import METHODS, Config, analyze, prepare
from energy.core import ENERGOCHECK_METHOD, _energocheck_features
from energy.csvio import csv_bytes, read_csv
from energy.demo import synthetic_demo


def test_csv_round_trip_and_cp1251_decimal_comma():
    raw = "дата;кВт\n01.02.2025;1,2\n02.02.2025;2,3".encode("cp1251")
    frame = read_csv(raw, ";")
    clean, _ = prepare(frame, "дата", "кВт", date_format="%d.%m.%Y", decimal=",")
    assert clean["value"].tolist() == [1.2, 2.3]
    assert clean["timestamp"].iloc[0].month == 2
    assert list(read_csv(csv_bytes(clean), ",").columns) == list(clean.columns)


def test_cleaning_sort_duplicate_interpolate_and_invalid_values():
    frame = pd.DataFrame({"t": ["bad", "2025-01-01 03:00", "2025-01-01 00:00",
                                "2025-01-01 01:00", "2025-01-01 01:00",
                                "2025-01-01 02:00", "2025-01-01 04:00"],
                          "v": [10, 7, 1, -2, 3, "?", "inf"]})
    clean, stats = prepare(frame, "t", "v", missing="interpolate")
    assert clean["value"].tolist() == [1, 3, 5, 7]
    assert clean["imputed"].tolist() == [False, False, True, False]
    assert clean["record_id"].tolist() == ["3", "5", "6", "2"]
    assert stats.iloc[0][["invalid_timestamp", "invalid_value", "duplicate_timestamp", "imputed"]].tolist() == [1, 3, 1, 1]


def test_all_methods_reproducible_and_metrics():
    frame = synthetic_demo()
    a = analyze(frame, label="label")
    b = analyze(frame, label="label")
    assert set(a.results["algorithm"]) == set(METHODS)
    assert len(a.results) == 333 * 3
    assert a.results["is_anomaly"].equals(b.results["is_anomaly"])
    np.testing.assert_allclose(a.results["score"], b.results["score"])
    assert a.comparison["f1"].between(0, 1).all()
    assert a.comparison["positives"].tolist() == [8, 8, 8]
    assert len(a.agreement) == 3
    selected = a.results.query("algorithm == 'Z-score'")
    assert (selected["is_anomaly"] == selected["score"].gt(3)).all()


def test_partial_labels_and_meters_are_independent():
    a = synthetic_demo().assign(meter="a")
    b = a.iloc[:3].assign(meter="b")
    a["label"] = np.where(a["label"].eq(1), 1, np.nan)
    data = pd.concat([a, b], ignore_index=True)
    result = analyze(data, label="label", meter="meter")
    assert result.comparison["f1"].isna().all()
    assert result.results.loc[result.results["meter_id"].eq("b"), "is_anomaly"].isna().all()
    assert set(result.comparison.loc[result.comparison["meter_id"].eq("b"), "status"]) == {"insufficient_data"}


def test_energocheck_profile_and_automatic_threshold():
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-29", periods=5, tz="UTC"),
        "value": [0, 2, 4, 8, 16],
    })
    np.testing.assert_allclose(_energocheck_features(frame), [
        [0, 0, 0, 0, 1, 29],
        [2, 2, 0, 1, 1, 30],
        [4, 2, 1, 2, 1, 31],
        [8, 4, 1, 3.5, 2, 1],
        [16, 8, 1, 7.5, 2, 2],
    ])
    result = analyze(frame, methods=[ENERGOCHECK_METHOD])
    assert result.comparison.iloc[0]["parameters"]["contamination"] == "auto"
    assert (result.results["is_anomaly"] == result.results["score"].gt(0.5)).all()


@pytest.mark.parametrize("config", [{"neighbors": 1}, {"contamination": 0}, {"z_threshold": float("inf")}])
def test_bad_settings(config):
    with pytest.raises(ValueError):
        Config(**config)


def test_bad_csv_and_empty_cleaned_frame():
    with pytest.raises(ValueError):
        read_csv(b"header\n", ",")
    frame = pd.DataFrame({"timestamp": ["n/a"], "value": [""], "label": [""]})
    result = analyze(frame, label="label")
    assert result.results.empty
    assert result.comparison["status"].eq("insufficient_data").all()
