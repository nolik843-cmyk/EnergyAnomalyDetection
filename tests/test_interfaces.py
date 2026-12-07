from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from streamlit.testing.v1 import AppTest

from api import app
from energy.core import ENERGOCHECK_METHOD

ROOT = Path(__file__).resolve().parents[1]


def test_api_round_trip_and_validation():
    client = TestClient(app)
    readings = [{"record_id": i, "meter_id": "meter-7", "timestamp": f"2025-01-01T{i:02}:00:00Z",
                 "value": 20 if i == 9 else 1, "label": i == 9} for i in range(10)]
    endpoint = "/api/anomalies/analyze"
    response = client.post(endpoint, json={
        "readings": readings, "methods": ["Z-score"], "z_threshold": 2.5})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["results"][9]["is_anomaly"] is True
    assert result["results"][9]["record_id"] == "9"
    assert result["results"][9]["meter_id"] == "meter-7"
    assert result["comparison"][0]["f1"] == 1
    response = client.post(endpoint, json={"readings": readings, "methods": [ENERGOCHECK_METHOD]})
    assert response.status_code == 200, response.text
    assert response.json()["comparison"][0]["algorithm"] == ENERGOCHECK_METHOD
    assert client.post(endpoint, json={"readings": readings, "methods": []}).status_code == 422
    assert client.post(endpoint, json={"readings": []}).status_code == 422


@pytest.mark.parametrize("source", ["Синтетический пример с размеченными аномалиями", "Реальные измерения UCI"])
def test_streamlit_analysis_and_download_controls(source):
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    ui.radio[0].set_value(source).run()
    methods = ui.multiselect[0]
    methods.set_value([*methods.value, ENERGOCHECK_METHOD])
    ui.button[0].click().run()
    assert not ui.exception
    assert not ui.error
    assert len(ui.get("download_button")) == 2
    assert ui.session_state["analysis_result"][0] == source
    result = ui.session_state["analysis_result"][1]
    assert len(result.comparison) == 4
    assert result.comparison["f1"].notna().all() == source.startswith("Синтетический")


def test_streamlit_generate_labeled_csv_and_analyze():
    ui = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    ui.radio[0].set_value("Сгенерировать показания").run()
    ui.number_input[0].set_value(3)
    ui.number_input[1].set_value(5)
    ui.button[0].click().run()
    assert not ui.exception
    seed, frame = ui.session_state["generated_readings"]
    assert seed == 42
    assert len(frame) == 72
    assert frame["label"].sum() == 5
    assert len(ui.get("download_button")) == 1
    ui.button[2].click().run()
    assert not ui.exception
    _, result = ui.session_state["analysis_result"]
    assert result.comparison["positives"].tolist() == [5, 5, 5]
