import json

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, FiniteFloat, StrictBool, StrictInt

from energy import METHODS, Config, analyze


class Reading(BaseModel):
    record_id: str | StrictInt
    meter_id: str | StrictInt
    timestamp: str
    value: FiniteFloat | None
    label: StrictBool | StrictInt | None = None


class Request(BaseModel):
    readings: list[Reading] = Field(min_length=1, max_length=100_000)
    methods: list[str] = Field(default_factory=lambda: list(METHODS))
    contamination: float = 0.02
    neighbors: StrictInt = 20
    trees: StrictInt = 100
    z_threshold: float = 3.0
    temporal: bool = True


app = FastAPI(title="ЭнергоУчёт — анализ аномалий", version="1.0.0")


@app.post("/api/anomalies/analyze")
def analyze_readings(request: Request):
    try:
        config = Config(request.contamination, request.neighbors, request.trees,
                        request.z_threshold, request.temporal)
        frame = pd.DataFrame([reading.model_dump() for reading in request.readings])
        # API использует ту же реализацию обучения и обнаружения, что и Streamlit.
        result = analyze(frame, methods=request.methods, config=config,
                         meter="meter_id", record="record_id", label="label")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        key: json.loads(getattr(result, key).to_json(orient="records", date_format="iso"))
        for key in ("results", "comparison", "quality", "agreement")
    }
