"""Bonus - FastAPI /predict endpoint.

Run:   uvicorn api:app --port 8000
Test:  curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @examples/customer_example.json
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from predict import load_artifacts, predict_record
from termsight.validation import RecordError

_model, _meta = None, None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _model, _meta
    _model, _meta = load_artifacts()  # load once, not per request
    yield


app = FastAPI(title="TermSight", version="1.0", lifespan=lifespan,
              description="Pre-call term-deposit propensity. Never uses call duration.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": _meta["selected_model"] if _meta else None}


@app.post("/predict")
def predict(record: dict, explain: bool = False) -> dict:
    try:
        result = predict_record(record, _model, _meta)
    except RecordError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    if explain:
        from termsight.genai.call_brief import write_call_brief
        result["call_brief"] = write_call_brief(record, result)
    return result
