"""Web app.  python app.py  then open http://127.0.0.1:8002"""
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from drawdown import forecast, risk

HERE = Path(__file__).parent
app = FastAPI(title="Drawdown")


@lru_cache(maxsize=1)
def prices() -> pd.DataFrame:
    return pd.read_csv(HERE / "data" / "prices.csv", index_col="date", parse_dates=True)


class Portfolio(BaseModel):
    weights: dict[str, Annotated[float, Field(ge=0, le=1e6, allow_inf_nan=False)]]


@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/tickers")
def tickers():
    return [c for c in prices().columns if c != "MARKET"]


@app.post("/api/risk")
def portfolio_risk(p: Portfolio):
    unknown = sorted(set(p.weights) - set(tickers()))
    if unknown:
        raise HTTPException(400, f"No price history for {', '.join(unknown)}.")
    if sum(p.weights.values()) <= 0:
        raise HTTPException(400, "Give at least one stock a weight above zero.")
    return risk.analyse(prices(), p.weights)


@lru_cache(maxsize=1)
def _forecast() -> dict:
    years = prices().index.year
    return forecast.evaluate(prices(), start_year=int(max(years.min() + 3, years.max() - 9)))


@app.get("/api/forecast")
def forecast_report():
    return _forecast()


app.mount("/static", StaticFiles(directory=HERE / "static"))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002)
