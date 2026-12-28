"""Replace the bundled prices with fresh ones from Yahoo Finance.

    python fetch.py --market ^NSEI RELIANCE.NS TCS.NS INFY.NS HDFCBANK.NS ITC.NS
    python fetch.py --market SPY AAPL MSFT JPM
"""
import argparse
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("tickers", nargs="+")
ap.add_argument("--market", default="SPY", help="index or fund to compare against")
ap.add_argument("--start", default="2012-01-01")
a = ap.parse_args()

import yfinance as yf  # noqa: E402
from drawdown.market_data import metadata_for, write_metadata  # noqa: E402
from drawdown.data_pipeline import atomic_write_prices  # noqa: E402

wanted = [*a.tickers, a.market]
close = yf.download(wanted, start=a.start, auto_adjust=True)["Close"]
missing = [t for t in wanted if t not in close or close[t].dropna().empty]
if missing:
    raise SystemExit(f"Yahoo returned nothing for: {', '.join(missing)}. Nothing was changed.")
close = close[wanted].rename(columns={a.market: "MARKET"}).ffill().dropna()
close.index.name = "date"
data_dir = Path(__file__).parent / "data"
prices_path = data_dir / "prices.csv"
try:
    atomic_write_prices(close, prices_path)
except ValueError as error:
    raise SystemExit(f"Refresh rejected: {error}. Nothing was changed.") from error
write_metadata(data_dir / "metadata.json", metadata_for(close, data_dir / "metadata.json",
                                                       source="Yahoo Finance adjusted close",
                                                       provider="yfinance"))
print(f"Saved {len(close)} days for {len(a.tickers)} stocks. Restart app.py to use them.")
