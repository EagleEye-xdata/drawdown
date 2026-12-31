"""Scheduler-friendly market-data refresh worker.

Run once from cron: python refresh_job.py --once AAPL MSFT JPM
Run continuously: python refresh_job.py --interval-minutes 360 AAPL MSFT JPM
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).parent


def refresh(tickers: list[str], market: str = "SPY", start: str = "2012-01-01") -> None:
    command = [sys.executable, str(ROOT / "fetch.py"), "--market", market, "--start", start, *tickers]
    subprocess.run(command, cwd=ROOT, check=True)


def run(tickers: list[str], interval_minutes: float, once: bool, market: str, start: str) -> None:
    while True:
        refresh(tickers, market, start)
        if once:
            return
        time.sleep(max(interval_minutes, 1) * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="+")
    parser.add_argument("--market", default="SPY")
    parser.add_argument("--start", default="2012-01-01")
    parser.add_argument("--interval-minutes", type=float, default=360)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    run(args.tickers, args.interval_minutes, args.once, args.market, args.start)
