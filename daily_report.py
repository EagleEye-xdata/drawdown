"""Generate a daily portfolio risk report.

Example: python daily_report.py --output reports/daily-risk.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app import prices
from drawdown.reporting import generate_daily_report, write_daily_report


parser = argparse.ArgumentParser()
parser.add_argument("--output", default="reports/daily-risk.json")
parser.add_argument("--weights", default='{"AAPL":30,"MSFT":20,"JPM":15,"XOM":15,"JNJ":10,"PG":10}')
args = parser.parse_args()
weights = json.loads(args.weights)
report = generate_daily_report(prices(), weights, Path(__file__).parent / "data" / "metadata.json")
print(write_daily_report(report, args.output))
