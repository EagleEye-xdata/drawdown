# Drawdown

Shows how far a portfolio could fall, which holding causes the risk, and whether the risk model itself deserves trust.

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:8002
```

Works offline with bundled daily prices for 20 US stocks and the S&P 500, 2007 to 2022. For your own list, including NSE stocks:

```bash
python fetch.py --market ^NSEI RELIANCE.NS TCS.NS INFY.NS HDFCBANK.NS ITC.NS
```

## What's different here

**Risk shares that count correlation.** The common shortcut weights each stock by its own volatility, which can never show a holding that *lowers* risk. This uses `w × (Σw) / σ`, whose parts add up to total volatility exactly, with a Ledoit-Wolf covariance.

**The loss limit is tested, not just printed.** A 99% daily limit is replayed over about 3,500 days, each forecast using only earlier days. On the default portfolio:

| Method | Days broken | Expected | Rate test (Kupiec) | Clustering test (Christoffersen) |
|---|---|---|---|---|
| Past returns | 49 | 35 | fails, p = 0.03 | fails, p = 0.005 |
| Past returns scaled by current volatility | 37 | 35 | passes, p = 0.77 | passes, p = 0.41 |

**Forecasts face the baseline that matters.** Stocks rise in most weeks, so "it'll go up" was right 55.3% of the time. Over 50,220 five-day calls (2013 to 2022), logistic regression got 54.8% and gradient boosting 53.4%. Neither beat the baseline, and the app says so. The test suite also plants a real signal and checks that the evaluator finds it, so a "no" here means something.

**No peeking.** Models train only on earlier years, and the last five days before each test year are dropped because their labels reach into it. Error ranges use a block bootstrap, since neighbouring days share outcomes.

## Limits

- The bundled companies all survived to 2022, which flatters past returns.
- Portfolios are rebalanced daily with no cost, except in the forecast test, which charges 0.1% per trade.
- For learning, not investment advice.

## Files

`drawdown/risk.py` risk maths, `drawdown/forecast.py` the walk-forward test, `app.py` the web app. Run tests with `pytest`.

Bundled prices come from the [skfolio](https://github.com/skfolio/skfolio) project (BSD-3-Clause).
