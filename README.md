# Lighter strategy lab

An offline extract from a perpetual markets research bot. It implements a rule-based interpretation of The Composite Trader framework, with candle patterns, range structure, setup scoring and simulated trade metrics.

## Follow one scan

1. [Market structure](strategy/structure.py) identifies swings from higher-timeframe candles.
2. [Range analysis](strategy/ranges.py) tracks deviations and checks equilibrium.
3. [Pattern models](strategy/models.py) produce candidates for the [scoring rules](strategy/filters.py).
4. [The engine](strategy/engine.py) checks lower-timeframe confirmation and returns scored setups.

[Metrics](backtest/metrics.py) summarize supplied trade results, including drawdown in risk units. The module does not fetch trades. [Risk utilities](risk) include a sizing calculator and a local halt flag.

## Reproduce the tests

From the repository root with Python 3.12 and pytest installed, run the following.

```sh
python -m pytest -q
```

The [103 tests](tests) use constructed data to exercise candle rules, ranges, models, cycle calculations, filters, sizing, halt behavior and metrics. They do not measure returns or show that the rules reproduce a discretionary trader’s decisions.

No exchange credentials, order router, live market feed, private configuration or trading history are included.
