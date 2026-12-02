# Equity Volatility & VaR Models: GARCH forecasting and regulatory-style VaR backtesting

[![CI](https://github.com/NamrataDatta04/equity-volatility-var-models/actions/workflows/ci.yml/badge.svg)](https://github.com/NamrataDatta04/equity-volatility-var-models/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![SAS](https://img.shields.io/badge/SAS-AUTOREG-informational)

This project compares four daily **Value-at-Risk / Expected Shortfall** models on 20 years of NASDAQ data and 7 years of Tesla data. It shows why the normal-distribution assumption fails and how a **GARCH(1,1) Student-t** model fixes most of it. The GARCH estimator is written from scratch (and cross-checked against the `arch` library). The backtests use the tests that banks and regulators use: Kupiec, Christoffersen and the Basel traffic light.

## The business problem

*Pōhutukawa Asset Management* (a fictional NZ fund manager) runs a US technology equity sleeve. The risk team reports a daily 99% VaR to the investment committee. Their current model, a normal distribution on the last 500 days, kept breaching in volatile markets. They asked:

1. **How wrong is the normal assumption** for tech-stock returns, and where?
2. **Which VaR model should replace it?** Historical simulation, EWMA (RiskMetrics) or GARCH?
3. **Can we trust the model in a crisis?** In 2008 a VaR model needs to adapt within days, not months.

## Key results

**99% one-day VaR, out-of-sample.** Each day's forecast uses only earlier data. GARCH is re-estimated monthly on a 1,000-day window.

| NASDAQ Composite, Dec 2002 – Dec 2018 (4,030 days) | Breaches (expected 40) | Clustered? (Christoffersen p) | Days in Basel red zone | Breaches in GFC (Sep 08 – Mar 09) |
|---|---:|---:|---:|---:|
| Normal, 500 days (current model) | 100 | **yes** (0.000) | 21.5% | 20 |
| Historical simulation, 500 days | 68 | yes (0.033) | 13.9% | 16 |
| EWMA λ = 0.94 | 84 | no (0.38) | 3.8% | 4 |
| **GARCH(1,1)-t** | **68** | **no (0.46)** | **0%** | **5** |

| TSLA, Dec 2018 – Dec 2025 (1,765 days) | Breaches (expected 18) | Kupiec p | Christoffersen p | Avg. VaR |
|---|---:|---:|---:|---:|
| Normal, 500 days | 39 | 0.000 | 0.19 | 9.0% |
| Historical simulation, 500 days | 24 | 0.15 | 0.43 | 10.9% |
| EWMA λ = 0.94 | 33 | 0.001 | 0.27 | 9.0% |
| **GARCH(1,1)-t** | **25** | **0.10** | **0.41** | 10.5% |

What the analysis shows:

- **Normal VaR fails in the way that matters most.** It had 2.5× the expected breaches, and they came in clusters: 20 breaches in the 146 trading days of the 2008–09 crisis, against 1.5 expected. It spent 21% of days in the Basel red zone.
- **GARCH-t is the best of the four.** Its breaches do not cluster, it never entered the red zone, and **its Expected Shortfall is right on average**: the average loss on a breach day is 0.99× the forecast ES, against 1.22× for the normal model. On TSLA it passes both the Kupiec and Christoffersen tests.
- **It still breaches too often on NASDAQ** (1.7% vs 1%, Kupiec rejects). The honest recommendation is GARCH-t plus a stressed-period overlay, not GARCH-t alone.
- **Historical simulation has the right number of breaches on TSLA but reacts too late.** Its 500-day window took months to absorb the 2008 crash (chart below).

![VaR in the GFC](docs/img/var_backtest_gfc.png)

**Why the normal model fails: the data have fat tails and volatility clusters.**

| | NASDAQ 1999–2018 | TSLA 2015–2025 |
|---|---:|---:|
| Annualised vol | 25.3% | 57.6% |
| Excess kurtosis (normal = 0) | 5.4 | 4.4 |
| Days beyond ±4σ: actual vs normal | **28 vs 0.3** | **18 vs 0.2** |
| 1% quantile: actual vs normal | −4.42% vs −3.68% | −9.48% vs −8.31% |
| Ljung-Box on squared returns (p) | < 0.001 | < 0.001 |

At the 1% level the normal model understates the loss by 17% (NASDAQ) and 12% (TSLA). At 5% the two models are close. That is why normal VaR at 95% can look acceptable while 99% VaR fails.

![Fat tails](docs/img/fat_tails.png)

![GARCH volatility](docs/img/garch_vol.png)

**Volatility forecasting and variance swaps.** A GARCH variance forecast reverts to the long-run level at rate (α+β)ʰ. The model gives a fair strike for a one-month variance swap, which can be compared with what was then realised:

| Date | GARCH 1-month fair vol | Realised next 21 days |
|---|---:|---:|
| 30 Nov 2017 (calm) | 12.6% | 9.3% |
| 10 Oct 2008 (crisis) | 60.3% | 75.9% |

![Vol term structure](docs/img/vol_term_structure.png)

Worked desk example (`tests/test_volrisk.py`): with ω = 3×10⁻⁶, α = 0.10, β = 0.85 and current vol of 20% a year:

- the long-run vol is 12.3%;
- the expected daily vol in 20 days is 0.977%;
- a 20-day variance swap struck at 0.02 on a $1m variance notional is worth **$4,039**.

## What's inside

| Area | Implementation |
|---|---|
| Return diagnostics | Moments, Jarque-Bera, Ljung-Box on squared returns, empirical vs normal tail quantiles, Q-Q plot |
| GARCH(1,1) | Own MLE with normal or standardised Student-t errors; variance recursion run as a linear IIR filter (`scipy.signal.lfilter`), so a fit takes < 0.1 s; matches the `arch` package to 3 decimals |
| Forecasting | Multi-step variance forecasts, vol term structure, half-life, long-run vol, variance-swap fair strike and payoff |
| VaR / ES models | Historical simulation, normal, EWMA (RiskMetrics), GARCH-t with closed-form t ES |
| Backtesting | Out-of-sample rolling engine; Kupiec POF, Christoffersen independence and conditional coverage; Basel traffic light over rolling 250-day windows; ES check (loss / ES on breach days) |
| Engineering | Python package (`src/volrisk`), 12 pytest tests (including a cross-check against `arch`), ruff, GitHub Actions CI that re-runs the full analysis; SAS port with PROC AUTOREG |

## Run it

```bash
pip install -e ".[dev]"
pytest -q                        # 12 tests
python scripts/run_analysis.py   # all tables and charts (~30 s)
```

```python
from volrisk import garch, var
from volrisk.returns import load_close, log_returns

r = log_returns(load_close("tsla"))
fit = garch.fit_garch(r.to_numpy(), dist="t")
fit.persistence, fit.vol_term_structure([1, 21, 252])
fc = var.rolling_forecasts(r, level=0.99)
var.backtest(fc, "garch_t")
```

SAS users: [`sas/garch_var_backtest.sas`](sas/garch_var_backtest.sas) runs the diagnostics (PROC UNIVARIATE), the GARCH-t fit (PROC AUTOREG) and a Kupiec test.

## Data and limitations

- **NASDAQ Composite** daily adjusted closes, 1999–2018, are loaded from the dataset bundled with the open-source `arch` package, so nothing is redistributed here. **TSLA** daily closes, 2015–2025, split-adjusted, are in `data/` (public market data).
- These are single-asset VaRs. A multi-asset portfolio would need a correlation model, such as DCC-GARCH or filtered historical simulation across assets.
- The full-sample NASDAQ GARCH-t fit is close to integrated (α+β = 0.9986), so its implied long-run vol (44%) is not reliable. The rolling 1,000-day fits behave better. This is a known weakness of GARCH(1,1) over periods with regime changes.
- Returns are close-to-close. There is no intraday or liquidity adjustment.

## Skills shown

Market risk · Value-at-Risk and Expected Shortfall · VaR backtesting (Kupiec, Christoffersen, Basel traffic light) · GARCH and volatility forecasting · maximum likelihood estimation · fat-tail statistics · variance swaps · time-series analysis · Python (NumPy, SciPy, pandas, arch) · SAS (PROC AUTOREG, UNIVARIATE) · unit testing · CI/CD
