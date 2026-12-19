# Masked Residual Returns

[한국어](README.ko.md)

A Python research pipeline for testing whether stock-specific returns predict subsequent price moves when market, style, and industry movements offset them.

## Research question

A stock can show a muted price move even when its firm-specific return is large. If investors respond less to less visible price moves, the masked residual could predict subsequent returns. The project tests this return pattern while controlling for stock-level and industry reversal. The residual serves as a proxy for stock-specific information.

## Method

1. **Decompose returns.** The main specification applies prior-day FF6 exposures to same-day factor returns and adds an industry component weighted by the square root of prior-day market capitalization. Compare CAPM, FF6, CAPM + industry, and FF6 + industry.
2. **Score masking.** For opposite-signed common return `F` and residual `ε`, the masking ratio is `C = min(abs(F), abs(ε)) / abs(ε)`. Compare the linear score `C × ε` with the quadratic score `C × ε × abs(ε)`. Neutralize daily scores against factor exposures, industry indicators, and linear and signed-quadratic residual terms.
3. **Validate and backtest.** Compare 1-, 3-, 5-, and 10-trading-day horizons using Spearman Rank IC with Newey–West inference. The original study selected the quadratic FF6 + industry score at five days and evaluated that fixed specification out of sample. Dollar-neutral long/short portfolios enter at the next open, compare score and inverse-volatility weighting, and incur 3 bps per dollar traded.
4. **Check alternative explanations.** Use a stock-level residual reversal benchmark and two industry checks. First, drop industry indicators while preserving the FF6 + industry decomposition to measure industry reversal exposure. Second, add them to an FF6-only score to check how much of the signal comes from differences across industries. The script also reports score quintiles, portfolio concentration, and factor attribution.

## Results

In the original equity study, the holdout evidence was inconclusive and transaction costs erased the gross portfolio returns. The numerical results and chart below use simulated data.

| Synthetic diagnostic | Before controls | After controls |
| --- | ---: | ---: |
| Residual reversal beta, independent shocks | −0.676 | +0.037 |
| Residual reversal beta, simulated short-term reversal | −0.650 | +0.017 |
| Mean absolute industry score, FF6 + industry | 0.4437 | 0.0053 |

Without industry indicators, industry-average scores and same-day industry returns had a mean daily correlation of −0.826 in the FF6 + industry simulation. The baseline out-of-sample Rank IC was −0.0021. These results illustrate what the controls remove and how the pipeline behaves on simulated returns.

![Synthetic backtest comparing gross and net cumulative returns for two weighting schemes](figures/synthetic_backtest.png)

## Reproduce

Run from the repository root with Python and the pinned dependencies. The reported results were verified with Python 3.9.6. The script generates the data in memory using a fixed random seed.

```bash
python -m pip install -r requirements.txt
python run_backtest.py
```

The script prints the diagnostic tables and saves the figure to `outputs/synthetic_backtest.png`. Start with [the runner](run_backtest.py), [signal construction](masked_residual_returns.py), or [research diagnostics](research_diagnostics.py).

## References and provenance

- Blitz, Huij, Lansdorp & Verbeek (2013) informed the residual reversal benchmark. [Short-term residual reversal](https://doi.org/10.1016/j.finmar.2012.10.005)
- Blitz, Huij & Martens (2011) provide related context on factor-adjusted stock returns. [Residual momentum](https://doi.org/10.1016/j.jempfin.2011.01.003)

This project began as university coursework. The repository uses simulated data for reproduction. Licensed course data and numerical outputs derived from it are excluded.
