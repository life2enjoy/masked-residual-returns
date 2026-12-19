"""Forward returns, portfolio simulation, and backtest statistics."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class ReturnMatrices:
    total: pd.DataFrame
    intraday: pd.DataFrame
    hedged: pd.DataFrame
    intraday_hedged: pd.DataFrame
    volatility: pd.DataFrame
    delisting: pd.DataFrame


def wide(panel, column):
    return panel.pivot(index='d', columns='secid', values=column)


def prepare_returns(panel):
    total = wide(panel, 'ret')
    intraday = wide(panel, 'close') / wide(panel, 'open') - 1
    hedged = wide(panel, 'eps_M2')
    # Approximate the intraday hedge by removing the overnight gap from the daily residual.
    intraday_hedged = hedged - (total - intraday)
    volatility = hedged.rolling(60, min_periods=40).std()

    delisting = pd.DataFrame(0.0, index=total.index, columns=total.columns)
    for asset, last_day in panel.groupby('secid')['d'].max().items():
        next_day = total.index.searchsorted(last_day, side='right')
        if next_day < len(total.index):
            delisting.loc[total.index[next_day], asset] = -0.30

    return ReturnMatrices(total, intraday, hedged, intraday_hedged, volatility, delisting)


def forward_return(returns, horizon):
    """Align the next-open-to-exit hedged return with its signal date."""
    result = returns.intraday_hedged.shift(-1)
    for session in range(2, horizon + 1):
        result = result + returns.hedged.shift(-session)
    return result


def daily_rank_ic(score, forward):
    complete = score.notna() & forward.notna()
    ic = score.where(complete).corrwith(forward.where(complete), axis=1, method='spearman')
    return ic[complete.sum(axis=1) >= 50]


def within_period(index, period, dates=None, horizon=0):
    start, end = map(pd.Timestamp, period)
    if horizon:
        # The forward window must finish inside the evaluation period.
        position = dates.searchsorted(end, side='right') - horizon - 1
        if position < 0:
            return (index >= start) & (index < start)
        end = dates[position]
    return (index >= start) & (index <= end)


def ic_statistics(ic, period, dates, horizon):
    sample = ic.loc[within_period(ic.index, period, dates, horizon)].dropna()
    if len(sample) < 2:
        return float('nan'), float('nan')
    fit = sm.OLS(sample.to_numpy(), np.ones(len(sample))).fit(
        cov_type='HAC', cov_kwds={'maxlags': max(horizon - 1, 1)},
    )
    return fit.params[0], fit.tvalues[0]


def rank_ic_summary(score, forward, period, horizon):
    """Summarize daily Rank IC with dates aligned to the forward return window."""
    ic = daily_rank_ic(score, forward)
    return ic_statistics(ic, period, forward.index, horizon)


def portfolio_weights(scores, volatility=None):
    scaled = scores if volatility is None else scores / volatility.where(volatility > 0)
    centered = scaled.sub(scaled.mean(axis=1), axis=0)
    gross = centered.abs().sum(axis=1)
    return centered.div(gross.where(gross > 0), axis=0).fillna(0.0)


def simulate(scores, returns, horizon, period, risk_weighted=False, delisting_stress=False):
    """Enter each vintage at the next open and average the overlapping positions."""
    signals = scores.copy()
    signals.loc[~within_period(signals.index, period)] = 0.0
    weights = portfolio_weights(signals, returns.volatility if risk_weighted else None)
    total = pd.Series(0.0, index=weights.index)
    hedged = pd.Series(0.0, index=weights.index)
    held = pd.DataFrame(0.0, index=weights.index, columns=weights.columns)
    missing_return = returns.delisting if delisting_stress else 0.0

    for age in range(horizon):
        vintage = weights.shift(1 + age, fill_value=0.0) / horizon
        total_returns = returns.intraday if age == 0 else returns.total
        hedged_returns = returns.intraday_hedged if age == 0 else returns.hedged
        total += (vintage * total_returns.fillna(missing_return)).sum(axis=1)
        hedged += (vintage * hedged_returns.fillna(missing_return)).sum(axis=1)
        held += vintage

    gross = held.abs().sum(axis=1)
    scale = (1 / gross.where(gross > 0)).fillna(0.0)
    held = held.mul(scale, axis=0)
    drifted = held.shift(1) * (1 + returns.total.fillna(0.0).shift(1))
    turnover = (held - drifted.fillna(0.0)).abs().sum(axis=1)
    book = pd.DataFrame({
        'total': total * scale,
        'hedged': hedged * scale,
        'turnover': turnover,
        'gross': held.abs().sum(axis=1),
    })
    return book, held


def performance(book, period, column='total', cost_bp=0.0):
    book = book.loc[within_period(book.index, period) & book['gross'].gt(0)]
    returns = book[column] - cost_bp / 10_000 * book['turnover']
    annual_return = returns.mean() * 252
    annual_volatility = returns.std() * np.sqrt(252)
    equity = (1 + returns).cumprod()
    turnover = book['turnover'].mean()
    return {
        'annual_return_pct': annual_return * 100,
        'annual_volatility_pct': annual_volatility * 100,
        'sharpe': annual_return / annual_volatility if annual_volatility > 0 else float('nan'),
        'max_drawdown_pct': (equity / equity.cummax().clip(lower=1.0) - 1).min() * 100,
        'daily_turnover_pct': turnover * 100,
        'break_even_bp': book[column].mean() * 10_000 / turnover if turnover > 0 else float('nan'),
    }


def factor_attribution(book, period, factor_returns):
    active = within_period(book.index, period) & book['gross'].gt(0)
    returns = book.loc[active, 'total']
    rows = {}
    for model in factor_returns.columns.get_level_values(0).unique():
        factors = factor_returns[model].reindex(returns.index)
        design = sm.add_constant(factors)
        fit = sm.OLS(returns, design).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
        rows[model.upper()] = {
            'Alpha (ann. %)': fit.params['const'] * 252 * 100,
            'Alpha t-stat': fit.tvalues['const'],
            'R²': fit.rsquared,
            **{f'β_{factor}': fit.params[factor] for factor in factors.columns},
        }
    return pd.DataFrame.from_dict(rows, orient='index')


def reversal_attribution(book, benchmark, period, horizon):
    active = within_period(book.index, period) & book['gross'].gt(0)
    design = sm.add_constant(benchmark.loc[active, 'hedged'])
    fit = sm.OLS(book.loc[active, 'hedged'], design).fit(
        cov_type='HAC', cov_kwds={'maxlags': horizon},
    )
    return {
        'Reversal beta': fit.params['hedged'],
        'Reversal t-stat': fit.tvalues['hedged'],
        'Intercept (bp/day)': fit.params['const'] * 10_000,
        'R²': fit.rsquared,
    }
