"""In-sample comparisons from the course study, runnable on synthetic data."""

import numpy as np
import pandas as pd

from backtest import performance, rank_ic_summary, simulate, wide, within_period
from masked_residual_returns import FF6, MODELS, SCORE_VARIANTS, industry_control_scores


def common_component_comparison(panel, returns, forward, period, horizon):
    """Compare both scores across all four return decompositions and matched risk controls."""
    rows = {}
    for model, name in MODELS.items():
        for label, suffix in SCORE_VARIANTS:
            score = wide(panel, f'neu{suffix}_{model}')
            mean, t_stat = rank_ic_summary(score, forward, period, horizon)
            book, _ = simulate(score, returns, horizon, period, risk_weighted=True)
            rows[(name, label)] = {
                'Mean Rank IC': mean,
                'IC HAC t-stat': t_stat,
                'Inverse-volatility gross Sharpe': performance(book, period)['sharpe'],
            }
    return pd.DataFrame.from_dict(rows, orient='index')


def industry_diagnostics(panel, returns, forward, period, horizon):
    """Separate industry reversal exposure from masking within the FF6 residual."""
    panel = panel.join(industry_control_scores(panel))
    panel['industry_component'] = panel['F_M4'] - panel['F_M2']
    daily = panel.loc[within_period(pd.DatetimeIndex(panel['d']), period)].groupby(['d', 'industry'])
    variants = [
        ('FF6 + industry', 'Quadratic', 'neu1_M4', 'neu_M4'),
        ('FF6', 'Linear', 'neulin_M2', 'neuindlin_M2'),
        ('FF6', 'Quadratic', 'neu_M2', 'neuind_M2'),
    ]

    reversal_rows = {}
    control_rows = {}
    for model, label, before, after in variants:
        # Industry returns are constant within each day and industry after decomposition.
        aggregated = daily.agg(score=(before, 'mean'), industry_return=('industry_component', 'first'))
        correlation = aggregated.groupby(level='d').apply(lambda day: day['score'].corr(day['industry_return']))
        correlation = correlation.dropna()
        reversal_rows[(model, label)] = {
            'Mean daily correlation': correlation.mean(),
            'Days with negative correlation (%)': correlation.lt(0).mean() * 100,
        }

        for treatment, column in [('No industry dummies', before), ('With industry dummies', after)]:
            score = wide(panel, column)
            mean, t_stat = rank_ic_summary(score, forward, period, horizon)
            score_book, _ = simulate(score, returns, horizon, period)
            risk_book, _ = simulate(score, returns, horizon, period, risk_weighted=True)
            control_rows[(model, label, treatment)] = {
                'Mean |industry score|': daily[column].mean().abs().mean(),
                'Mean Rank IC': mean,
                'IC HAC t-stat': t_stat,
                'Score-weighted gross Sharpe': performance(score_book, period)['sharpe'],
                'Inverse-volatility gross Sharpe': performance(risk_book, period)['sharpe'],
            }
    return (pd.DataFrame.from_dict(reversal_rows, orient='index'),
            pd.DataFrame.from_dict(control_rows, orient='index'))


def quintile_returns(score, forward, period, horizon):
    """Average hedged forward returns by daily score quintile."""
    valid = score.notna() & forward.notna()
    ranks = score.where(valid).rank(axis=1, pct=True)
    quintile = np.ceil(ranks * 5)
    averages = pd.DataFrame({f'Q{i}': forward.where(quintile.eq(i)).mean(axis=1) for i in range(1, 6)})
    averages['Q5 − Q1'] = averages['Q5'] - averages['Q1']
    in_sample = within_period(averages.index, period, score.index, horizon)
    return averages.loc[in_sample].mean().mul(10_000).to_frame('Mean hedged forward return (bp)')


def portfolio_exposures(panel, holdings, period):
    """Measure realized factor exposures and concentration after portfolio construction."""
    betas = {factor: wide(panel, f'b_ff6_{factor}') for factor in FF6}
    summary = {}
    exposures = {}
    for label, weights in holdings.items():
        active = within_period(weights.index, period) & weights.abs().sum(axis=1).gt(0)
        held = weights.loc[active]
        summary[label] = {
            'Mean net exposure': held.sum(axis=1).mean(),
            'Effective N': (1 / held.pow(2).sum(axis=1)).mean(),
            'Mean assets held': held.ne(0).sum(axis=1).mean(),
        }
        loadings = pd.DataFrame({factor: (held * beta.loc[active]).sum(axis=1) for factor, beta in betas.items()})
        exposures[label] = pd.DataFrame({'Mean exposure': loadings.mean(), 'Max |exposure|': loadings.abs().max()})
    return pd.DataFrame.from_dict(summary, orient='index'), pd.concat(exposures)
