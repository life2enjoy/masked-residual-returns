"""Generate a fictional market panel independently of any course data."""

import numpy as np
import pandas as pd

from masked_residual_returns import FACTOR_RETURNS, FF6


def generate_market(seed=42, reversal_strength=0.0):
    """Return a dated asset panel and daily CAPM, FF3, FF5, and FF6 returns."""
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range('2018-01-02', '2019-12-31')
    n_days, n_assets = len(calendar), 120
    asset_ids = [f'SIM{i:03d}' for i in range(n_assets)]
    industry_ids = np.arange(n_assets) % 12

    factors = rng.normal(
        0, [0.009, 0.005, 0.004, 0.003, 0.003, 0.004], size=(n_days, len(FF6)),
    )
    betas = rng.normal(
        [1, 0, 0, 0, 0, 0], [0.25, 0.45, 0.4, 0.3, 0.3, 0.35], size=(n_assets, len(FF6)),
    )
    reported_betas = betas + rng.normal(0, 0.03, size=(n_days, n_assets, len(FF6)))
    industry_shocks = rng.normal(0, 0.008, size=(n_days, 12))
    innovations = rng.standard_t(6, size=(n_days, n_assets)) * 0.013
    specific_shocks = innovations.copy()
    # An optional negative loading on yesterday's innovation creates short-term reversal.
    specific_shocks[1:] -= reversal_strength * innovations[:-1]
    risk_free = 0.00008
    common = np.einsum('dk,ak->da', factors, betas) + industry_shocks[:, industry_ids]
    returns = common + specific_shocks + risk_free
    overnight = rng.normal(0, 0.004, size=(n_days, n_assets))
    close = np.cumprod(1 + returns, axis=0) * 50
    open_price = close / (1 + returns) * (1 + overnight)

    index = pd.MultiIndex.from_product([calendar, asset_ids], names=['d', 'secid'])
    panel = pd.DataFrame({
        'ret': returns.ravel(),
        'open': open_price.ravel(),
        'close': close.ravel(),
        'cap': (close * rng.lognormal(15, 1, n_assets)).ravel(),
        'industry': np.tile(industry_ids, n_days),
    }, index=index).reset_index()
    beta_cols = [f'b_ff6_{factor}' for factor in FF6]
    panel[beta_cols] = reported_betas.reshape(-1, len(FF6))
    panel['b_capm_mkt'] = panel['b_ff6_mkt']
    beta_cols.append('b_capm_mkt')

    # Remove four fictional assets before the end to exercise the delisting stress test.
    departed = panel['secid'].isin(asset_ids[-4:]) & (panel['d'] > calendar[-60])
    panel = panel.loc[~departed].copy()
    by_asset = panel.groupby('secid')
    panel['cap_lag'] = by_asset['cap'].shift(1)
    panel[beta_cols] = by_asset[beta_cols].shift(1)
    panel['rx'] = panel['ret'] - risk_free
    panel = panel.dropna(subset=['cap_lag', *beta_cols]).reset_index(drop=True)

    factor_frame = pd.DataFrame(factors, index=calendar, columns=list(FACTOR_RETURNS.values()))
    factor_returns = pd.concat({
        'capm': factor_frame.iloc[:, :1],
        'ff3': factor_frame.iloc[:, :3],
        'ff5': factor_frame.iloc[:, :5],
        'ff6': factor_frame,
    }, axis=1)
    return panel, factor_returns
