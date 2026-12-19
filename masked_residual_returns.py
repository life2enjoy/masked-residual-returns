"""Return decomposition and daily cross-sectional masking scores."""

import numpy as np
import pandas as pd


FF6 = ('mkt', 'smb', 'hml', 'rmw', 'cma', 'umd')
FACTOR_RETURNS = dict(zip(FF6, ('mktrf', 'smb', 'hml', 'rmw', 'cma', 'umd')))
SCORE_VARIANTS = (('Linear', 'lin'), ('Quadratic', ''))
MODELS = {
    'M1': 'CAPM',
    'M2': 'FF6',
    'M3': 'CAPM + industry',
    'M4': 'FF6 + industry',
}
RISK_CONTROLS = {
    'M1': (['b_capm_mkt'], False),
    'M2': ([f'b_ff6_{factor}' for factor in FF6], False),
    'M3': (['b_capm_mkt'], True),
    'M4': ([f'b_ff6_{factor}' for factor in FF6], True),
}


def decompose_returns(panel, factor_returns):
    """Split excess returns into common and residual components under each model."""
    panel = panel.copy()
    for model, family, factors in [('M1', 'capm', ('mkt',)), ('M2', 'ff6', FF6)]:
        common = sum(
            panel[f'b_{family}_{factor}'] * panel['d'].map(factor_returns[family, FACTOR_RETURNS[factor]])
            for factor in factors
        )
        panel[f'F_{model}'] = common
        panel[f'eps_{model}'] = panel['rx'] - common

    weight = np.sqrt(panel['cap_lag'])
    date_industry = [panel['d'], panel['industry']]
    weight_sum = weight.groupby(date_industry).transform('sum')
    for base, model in [('M1', 'M3'), ('M2', 'M4')]:
        residual = panel[f'eps_{base}']
        industry = (residual * weight).groupby(date_industry).transform('sum') / weight_sum
        panel[f'F_{model}'] = panel[f'F_{base}'] + industry
        panel[f'eps_{model}'] = residual - industry

    return panel


def masking(common, residual):
    """Return the fraction offset and signed linear and quadratic masking scores."""
    magnitude = np.abs(residual)
    opposite = np.sign(common) * np.sign(residual) < 0
    hidden = np.where(opposite, np.minimum(np.abs(common), magnitude), 0.0)
    ratio = np.divide(hidden, magnitude, out=np.zeros_like(hidden), where=magnitude > 0)
    return ratio, np.sign(residual) * hidden, ratio * residual * magnitude


def zscore(values):
    deviation = values.std()
    if deviation == 0:
        return values * 0.0
    return ((values - values.mean()) / deviation).clip(-3, 3)


def neutralize(day, score, residual_controls, model):
    """Remove the score's cross-sectional exposure to risk and residual controls."""
    exposures, use_industry = RISK_CONTROLS[model]
    controls = [np.ones(len(day)), day[exposures + residual_controls].to_numpy()]
    if use_industry:
        controls.append(pd.get_dummies(day['industry'], drop_first=True, dtype=float).to_numpy())
    design = np.column_stack(controls)
    values = day[score].to_numpy()
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    fitted = np.einsum('ij,j->i', design, coefficients)
    return zscore(pd.Series(values - fitted, index=day.index))


def daily_neutralize(panel, score, residual_controls, model):
    return panel.groupby('d', group_keys=False).apply(
        neutralize, score=score, residual_controls=residual_controls, model=model,
        include_groups=False,
    )


def build_scores(panel):
    """Calculate both masking scores and a benchmark without residual controls."""
    panel = panel.copy()
    for model in MODELS:
        common, residual = panel[f'F_{model}'], panel[f'eps_{model}']
        ratio, linear, quadratic = masking(common, residual)
        panel[f'C_{model}'] = ratio
        residual_controls = [f'epsz_{model}', f'eps2z_{model}']
        panel[residual_controls[0]] = residual.groupby(panel['d']).transform(zscore).fillna(0.0)
        signed_square = np.sign(residual) * residual**2
        panel[residual_controls[1]] = signed_square.groupby(panel['d']).transform(zscore).fillna(0.0)

        for (_, suffix), score in zip(SCORE_VARIANTS, (linear, quadratic)):
            raw = f'raw{suffix}_{model}'
            panel[raw] = pd.Series(score, index=panel.index).groupby(panel['d']).transform(zscore)
            panel[f'neu{suffix}_{model}'] = daily_neutralize(panel, raw, residual_controls, model)

    panel['neu0_M4'] = daily_neutralize(panel, 'raw_M4', [], 'M4')
    return panel


def industry_control_scores(panel):
    """Vary industry dummies while keeping each score's return decomposition fixed."""
    scores = {
        'neu1_M4': daily_neutralize(panel, 'raw_M4', ['epsz_M4', 'eps2z_M4'], 'M2'),
    }
    for _, suffix in SCORE_VARIANTS:
        scores[f'neuind{suffix}_M2'] = daily_neutralize(
            panel, f'raw{suffix}_M2', ['epsz_M2', 'eps2z_M2'], 'M4',
        )
    return pd.DataFrame(scores, index=panel.index)
