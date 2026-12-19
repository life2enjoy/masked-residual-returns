"""Run the masked residual return study on synthetic data."""

import argparse
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import pandas as pd

from backtest import (
    daily_rank_ic,
    factor_attribution,
    forward_return,
    ic_statistics,
    performance,
    prepare_returns,
    rank_ic_summary,
    reversal_attribution,
    simulate,
    wide,
    within_period,
)
from masked_residual_returns import SCORE_VARIANTS, build_scores, decompose_returns
from research_diagnostics import (
    common_component_comparison,
    industry_diagnostics,
    portfolio_exposures,
    quintile_returns,
)
from synthetic_data import generate_market


IN_SAMPLE = ('2018-05-01', '2018-12-31')
OUT_OF_SAMPLE = ('2019-01-01', '2019-12-31')
PERIODS = {'In-sample': IN_SAMPLE, 'Out-of-sample': OUT_OF_SAMPLE}
HORIZONS = (1, 3, 5, 10)
HOLDING_DAYS = 5
FINAL_SCORE = 'neu_M4'
COST_BP = 3
REVERSAL_STRESS = 0.15
WEIGHTINGS = {'Score weighted': False, 'Inverse-volatility weighted': True}


def print_table(title, table, decimals=3):
    print(f'\n{title}\n{table.to_string(float_format=lambda value: f"{value:.{decimals}f}")}')


def signal_diagnostics(panel, returns):
    dates = returns.total.index
    forwards = {horizon: forward_return(returns, horizon) for horizon in HORIZONS}
    grid = {}
    for name, suffix in SCORE_VARIANTS:
        score = wide(panel, f'neu{suffix}_M4')
        for horizon, forward in forwards.items():
            grid[(name, horizon)] = rank_ic_summary(score, forward, IN_SAMPLE, horizon)
    columns = ['Mean Rank IC', 'HAC t-stat']
    grid = pd.DataFrame.from_dict(grid, orient='index', columns=columns)
    grid.index = pd.MultiIndex.from_tuples(grid.index, names=['Score', 'Sessions'])
    print_table('In-sample score and horizon grid', grid, decimals=4)

    positive = grid.loc[grid['Mean Rank IC'] > 0]
    if not positive.empty:
        score, horizon = positive['HAC t-stat'].idxmax()
        print(f'Synthetic in-sample winner: {score}, {horizon} sessions')

    forward = forwards[HOLDING_DAYS]
    final_ic = daily_rank_ic(wide(panel, FINAL_SCORE), forward)
    fixed = {name: ic_statistics(final_ic, period, dates, HOLDING_DAYS) for name, period in PERIODS.items()}
    print_table('Fixed quadratic score, 5 sessions', pd.DataFrame.from_dict(fixed, orient='index', columns=columns), 4)

    comparison = common_component_comparison(panel, returns, forward, IN_SAMPLE, HOLDING_DAYS)
    print_table('In-sample comparison across common-component models', comparison, 4)
    industry_reversal, industry_controls = industry_diagnostics(panel, returns, forward, IN_SAMPLE, HOLDING_DAYS)
    print_table('Industry score versus same-day industry return | before industry dummies', industry_reversal)
    print_table('Industry-dummy checks | in-sample', industry_controls, 4)
    quintiles = quintile_returns(wide(panel, FINAL_SCORE), forward, IN_SAMPLE, HOLDING_DAYS)
    print_table('Final score by quintile | in-sample', quintiles)


def evaluate_books(panel, returns, factors):
    score = wide(panel, FINAL_SCORE)
    books = {}
    rows = {}
    attributions = {}
    in_sample_holdings = {}
    for segment, period in PERIODS.items():
        books[segment] = {}
        for label, risk_weighted in WEIGHTINGS.items():
            book, held = simulate(score, returns, HOLDING_DAYS, period, risk_weighted=risk_weighted)
            stress, _ = simulate(
                score, returns, HOLDING_DAYS, period, risk_weighted=risk_weighted, delisting_stress=True,
            )
            books[segment][label] = book
            if segment == 'In-sample':
                in_sample_holdings[f'Quadratic | {label}'] = held
            gross = performance(book, period)
            net = performance(book, period, cost_bp=COST_BP)
            rows[(segment, label)] = {
                'Gross ann. return (%)': gross['annual_return_pct'],
                'Gross ann. volatility (%)': gross['annual_volatility_pct'],
                'Net ann. return (%)': net['annual_return_pct'],
                'Gross Sharpe': gross['sharpe'],
                'Net Sharpe': net['sharpe'],
                'Net max drawdown (%)': net['max_drawdown_pct'],
                'Hedged Sharpe': performance(book, period, column='hedged')['sharpe'],
                'Daily turnover (%)': gross['daily_turnover_pct'],
                'Break-even cost (bp)': gross['break_even_bp'],
                'Stressed net Sharpe': performance(stress, period, cost_bp=COST_BP)['sharpe'],
            }
            attributions[(segment, label)] = factor_attribution(book, period, factors)

    print_table('Portfolio performance | 3 bp per dollar traded', pd.DataFrame.from_dict(rows, orient='index'))
    print_table('Factor attribution | CAPM, FF3, FF5, FF6', pd.concat(attributions))
    _, linear = simulate(wide(panel, 'neulin_M4'), returns, HOLDING_DAYS, IN_SAMPLE)
    in_sample_holdings['Linear | Score weighted'] = linear
    concentration, exposures = portfolio_exposures(panel, in_sample_holdings, IN_SAMPLE)
    print_table('Portfolio concentration and net exposure | in-sample', concentration)
    print_table('Realized FF6 exposures | in-sample', exposures, 4)
    return books


def reversal_diagnostics(panel, returns):
    reversal = -wide(panel, 'epsz_M4')
    benchmark, _ = simulate(reversal, returns, HOLDING_DAYS, IN_SAMPLE)
    rows = {}
    for label, column in [('Without residual controls', 'neu0_M4'), ('With residual controls', FINAL_SCORE)]:
        book, _ = simulate(wide(panel, column), returns, HOLDING_DAYS, IN_SAMPLE)
        rows[label] = reversal_attribution(book, benchmark, IN_SAMPLE, HOLDING_DAYS)
    return pd.DataFrame.from_dict(rows, orient='index'), performance(benchmark, IN_SAMPLE, column='hedged')


def save_chart(books, destination):
    fig = Figure(figsize=(10.5, 3.6), layout='constrained')
    axes = fig.subplots(1, 2, sharey=True)
    colors = dict(zip(WEIGHTINGS, ('#1b548b', '#8a4728')))
    for ax, (segment, period) in zip(axes, PERIODS.items()):
        for label, book in books[segment].items():
            book = book.loc[within_period(book.index, period)]
            gross = book['total']
            net = gross - COST_BP / 10_000 * book['turnover']
            ax.plot((1 + gross).cumprod() - 1, color=colors[label], label=label)
            ax.plot((1 + net).cumprod() - 1, '--', color=colors[label], label=f'{label}, net')
        ax.axhline(0, color='#8d98a3', linewidth=0.8, zorder=0)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis='y', color='#dce1e7', linewidth=0.6)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(segment, loc='left', fontweight='bold')
        ax.tick_params(axis='x', labelrotation=22)
    axes[0].set_ylabel('Cumulative return')
    axes[1].legend(frameon=False, fontsize=7)
    fig.suptitle('Masked Residual Returns | Synthetic Backtest', x=0.02, ha='left', fontweight='bold')
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, facecolor='white')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--figure', type=Path, default=Path('outputs/synthetic_backtest.png'),
        help='path for the synthetic cumulative return figure',
    )
    args = parser.parse_args()

    panel, factors = generate_market()
    panel = build_scores(decompose_returns(panel, factors))
    returns = prepare_returns(panel)
    print(f'Synthetic sample: {panel["secid"].nunique()} assets, {len(returns.total)} sessions')
    signal_diagnostics(panel, returns)
    books = evaluate_books(panel, returns, factors)

    stressed, stressed_factors = generate_market(reversal_strength=REVERSAL_STRESS)
    stressed = build_scores(decompose_returns(stressed, stressed_factors))
    scenarios = {
        'Independent innovations': (panel, returns),
        'Planted residual reversal': (stressed, prepare_returns(stressed)),
    }
    comparisons = {}
    for scenario, (scenario_panel, scenario_returns) in scenarios.items():
        comparison, benchmark = reversal_diagnostics(scenario_panel, scenario_returns)
        comparisons[scenario] = comparison
        print(f'\n{scenario} | Residual reversal benchmark gross hedged Sharpe: {benchmark["sharpe"]:.3f}')
    print_table('Residual reversal overlap | in-sample', pd.concat(comparisons))

    save_chart(books, args.figure)
    print(f'\nSaved synthetic figure to {args.figure}')


if __name__ == '__main__':
    main()
