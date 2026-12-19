# Masked Residual Returns

[English](README.md) · 한국어

**시장·스타일·산업 요인에 가려진 종목 고유 수익률은 이후 주가에 반영되는가?**

기업에 호재가 있어도 같은 날 산업 전체가 하락하면 그 기업의 주가는 거의 움직이지 않을 수 있다. 투자자가 눈에 띄는 가격 변동에 더 주목한다면, 이렇게 가려진 종목 고유 충격에는 반응이 늦을 수 있다. 이후 수익률이 가려졌던 `residual return`의 방향으로 움직이는지 검정했다. Residual은 종목 고유 정보의 대용치이며, 백테스트에서 관측하는 것은 이후 가격 움직임이다.

[Run Script](run_backtest.py) · [Signal Construction](masked_residual_returns.py) · [Backtest](backtest.py) · [Research Diagnostics](research_diagnostics.py) · [Synthetic Data Generator](synthetic_data.py)

## Return Decomposition and Scoring

일별 초과수익률을 공통 성분 **F**와 종목 고유 residual **ε**로 나눈다. 주 모형의 공통 성분은 전일 FF6 `factor exposure`와 당일 팩터 수익률을 곱해 더한 값에 당일 `industry component`를 합한 것이다. 산업 성분은 해당 종목 자신을 포함한 같은 산업의 FF6 residual을 전일 시가총액의 제곱근으로 가중해 구한다.

**F**와 **ε**의 부호가 반대이면 `masking ratio` **C**는 `min(|F|, |ε|) / |ε|`이다. 부호가 같거나 residual이 0이면 **C**도 0이다. 예를 들어 공통 성분이 −1.2%, residual이 +2.0%라면 관측 초과수익률은 +0.8%이고 residual의 60%가 가려진다.

| Score | Formula | Economic Interpretation |
| --- | --- | --- |
| Linear | `C × ε` | 공통 성분에 상쇄된 residual의 크기를 원래 부호와 함께 반영한다. |
| Quadratic | `C × ε × abs(ε)` | 같은 비율로 가려졌더라도 종목 고유 충격이 컸던 경우에 더 큰 비중을 준다. Masking ratio가 같고 residual이 두 배가 되면 linear score는 두 배, quadratic score는 네 배가 된다. |

매일 raw score를 표준화하고 ±3에서 자른 뒤, `factor exposure`, `industry dummies`, `ε`, `ε × abs(ε)`에 회귀한다. 회귀 residual을 다시 표준화하고 같은 범위로 자른다. 당일 residual의 크기와 부호를 통제해, 비슷한 충격을 받은 종목 중 얼마나 가려졌는지 비교한다.

## Robustness Checks

| Check | Comparison |
| --- | --- |
| Score and Holding Period | Linear score와 quadratic score에 **1·3·5·10거래일**을 각각 적용한다. `in-sample` 평균 Spearman `Rank IC`가 양수인 조합 중 Newey–West t-statistic이 가장 큰 조합을 선택한다. 기말 분석에서는 **FF6 + industry quadratic score**를 **5거래일** 보유하는 설정을 골라 `out-of-sample`에 적용했다. |
| Stock-Level Residual Reversal | Residual의 선형항과 부호를 보존한 제곱항을 넣기 전후를 비교한다. `Factor-hedged` 포트폴리오 수익률을 같은 5거래일 보유 기간의 `residual reversal` benchmark에 회귀한다. |
| Industry Reversal | **FF6 + industry** 수익률 분해와 종목 residual 통제는 그대로 두고 `industry dummies`만 뺀다. 산업별 평균 score와 당일 산업 수익률을 비교해 당일 하락한 산업을 매수하는 경향이 생기는지 확인한다. `Industry dummies`를 다시 넣고 `Rank IC`와 포트폴리오 Sharpe를 비교한다. |
| Industry-Level Masking | **FF6만** 사용하면 산업 움직임이 residual에 남을 수 있다. 수익률 분해를 바꾸지 않고 `industry dummies`를 추가해, 산업 간 차이를 통제하기 전후로 score와 `Rank IC`가 어떻게 달라지는지 본다. |
| Common-Component Models | **CAPM**, **FF6**, **CAPM + industry**, **FF6 + industry** 각각의 `risk controls`를 적용해 linear score와 quadratic score를 비교한다. `Rank IC`와 `inverse-volatility weighting`을 적용한 포트폴리오의 비용 전 Sharpe를 확인한다. |
| Portfolio Diagnostics | `Score quintile`별 이후 `factor-hedged return`을 비교하고, 실제 보유 비중의 FF6 exposure, `net exposure`, `effective number of holdings`를 계산한다. `Factor attribution`에서는 포트폴리오 수익률을 CAPM, FF3, FF5, FF6에 각각 회귀한다. |

산업 통제와 대안 모형 비교는 `in-sample`에서 수행했다. 백테스트에서는 다음 거래일 시가에 `dollar-neutral long/short`로 진입하고, 보유 기간이 겹치는 일별 포트폴리오를 합쳐 `gross exposure`를 1로 맞춘다. Score를 그대로 가중하는 방식과 최근 60거래일 FF6 residual 변동성으로 나눠 가중하는 방식을 비교했다. 기말 분석에서는 `out-of-sample` 검정 근거가 충분하지 않았고 거래비용을 반영하자 비용 전 수익이 사라졌다.

## Prior Research

- **Short-term residual reversal.** Blitz, Huij, Lansdorp, Verbeek(2013)은 공통 팩터 노출을 제거한 종목 수익률로 단기 역전 전략을 구성했다. 이 프로젝트에서는 그 접근을 참고해 당일 residual과 반대 방향으로 포지션을 잡는 5거래일 benchmark를 만들고, masking 포트폴리오에 해당 역전 노출이 얼마나 남는지 측정했다. *Journal of Financial Markets, 16*(3), 477–504. [논문](https://doi.org/10.1016/j.finmar.2012.10.005)
- **Residual momentum.** Blitz, Huij, Martens(2011)은 Fama–French 3-factor model의 residual로 종목을 순위화했을 때 모멘텀 전략의 팩터 노출이 줄어드는지 연구했다. 팩터로 설명되는 움직임과 종목 고유 움직임을 분리하는 접근의 관련 문헌이다. *Journal of Empirical Finance, 18*(3), 506–521. [논문](https://doi.org/10.1016/j.jempfin.2011.01.003)

## Simulation Results

### Stock-Level Residual Reversal

`Residual reversal`은 직전 `residual return`이 음수인 종목을 사고 양수인 종목을 판다. 0이 아닌 raw masking score는 당일 residual과 부호가 같아서, residual 크기를 통제하기 전에는 이 전략의 반대 방향에 노출될 수 있다.

두 설정에서 `factor-hedged` 포트폴리오 수익률을 같은 보유 기간의 `residual reversal` 포트폴리오 수익률에 회귀했다. 기본 설정에서는 종목별 충격을 날짜마다 독립적으로 생성했다. 두 번째 설정에서는 전날 종목 고유 충격의 15%를 다음 날 수익률에서 빼 `short-term reversal`을 구현했다. 두 설정 모두 masking 이후의 수익률 예측 효과는 따로 넣지 않았다.

| Scenario | Residual Controls | Reversal Beta | Regression R² |
| --- | --- | ---: | ---: |
| Independent Shocks | Off | −0.676 | 48.8% |
| Independent Shocks | On | +0.037 | 0.2% |
| Simulated Short-Term Reversal | Off | −0.650 | 46.3% |
| Simulated Short-Term Reversal | On | +0.017 | &lt;0.1% |

독립 충격만으로도 두 포트폴리오가 같은 입력을 반대 방향으로 사용하면서 수익률에 음의 상관이 생길 수 있다. 두 시나리오 모두 당일 residual의 선형항과 부호를 보존한 제곱항을 통제한 뒤 beta와 R²가 0에 가까워졌다. 기본 시나리오에서 최종 score의 `out-of-sample Rank IC`는 −0.0021이었다. 이 실험은 통제가 의도대로 작동하는지 보여준다.

### Industry Reversal and Industry-Level Masking

기본 설정에서 **FF6 + industry** quadratic score를 만들 때 `industry dummies`를 빼면 산업별 평균 score와 당일 산업 수익률의 일별 상관계수는 평균 **−0.826**이었다. `Industry dummies`를 넣자 산업별 평균 score의 절댓값은 평균 **0.4437에서 0.0053**으로 줄었다. **FF6만** 사용하면 `industry dummies` 적용 전 상관은 linear score에서 **+0.008**, quadratic score에서 **−0.011**이었다. 첫 비교는 공통 성분에 들어간 산업 움직임이 `reversal` 노출로 이어지는지, 두 번째 비교는 residual에 남은 산업 움직임이 신호에 기여하는지를 점검한다.

![Synthetic cumulative returns for score-weighted and inverse-volatility-weighted portfolios before and after trading costs](figures/synthetic_backtest.png)

## Run the Backtest

Python 3.9.6과 `requirements.txt`에 명시된 패키지 버전에서 검증했다. 저장소 최상위 디렉터리에서 실행하면 고정된 seed로 가상의 가격, 산업, 팩터 수익률, `factor exposure`를 생성한다.

```bash
python -m pip install -r requirements.txt
python run_backtest.py
```

`Holding-period grid`, `factor model comparison`, `reversal diagnostics`, `quintile returns`, `portfolio exposures`, 거래비용 차감 전후 성과가 터미널에 출력된다. 그래프는 `outputs/synthetic_backtest.png`에 저장된다.

시가 진입일의 `factor-hedged return`은 일별 FF6 residual에서 overnight return 근사치를 빼 계산한다. 거래비용은 고정 3bp를 적용한다. `Delisting stress test`에서는 마지막 관측일 다음 거래일의 수익률을 −30%로 가정한다.

이 프로젝트는 대학 수업에서 시작했다. 재현에는 합성 데이터를 사용하며, 수업용 라이선스 데이터와 이를 바탕으로 계산한 수치·그래프는 제외했다.
