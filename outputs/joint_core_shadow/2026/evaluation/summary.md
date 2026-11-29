# 2026 Baseline vs Joint-Core Shadow Evaluation

**Research only. This report cannot alter the operational weekly board, weekly picks, thresholds, or official prospective ledger.**

Protocol: `joint-core-eval-2026.2`  
Challenger: `joint-core-weather-context-hgb-v0.1`  
Prospective signal: **PROSPECTIVE_MAE_FAVORABLE_UNCERTAIN**  
Graded paired joint-core-ready games: **648**

## Primary paired model metric

- Baseline MAE: **12.559** points
- Challenger MAE: **12.447** points
- Challenger minus baseline MAE: **-0.112** points (negative is better)
- 95% paired bootstrap interval: **[-0.252, +0.029]**

## Decision-support diagnostics

- Status disagreements: **25**
- Qualifier disagreements: **12**
- Scorable status migrations: **25**
- Status-migration accuracy: **0.640**

## Qualifier economics (supporting evidence)

- Baseline: 4-9-0, ROI -0.413, avg CLV -0.083
- Challenger: 3-10-0, ROI -0.559, avg CLV +0.250

## Interpretation guardrail

The paired MAE comparison is primary. ROI, hit rate, CLV, weekly splits, and individual disagreement games are secondary evidence. No result here changes 2026 production automatically; any 2027 consideration requires a separate versioned decision after the predeclared reviews.