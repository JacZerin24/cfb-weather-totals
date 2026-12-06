# 2026 Baseline vs Orientation Shadow Evaluation

**Research only. This report cannot alter the operational weekly board or official prospective ledger.**

Protocol: `orientation-eval-2026.3`  
Challenger: `orientation-crosswind-hgb-v0.1`  
Graded paired orientation-ready games: **689**

## Primary paired model metric

- Baseline MAE: **12.523** points
- Challenger MAE: **12.357** points
- Challenger minus baseline MAE: **-0.167** points (negative is better)
- 95% paired bootstrap interval: **[-0.285, -0.046]**

## Decision-support diagnostics

- Status disagreements: **39**
- Qualifier disagreements: **19**
- Scorable status migrations: **39**
- Status-migration accuracy: **0.513**

## Qualifier economics (supporting evidence)

- Baseline: 4-9-0, ROI -0.413, avg CLV -0.083
- Challenger: 6-20-0, ROI -0.559, avg CLV +0.521

## Interpretation guardrail

The paired MAE comparison is primary. ROI, hit rate, CLV, and individual disagreement games are secondary evidence and cannot alone justify a model promotion. Formal promotion decisions occur only at the predeclared review points and require a separate versioned decision.