# Pre-print benchmark (SYNTHETIC / procedural)

> Labels come from the in-repo voxel FEA on procedurally generated Print Models. Not validated on real prints.

## id_test
- samples: 150 (unsafe by FEA: 29)
- escalation rate: 56.7%
- Unsafe False Negatives, uncalibrated surrogate: **2**
- Unsafe False Negatives, conformal gate + FEA escalation: **0**
- peel MAE 0.051 (R2 0.969); cantilever MAE 0.130 (R2 0.906)

## ood
- samples: 150 (unsafe by FEA: 35)
- escalation rate: 88.7%
- Unsafe False Negatives, uncalibrated surrogate: **13**
- Unsafe False Negatives, conformal gate + FEA escalation: **0**
- peel MAE 0.947 (R2 -53.942); cantilever MAE 0.733 (R2 -0.484)

## Latency (batch 1, median)
- GNN ensemble: 29.5 ms (cuda)
- voxel FEA: 379.9 ms
- speedup on non-escalated designs: 12.9x
