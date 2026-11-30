# NeuralGCM 2.8° vs persistence / climatology, 2020, 18 start days, lead days 1/3/5/7/10

2020, 18 start days (daily means of day d+k; NeuralGCM from 12 UTC of day d), 5.625 deg grid, climatology of the training years. ACC = diag definition. n/a = the model has no such output.

## t850 (K)

| model | day 1 RMSE / ACC / act | day 3 RMSE / ACC / act | day 5 RMSE / ACC / act | day 7 RMSE / ACC / act | day 10 RMSE / ACC / act |
|---|---|---|---|---|---|
| persistence | 2.30 / 0.730 / 1.00 | 3.80 / 0.274 / 0.99 | 4.00 / 0.185 / 1.02 | 4.19 / 0.129 / 1.02 | 4.37 / 0.073 / 1.03 |
| climatology | 3.12 / - / - | 3.16 / - / - | 3.11 / - / - | 3.14 / - / - | 3.16 / - / - |
| NeuralGCM | 0.35 / 0.994 / 0.97 | 0.71 / 0.975 / 0.96 | 1.28 / 0.913 / 0.97 | 2.08 / 0.773 / 0.96 | 2.96 / 0.546 / 0.97 |

## z500 (m²/s²)

| model | day 1 RMSE / ACC / act | day 3 RMSE / ACC / act | day 5 RMSE / ACC / act | day 7 RMSE / ACC / act | day 10 RMSE / ACC / act |
|---|---|---|---|---|---|
| persistence | 511 / 0.798 / 1.00 | 883 / 0.387 / 1.02 | 970 / 0.266 / 1.02 | 1058 / 0.124 / 1.04 | 1112 / 0.066 / 1.02 |
| climatology | 803 / - / - | 788 / - / - | 791 / - / - | 785 / - / - | 805 / - / - |
| NeuralGCM | 32 / 0.999 / 0.99 | 116 / 0.989 / 0.98 | 275 / 0.938 / 0.97 | 470 / 0.818 / 0.98 | 695 / 0.614 / 0.96 |

## u850 (m/s)

| model | day 1 RMSE / ACC / act | day 3 RMSE / ACC / act | day 5 RMSE / ACC / act | day 7 RMSE / ACC / act | day 10 RMSE / ACC / act |
|---|---|---|---|---|---|
| persistence | 3.76 / 0.710 / 0.99 | 5.78 / 0.302 / 1.01 | 6.28 / 0.180 / 1.01 | 6.60 / 0.090 / 1.01 | 6.90 / 0.042 / 0.98 |
| climatology | 4.95 / - / - | 4.86 / - / - | 4.90 / - / - | 4.85 / - / - | 5.03 / - / - |
| NeuralGCM | 0.56 / 0.994 / 0.98 | 1.22 / 0.968 / 0.97 | 2.31 / 0.885 / 0.96 | 3.57 / 0.720 / 0.96 | 4.96 / 0.499 / 0.97 |

## v850 (m/s)

| model | day 1 RMSE / ACC / act | day 3 RMSE / ACC / act | day 5 RMSE / ACC / act | day 7 RMSE / ACC / act | day 10 RMSE / ACC / act |
|---|---|---|---|---|---|
| persistence | 4.33 / 0.540 / 0.99 | 6.11 / 0.092 / 0.99 | 6.06 / 0.108 / 0.99 | 6.46 / 0.011 / 0.97 | 6.48 / 0.013 / 0.97 |
| climatology | 4.53 / - / - | 4.56 / - / - | 4.55 / - / - | 4.65 / - / - | 4.69 / - / - |
| NeuralGCM | 0.61 / 0.991 / 0.97 | 1.25 / 0.962 / 0.96 | 2.37 / 0.858 / 0.95 | 3.58 / 0.685 / 0.93 | 5.02 / 0.406 / 0.96 |

## q700 (g/kg)

| model | day 1 RMSE / ACC / act | day 3 RMSE / ACC / act | day 5 RMSE / ACC / act | day 7 RMSE / ACC / act | day 10 RMSE / ACC / act |
|---|---|---|---|---|---|
| persistence | 0.97 / 0.689 / 1.01 | 1.50 / 0.258 / 1.01 | 1.59 / 0.175 / 1.02 | 1.64 / 0.130 / 1.01 | 1.67 / 0.113 / 1.02 |
| climatology | 1.23 / - / - | 1.23 / - / - | 1.23 / - / - | 1.24 / - / - | 1.24 / - / - |
| NeuralGCM | 0.24 / 0.982 / 0.96 | 0.45 / 0.929 / 0.96 | 0.66 / 0.851 / 0.96 | 0.90 / 0.726 / 0.97 | 1.21 / 0.518 / 0.98 |

## t2m (K)

| model | day 1 RMSE / ACC / act | day 3 RMSE / ACC / act | day 5 RMSE / ACC / act | day 7 RMSE / ACC / act | day 10 RMSE / ACC / act |
|---|---|---|---|---|---|
| persistence | 1.45 / 0.802 / 1.00 | 2.48 / 0.441 / 0.98 | 2.75 / 0.316 / 1.01 | 2.92 / 0.253 / 1.03 | 3.17 / 0.161 / 1.08 |
| climatology | 2.30 / - / - | 2.36 / - / - | 2.35 / - / - | 2.36 / - / - | 2.35 / - / - |
| NeuralGCM | n/a | n/a | n/a | n/a | n/a |

## msl (hPa)

| model | day 1 RMSE / ACC / act | day 3 RMSE / ACC / act | day 5 RMSE / ACC / act | day 7 RMSE / ACC / act | day 10 RMSE / ACC / act |
|---|---|---|---|---|---|
| persistence | 4.92 / 0.761 / 0.99 | 8.15 / 0.327 / 1.02 | 8.79 / 0.210 / 1.04 | 9.37 / 0.096 / 1.04 | 9.76 / 0.057 / 1.01 |
| climatology | 7.15 / - / - | 6.95 / - / - | 6.87 / - / - | 6.82 / - / - | 7.06 / - / - |
| NeuralGCM | n/a | n/a | n/a | n/a | n/a |

