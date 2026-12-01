# Experimental Log

## 1. Experimental Setup

* **Datasets:**
  - ERA5 reanalysis, daily means (average of 00/06/12/18 UTC; skin temperature as 24 h mean), regridded to 1.5 degrees (121 x 240 points, poles included). 67 stored channels: geopotential z, specific humidity q, temperature t, zonal wind u and meridional wind v on 12 pressure levels (50, 100, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000 hPa), plus 2 m temperature (t2m), surface pressure (sp), top-of-atmosphere incident solar radiation (tisr, prescribed, not predicted), total column water vapour (tcwv), orography (static), mean sea-level pressure (msl) and skin temperature (skt). 65 channels are scored.
  - Main run: training years 1980-2011 (32 years), validation year 2016 (used only to fit blend weights and select checkpoints), test year 2017 with 119 initial conditions, autoregressive forecasts to 10 days. The same checkpoints and weights were also scored on test years 2018 and 2020 (119 initial conditions each).
  - Reference run with the identical configuration: training years 2012-2015 (4 years), same validation and test years.
  - Earlier development experiments (Section 2.7) used the same variables at 5.625 degrees (32 x 64), training 2012-2015, validation 2016, test 2017 with 119 initial conditions, on a 4-core CPU.
  - Standardisation: per-channel climatological mean and standard deviation.

* **Evaluation Metrics:**
  - Latitude-weighted RMSE in physical units for z500 (m2/s2), t850 (K), u850 (m/s), t2m (K), msl (hPa) at lead days 1, 3, 5, 7, 10.
  - 65-channel normalised RMSE (nRMSE): mean over channels of RMSE divided by the channel's standard deviation.
  - Mean anomaly correlation coefficient (ACC) over channels, with respect to the training-period climatology.
  - Activity (forecast amplitude ratio): activity = sqrt( sum f'^2 / sum o'^2 ), where f' = forecast minus climatology and o' = verifying analysis minus climatology (uncentred anomalies with respect to the training-period climatology), the sums running over all initial conditions and all grid points with cos-latitude weights, computed per channel and lead. It is the forecast anomaly amplitude relative to the observed anomaly amplitude: 1 = forecast as variable as nature, below 1 = damped toward climatology. In the reference-model comparison the ACC uses the same pooled form (sums over initial conditions first, then the ratio).
  - Gain in percent = reduction of RMSE relative to a reference; positive = better, negative = worse.
  - Cell count: number of (channel, lead) cells out of 650 (65 channels x 10 leads) where a model is better / worse than a reference.
  - Generalisation gap: one-day loss on unseen years (2016, 2017) divided by one-day loss on training years (1980, 1995, 2011), minus one.
  - Bootstrap 95 % intervals over initial conditions for the overall nRMSE gains.

* **Baselines Compared:**
  - Persistence (x_{t+k} = x_t) and climatology (training-period day-of-year mean).
  - Base forecaster KAI (7.57 M parameters, InceptionNeXt-style CNN) trained by us with its original code and recipe on the same years.
  - KAI-ro: the base forecaster fine-tuned with a 2-to-3-day rollout loss.
  - Damping control: lead- and channel-wise least-squares blend of KAI-ro with climatology only (no tendency core), fitted on 2016. It measures how much of a blend's gain is shrinkage toward climatology.
  - Tendency core alone (each seed).
  - ++ loop: KAI-ro and the two cores mixed every day with channel weights and fed back (trajectory model).
  - Blend on the original KAI (KAI + two cores, without rollout fine-tuning).
  - External reference models evaluated in earlier experiments under different protocols: ClimODE (authors' public checkpoint), NeuralGCM 2.8-degree deterministic public checkpoint, and published WeatherBench 2 forecasts (GraphCast, GenCast, FuXi, Pangu-Weather, IFS HRES / ENS, NeuralGCM 0.7 degree). These are not scored under the same protocol as the main run (see the comparability table in Section 2.8).

* **Implementation Details:**
  - Base forecaster: depths 3/3/15/3, widths 48/96/192/288, 7.57 M parameters, single-step relative L2 loss on standardised fields. Optimiser AdamW, learning rate 1e-3, weight decay 0.01 (PyTorch default), cosine annealing over the whole run, gradient-norm clipping 1.0, batch 8, gradient checkpointing per block. 32-year run: 160,000 iterations (27.7 h). 4-year run: 20,000 iterations.
  - Rollout fine-tuning of the base (KAI-ro): initialised from the trained base, loss = mean relative L2 over a 2-day then 3-day autoregressive rollout (curriculum over the iterations), AdamW, learning rate 3e-4, weight decay 0.01, cosine schedule, clipping 1.0, batch 4, 1,000 iterations (0.4 h).
  - Physics operator G(x): forward evaluation of the pressure-coordinate primitive-equation right-hand side for u, v, T, q on 12 levels (48 channels): advection, Coriolis with metric term, pressure-gradient force, adiabatic omega term; omega diagnosed from continuity. No learned parameters, no gradient, scaled by the area-weighted ERA5 RMS per channel, clamped at +/-5, zero below ground and on pole rows.
  - Tendency core: one-day tendency f_theta(x, G(x), m, position, time) integrated by a fixed Heun scheme with 4 substeps per day. Trunk: multi-scale U-Net on 1.5 / 3 / 6 degrees, widths 64 / 128 / 192, GroupNorm, no dropout, periodic longitude and reflective latitude padding. Head: zero-initialised 1x1 convolution scaled by the daily-increment standard deviation. Memory: 48-channel ConvGRU, two-layer input encoder of width 128 reading state, trend, innovation, G(x_t), G(x_{t-1}); warmed up on 8 days before the initial condition. Positivity correction for q and tcwv. 2,883,522 parameters per core.
  - Core loss: latitude-weighted MSE in daily-increment standard-deviation units over 8 warm-up one-day forecasts and a 1-4 day rollout, plus the squared lag-1 and lag-2 autocorrelation of consecutive one-day residuals. No equation-residual term.
  - Core training: AdamW, learning rate 4e-4, weight decay 1e-3, cosine annealing over the whole run, gradient-norm clipping 1.0, batch 8, gradient checkpointing per day; rollout length grows 1 -> 2 -> 3 -> 4 days over the iterations (curriculum); 8 warm-up days for the memory; weight of the residual-orthogonality term 1.0; Heun integration with 4 substeps per day. Iterations: 32-year run 48,000 per core (= 6,000 x 32/4, the same number of epochs as the 4-year run; seed 0: 108.7 h, seed 1: 111.2 h); 4-year run 6,000 per core. Final validation loss 0.1621 (seed 0) and 0.1614 (seed 1) in the 32-year run. The two cores differ only in the random seed (initial weights and sample order).
  - Evaluation: every third day of 2017 as initial condition (119 initial conditions), 10-day autoregressive forecasts, blend weights from the forecasts of 2016 started the same way.
  - ++ blend: per lead (1-10) and channel, least-squares weights for an intercept, KAI-ro, core seed 0 and core seed 1, fitted on the 2016 forecasts; each model is run autoregressively on its own.
  - Hardware: one NVIDIA RTX PRO 6000 Blackwell GPU for the 32-year run (11 days of wall time in total); one NVIDIA L40S for the earlier 4-year 1.5-degree runs; a 4-core CPU for the 5.625-degree development experiments.
  - One seed per model except the core (two seeds, used together in the blend). Single test year.

## 2. Raw Numeric Data

### 2.1 Overall scores, 32-year training, test 2017 (119 initial conditions), lead days 1 / 3 / 5 / 10

| Model | nRMSE 65 ch, day 1 | day 3 | day 5 | day 10 | z500 RMSE day 1 | day 3 | day 5 | day 10 | mean ACC day 1 | day 3 | day 5 | day 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Persistence | 0.411 | 0.611 | 0.654 | 0.683 | 519 | 885 | 996 | 1080 | 0.687 | 0.284 | 0.167 | 0.084 |
| Climatology | 0.499 | 0.499 | 0.499 | 0.498 | 782 | 785 | 783 | 781 | 0 | 0 | 0 | 0 |
| KAI | 0.096 | 0.191 | 0.301 | 0.542 | 57.5 | 182 | 371 | 819 | 0.979 | 0.924 | 0.816 | 0.397 |
| KAI-ro (rollout fine-tuned) | 0.098 | 0.187 | 0.289 | 0.521 | 62.2 | 184 | 362 | 799 | 0.978 | 0.925 | 0.823 | 0.406 |
| Tendency core alone (seed 0) | 0.131 | 0.236 | 0.330 | 0.479 | 76.2 | 240 | 428 | 745 | 0.964 | 0.884 | 0.760 | 0.390 |
| ++ loop (daily feedback) | 0.096 | 0.183 | 0.282 | 0.508 | 55.1 | 176 | 352 | 782 | 0.980 | 0.931 | 0.835 | 0.430 |
| Blend on original KAI (KAI + two cores) | 0.094 | 0.184 | 0.280 | 0.449 | 52.4 | 176 | 349 | 685 | 0.980 | 0.929 | 0.833 | 0.466 |
| ++ blend (KAI-ro + two cores) | 0.096 | 0.183 | 0.277 | 0.448 | 55.1 | 178 | 346 | 685 | 0.980 | 0.930 | 0.836 | 0.468 |

### 2.2 Overall nRMSE gains (65 channels, %, + = better), 32-year training

| Comparison | Day 1 | Day 3 | Day 5 | Day 10 | Cells better / worse (of 650) |
|---|---|---|---|---|---|
| ++ blend vs KAI | +0.4 | +3.9 | +7.9 | +17.3 | 602 / 43 |
| Blend on original KAI vs KAI | +2.4 | +3.4 | +6.8 | +17.1 | 650 / 0 |
| Core alone vs KAI | -35.8 | -23.4 | -9.8 | +11.6 | 228 / 366 |
| ++ blend vs KAI-ro | +2.5 | +2.0 | +4.2 | +14.0 | 650 / 0 |
| Two-core blend vs one-core blend (seed twin) | +0.3 | +0.2 | +0.4 | +1.2 | 631 / 0 |
| KAI-ro vs KAI | -2.1 | +2.1 | +4.0 | +3.9 | not recorded |

Mean blend weight on the base forecaster: 0.71 at day 1, 0.34 at day 10.

### 2.2b Plot data for the overall skill figure (32-year training, test 2017)

Values available at lead days 1, 3, 5 and 10 (the intermediate leads and the bootstrap interval bounds are in the raw score file, which was not available for this log). Gains are relative to KAI, + = better.

| Lead (days) | nRMSE KAI | nRMSE ++ blend | nRMSE core alone | nRMSE KAI-ro | nRMSE persistence | nRMSE climatology | ACC KAI | ACC ++ blend | ACC core alone | nRMSE gain ++ blend vs KAI (%) | nRMSE gain core vs KAI (%) | ACC difference ++ blend - KAI | ACC difference core - KAI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.096 | 0.096 | 0.131 | 0.098 | 0.411 | 0.499 | 0.979 | 0.980 | 0.964 | +0.4 | -35.8 | +0.001 | -0.015 |
| 3 | 0.191 | 0.183 | 0.236 | 0.187 | 0.611 | 0.499 | 0.924 | 0.930 | 0.884 | +3.9 | -23.4 | +0.006 | -0.040 |
| 5 | 0.301 | 0.277 | 0.330 | 0.289 | 0.654 | 0.499 | 0.816 | 0.836 | 0.760 | +7.9 | -9.8 | +0.020 | -0.056 |
| 10 | 0.542 | 0.448 | 0.479 | 0.521 | 0.683 | 0.498 | 0.397 | 0.468 | 0.390 | +17.3 | +11.6 | +0.071 | -0.007 |

Per-variable RMSE at days 1, 3, 5, 7 and 10 for z500, t850, u850, t2m and msl is in the tables of Section 2.3 and can be plotted as a 2 x 2 or 1 x 5 panel of RMSE against lead (persistence dashed, climatology dotted).

### 2.3 Per-variable RMSE in physical units, 32-year training, test 2017

#### z500 RMSE (m2/s2), lead days 1 / 3 / 5 / 7 / 10

| Model | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|
| Persistence | 519 | 885 | 996 | 1042 | 1080 |
| Climatology | 782 | 785 | 783 | 781 | 781 |
| Base forecaster (KAI) | 57.5 | 182 | 371 | 576 | 819 |
| Rollout-fine-tuned base (KAI-ro) | 62.2 | 184 | 362 | 556 | 799 |
| Damping control (KAI-ro blended with climatology only) | 62.2 | 184 | 358 | 531 | 703 |
| Tendency core alone (seed 0) | 76.2 | 240 | 428 | 585 | 745 |
| KAI-ro + two tendency cores, lead-wise blend (++ blend) | 55.1 | 178 | 346 | 512 | 685 |
| Base forecaster trained on 4 years (2012-2015) | 94.6 | 265 | 481 | 680 | 881 |

#### t850 RMSE (K), lead days 1 / 3 / 5 / 7 / 10

| Model | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|
| Persistence | 2.48 | 3.91 | 4.23 | 4.34 | 4.48 |
| Climatology | 3.21 | 3.22 | 3.22 | 3.22 | 3.22 |
| Base forecaster (KAI) | 0.62 | 1.09 | 1.8 | 2.61 | 3.53 |
| Rollout-fine-tuned base (KAI-ro) | 0.64 | 1.08 | 1.74 | 2.53 | 3.44 |
| Damping control (KAI-ro blended with climatology only) | 0.64 | 1.08 | 1.72 | 2.38 | 2.97 |
| Tendency core alone (seed 0) | 0.87 | 1.47 | 2.09 | 2.65 | 3.2 |
| KAI-ro + two tendency cores, lead-wise blend (++ blend) | 0.62 | 1.07 | 1.67 | 2.31 | 2.94 |
| Base forecaster trained on 4 years (2012-2015) | 0.83 | 1.44 | 2.24 | 3.01 | 3.74 |

#### u850 RMSE (m/s), lead days 1 / 3 / 5 / 7 / 10

| Model | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|
| Persistence | 4.29 | 6.38 | 6.86 | 7.04 | 7.18 |
| Climatology | 5.13 | 5.16 | 5.14 | 5.12 | 5.12 |
| Base forecaster (KAI) | 0.96 | 2.07 | 3.39 | 4.61 | 5.88 |
| Rollout-fine-tuned base (KAI-ro) | 0.99 | 2.03 | 3.25 | 4.4 | 5.68 |
| Damping control (KAI-ro blended with climatology only) | 0.99 | 2.02 | 3.18 | 4.1 | 4.85 |
| Tendency core alone (seed 0) | 1.46 | 2.65 | 3.68 | 4.45 | 5.08 |
| KAI-ro + two tendency cores, lead-wise blend (++ blend) | 0.98 | 1.99 | 3.1 | 4 | 4.81 |
| Base forecaster trained on 4 years (2012-2015) | 1.3 | 2.68 | 4.09 | 5.18 | 6.22 |

#### t2m RMSE (K), lead days 1 / 3 / 5 / 7 / 10

| Model | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|
| Persistence | 1.61 | 2.63 | 2.93 | 3.08 | 3.26 |
| Climatology | 2.43 | 2.44 | 2.43 | 2.42 | 2.42 |
| Base forecaster (KAI) | 0.63 | 1.03 | 1.54 | 2.08 | 2.72 |
| Rollout-fine-tuned base (KAI-ro) | 0.65 | 1.03 | 1.51 | 2.04 | 2.68 |
| Damping control (KAI-ro blended with climatology only) | 0.65 | 1.03 | 1.46 | 1.88 | 2.25 |
| Tendency core alone (seed 0) | 0.71 | 1.19 | 1.62 | 2 | 2.39 |
| KAI-ro + two tendency cores, lead-wise blend (++ blend) | 0.59 | 0.96 | 1.37 | 1.78 | 2.19 |
| Base forecaster trained on 4 years (2012-2015) | 0.84 | 1.37 | 1.92 | 2.42 | 2.95 |

#### msl RMSE (hPa), lead days 1 / 3 / 5 / 7 / 10

| Model | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|
| Persistence | 4.97 | 8.11 | 8.9 | 9.18 | 9.41 |
| Climatology | 6.72 | 6.77 | 6.74 | 6.72 | 6.71 |
| Base forecaster (KAI) | 0.66 | 1.87 | 3.62 | 5.44 | 7.45 |
| Rollout-fine-tuned base (KAI-ro) | 0.7 | 1.85 | 3.5 | 5.21 | 7.23 |
| Damping control (KAI-ro blended with climatology only) | 0.7 | 1.85 | 3.44 | 4.9 | 6.21 |
| Tendency core alone (seed 0) | 0.93 | 2.46 | 4.1 | 5.39 | 6.59 |
| KAI-ro + two tendency cores, lead-wise blend (++ blend) | 0.64 | 1.8 | 3.33 | 4.75 | 6.16 |
| Base forecaster trained on 4 years (2012-2015) | 1.07 | 2.7 | 4.64 | 6.3 | 7.94 |

### 2.4 Per-variable RMSE gains (%, + = better), lead days 1 / 3 / 5 / 7 / 10, 32-year training

| Variable | Comparison | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|---|
| z500 | ++ blend vs KAI | +4.2 | +2.2 | +6.7 | +11.1 | +16.4 |
| z500 | ++ blend vs damping control | +11.4 | +3.3 | +3.4 | +3.6 | +2.6 |
| z500 | core alone vs KAI | -32.5 | -31.9 | -15.4 | -1.6 | +9.0 |
| z500 | core alone vs damping control | -22.5 | -30.4 | -19.6 | -10.2 | -6.0 |
| t850 | ++ blend vs KAI | 0.0 | +1.8 | +7.2 | +11.5 | +16.7 |
| t850 | ++ blend vs damping control | +3.1 | +0.9 | +2.9 | +2.9 | +1.0 |
| t850 | core alone vs KAI | -40.3 | -34.9 | -16.1 | -1.5 | +9.3 |
| t850 | core alone vs damping control | -35.9 | -36.1 | -21.5 | -11.3 | -7.7 |
| u850 | ++ blend vs KAI | -2.1 | +3.9 | +8.6 | +13.2 | +18.2 |
| u850 | ++ blend vs damping control | +1.0 | +1.5 | +2.5 | +2.4 | +0.8 |
| u850 | core alone vs KAI | -52.1 | -28.0 | -8.6 | +3.5 | +13.6 |
| u850 | core alone vs damping control | -47.5 | -31.2 | -15.7 | -8.5 | -4.7 |
| t2m | ++ blend vs KAI | +6.3 | +6.8 | +11.0 | +14.4 | +19.5 |
| t2m | ++ blend vs damping control | +9.2 | +6.8 | +6.2 | +5.3 | +2.7 |
| t2m | core alone vs KAI | -12.7 | -15.5 | -5.2 | +3.8 | +12.1 |
| t2m | core alone vs damping control | -9.2 | -15.5 | -11.0 | -6.4 | -6.2 |
| msl | ++ blend vs KAI | +3.0 | +3.7 | +8.0 | +12.7 | +17.3 |
| msl | ++ blend vs damping control | +8.6 | +2.7 | +3.2 | +3.1 | +0.8 |
| msl | core alone vs KAI | -40.9 | -31.6 | -13.3 | +0.9 | +11.5 |
| msl | core alone vs damping control | -32.9 | -33.0 | -19.2 | -10.0 | -6.1 |

Day-10 gain over climatology (%): ++ blend z500 +12.3, t850 +8.7, u850 +6.1, t2m +9.5, msl +8.2; KAI z500 -4.9, t850 -9.6, u850 -14.8, t2m -12.4, msl -11.0.

Other channels, RMSE at days 1 / 5 / 10 (KAI | ++ blend | core alone): z850 (m2/s2) 48.8 / 273 / 571 | 46.0 / 252 / 475 | 65.2 / 310 / 512; v850 (m/s) 0.918 / 3.21 / 5.68 | 0.932 / 2.95 / 4.61 | 1.42 / 3.54 / 4.82; u250 (m/s) 1.70 / 6.54 / 12.6 | 1.73 / 6.06 / 10.4 | 2.51 / 7.36 / 11.3; sp (hPa) 1.32 / 4.84 / 9.19 | 0.766 / 3.62 / 6.19 | 0.895 / 4.04 / 6.50; q700 (g/kg) 0.422 / 1.04 / 1.58 | 0.427 / 0.958 / 1.30 | 0.536 / 1.10 / 1.39; tcwv (kg/m2) 1.20 / 3.79 / 6.39 | 1.21 / 3.45 / 5.22 | 1.50 / 4.07 / 5.63; skt (K) 0.690 / 1.60 / 2.64 | 0.604 / 1.34 / 2.04 | 0.670 / 1.50 / 2.19.

Variable-group mean RMSE gain vs KAI (%, days 1 / 3 / 5 / 10): ++ blend z (12 levels) +10.2 / +4.4 / +6.4 / +15.3, q +0.3 / +4.7 / +8.7 / +17.2, t +0.8 / +3.5 / +7.1 / +15.8, u +0.4 / +3.9 / +7.9 / +16.8; core alone z -23.5 / -26.4 / -14.0 / +8.0, q -21.7 / -13.6 / -4.8 / +10.4, t -36.5 / -27.7 / -12.2 / +8.5, u -42.6 / -25.8 / -10.2 / +10.5.

### 2.5 Source of the long-lead gain: damping-control decomposition, 32-year training

Mean over 64 channels of per-channel RMSE gains (%; q50 excluded because its RMSE rounds to zero). Computed from rounded per-channel tables, therefore approximate (about +/-0.5 percentage points).

| Comparison | Day 1 | Day 3 | Day 5 | Day 7 | Day 10 |
|---|---|---|---|---|---|
| ++ blend vs KAI-ro (total) | +5.8 | +3.4 | +5.0 | +8.5 | +14.4 |
| Damping control vs KAI-ro (damping only) | +0.0 | +0.2 | +1.7 | +5.3 | +12.5 |
| ++ blend vs damping control (core share) | +5.8 | +3.2 | +3.4 | +3.4 | +2.1 |
| Core alone vs damping control | -29.0 | -25.1 | -15.4 | -8.6 | -5.2 |

++ blend vs damping control by cell: 313 of 320 (channel, lead) cells better, 4 worse (day 10: u1000, v850, v925, v1000), 3 equal.

### 2.6 Effect of training length: 4 years (2012-2015) vs 32 years (1980-2011), same configuration, test 2017

| Model | nRMSE 4 years, days 1 / 3 / 5 / 10 | nRMSE 32 years, days 1 / 3 / 5 / 10 | Gain (%) |
|---|---|---|---|
| KAI | 0.126 / 0.242 / 0.364 / 0.571 | 0.096 / 0.191 / 0.301 / 0.542 | +23.8 / +21.1 / +17.3 / +5.1 |
| Tendency core alone | 0.167 / 0.295 / 0.392 / 0.550 | 0.131 / 0.236 / 0.330 / 0.479 | +21.6 / +20.0 / +15.8 / +12.9 |
| ++ blend | 0.121 / 0.228 / 0.328 / 0.480 | 0.096 / 0.183 / 0.277 / 0.448 | +20.7 / +19.7 / +15.5 / +6.7 |

++ blend z500 RMSE, days 1 / 3 / 5 / 10: 4 years 83.3 / 249 / 437 / 750; 32 years 55.1 / 178 / 346 / 685.

KAI RMSE gain from 32 vs 4 training years (%, days 1 / 3 / 5 / 7 / 10): z500 +39.2 / +31.3 / +22.9 / +15.3 / +7.0; t850 +25.3 / +24.3 / +19.6 / +13.3 / +5.6; u850 +26.2 / +22.8 / +17.1 / +11.0 / +5.5; t2m +25.0 / +24.8 / +19.8 / +14.0 / +7.8; msl +38.3 / +30.7 / +22.0 / +13.7 / +6.2.

++ blend vs damping control (days 1 / 3 / 5 / 7 / 10): 4 years +4.5 / +3.3 / +3.4 / +2.1 / -2.4 % (65-channel nRMSE); 32 years +5.8 / +3.2 / +3.4 / +3.4 / +2.1 % (64-channel mean of per-channel gains, approximate; the two measurements are computed slightly differently).

4-year run, ++ blend vs KAI (65-channel nRMSE, days 1 / 3 / 5 / 7 / 10): +3.5 / +6.1 / +9.8 / +13.2 / +15.9; KAI-ro vs KAI -1.0 / +1.9 / +2.8 / +2.9 / +3.1.

Generalisation gap, 32-year run (one-day loss):

| Model | 1980 | 1995 | 2011 | 2016 | 2017 | unseen / trained - 1 |
|---|---|---|---|---|---|---|
| KAI | 0.1031 | 0.1003 | 0.0983 | 0.1118 | 0.1079 | +9.2 % |
| KAI-ro | 0.1056 | 0.1029 | 0.1009 | 0.1142 | 0.1099 | +8.7 % |
| Core seed 0 | 0.1609 | 0.1581 | 0.1579 | 0.1635 | 0.1597 | +1.6 % |
| Core seed 1 | 0.1609 | 0.1580 | 0.1580 | 0.1632 | 0.1599 | +1.6 % |

### 2.6b Other test years: 2018 and 2020 (same 32-year checkpoints, no retraining, blend weights from 2016)

The trained models and the 2016 blend weights were scored unchanged on 2018 and 2020, 119 initial conditions per year, leads 1-10 days. None of the three test years was used for training (1980-2011) or for fitting (2016).

| Test year | Model | nRMSE 65 ch, days 1 / 3 / 5 / 10 | z500 RMSE (m2/s2), days 1 / 3 / 5 / 10 | Mean ACC, days 1 / 3 / 5 / 10 |
|---|---|---|---|---|
| 2017 | KAI | 0.096 / 0.191 / 0.301 / 0.542 | 57.5 / 182 / 371 / 819 | 0.979 / 0.924 / 0.816 / 0.397 |
| 2017 | ++ blend | 0.096 / 0.183 / 0.277 / 0.448 | 55.1 / 178 / 346 / 685 | 0.980 / 0.930 / 0.836 / 0.468 |
| 2017 | Core alone | 0.131 / 0.236 / 0.330 / 0.479 | 76.2 / 240 / 428 / 745 | 0.964 / 0.884 / 0.760 / 0.390 |
| 2018 | KAI | 0.097 / 0.193 / 0.302 / 0.539 | 58.5 / 185 / 370 / 807 | 0.978 / 0.923 / 0.816 / 0.413 |
| 2018 | ++ blend | 0.096 / 0.185 / 0.277 / 0.445 | 55.2 / 178 / 343 / 670 | 0.979 / 0.929 / 0.836 / 0.482 |
| 2018 | Core alone | 0.131 / 0.237 / 0.331 / 0.481 | 75.5 / 240 / 423 / 741 | 0.964 / 0.883 / 0.759 / 0.390 |
| 2020 | KAI | 0.100 / 0.198 / 0.308 / 0.541 | 59.3 / 191 / 378 / 808 | 0.979 / 0.923 / 0.818 / 0.433 |
| 2020 | ++ blend | 0.099 / 0.189 / 0.282 / 0.449 | 56.2 / 184 / 350 / 676 | 0.980 / 0.930 / 0.840 / 0.504 |
| 2020 | Core alone | 0.134 / 0.240 / 0.334 / 0.486 | 76.6 / 243 / 426 / 748 | 0.965 / 0.886 / 0.769 / 0.416 |

Day-10 65-channel nRMSE gain of the ++ blend over KAI: +17.3 % (2017), +17.4 % (2018), +17.0 % (2020).

Five headline variables per year, RMSE gains (%, + = better), days 1 / 3 / 5 / 7 / 10:

| Variable | Year | ++ blend vs KAI | ++ blend vs damping control | Core alone vs damping control | Day-10 gain over climatology: ++ blend / KAI |
|---|---|---|---|---|---|
| z500 | 2017 | +4.2 / +2.2 / +6.7 / +11.1 / +16.4 | +11.4 / +3.3 / +3.4 / +3.6 / +2.6 | -22.5 / -30.4 / -19.6 / -10.2 / -6.0 | +12.3 / -4.9 |
| z500 | 2018 | +5.6 / +3.8 / +7.3 / +12.0 / +17.0 | +12.0 / +3.3 / +3.4 / +4.7 / +3.2 | -20.4 / -30.4 / -19.2 / -8.1 / -7.1 | +14.9 / -2.5 |
| z500 | 2020 | +5.2 / +3.7 / +7.4 / +11.4 / +16.3 | +12.7 / +3.7 / +4.1 / +4.7 / +3.7 | -18.9 / -27.2 / -16.7 / -8.6 / -6.6 | +15.7 / -0.7 |
| t850 | 2017 | 0.0 / +1.8 / +7.2 / +11.5 / +16.7 | +3.1 / +0.9 / +2.9 / +2.9 / +1.0 | -35.9 / -36.1 / -21.5 / -11.3 / -7.7 | +8.7 / -9.6 |
| t850 | 2018 | -1.6 / +2.8 / +7.2 / +12.3 / +17.2 | +1.6 / +1.9 / +2.9 / +3.8 / +1.7 | -36.5 / -36.1 / -20.9 / -10.1 / -8.5 | +10.6 / -8.1 |
| t850 | 2020 | -1.6 / +2.7 / +7.6 / +11.5 / +16.1 | +3.1 / +1.8 / +2.8 / +3.4 / +2.0 | -35.4 / -33.3 / -19.3 / -10.9 / -7.4 | +10.7 / -6.4 |
| u850 | 2017 | -2.1 / +3.9 / +8.6 / +13.2 / +18.2 | +1.0 / +1.5 / +2.5 / +2.4 / +0.8 | -47.5 / -31.2 / -15.7 / -8.5 / -4.7 | +6.1 / -14.8 |
| u850 | 2018 | -2.1 / +3.8 / +8.8 / +13.4 / +18.2 | 0.0 / +1.0 / +2.5 / +2.9 / +1.2 | -48.5 / -32.5 / -17.2 / -8.0 / -5.8 | +7.9 / -12.7 |
| u850 | 2020 | -2.0 / +4.2 / +9.3 / +13.2 / +18.0 | 0.0 / +1.5 / +2.8 / +2.9 / +1.2 | -48.0 / -30.6 / -15.3 / -8.0 / -5.8 | +8.1 / -12.1 |
| t2m | 2017 | +6.3 / +6.8 / +11.0 / +14.4 / +19.5 | +9.2 / +6.8 / +6.2 / +5.3 / +2.7 | -9.2 / -15.5 / -11.0 / -6.4 / -6.2 | +9.5 / -12.4 |
| t2m | 2018 | +7.8 / +6.7 / +10.4 / +14.5 / +19.6 | +10.6 / +6.7 / +6.1 / +5.9 / +3.6 | -7.6 / -15.4 / -10.9 / -5.9 / -6.7 | +11.4 / -10.2 |
| t2m | 2020 | +7.8 / +6.7 / +11.6 / +14.8 / +18.9 | +10.6 / +6.7 / +7.4 / +6.3 / +4.4 | -6.1 / -14.4 / -8.8 / -4.7 / -4.8 | +13.1 / -7.1 |
| msl | 2017 | +3.0 / +3.7 / +8.0 / +12.7 / +17.3 | +8.6 / +2.7 / +3.2 / +3.1 / +0.8 | -32.9 / -33.0 / -19.2 / -10.0 / -6.1 | +8.2 / -11.0 |
| msl | 2018 | +4.4 / +4.7 / +8.5 / +12.9 / +17.5 | +8.5 / +3.2 / +3.2 / +3.9 / +1.0 | -31.0 / -32.1 / -19.8 / -9.0 / -7.8 | +10.3 / -8.7 |
| msl | 2020 | +4.4 / +5.6 / +9.4 / +13.1 / +16.7 | +9.7 / +3.6 / +3.4 / +3.6 / +1.3 | -29.2 / -30.7 / -17.2 / -9.1 / -7.7 | +11.4 / -6.5 |

Damping-control decomposition per year: mean over 63 channels (q50 and q100 excluded because their RMSE rounds to zero) of per-channel RMSE gains (%), computed from rounded RMSE tables, therefore approximate; days 1 / 3 / 5 / 7 / 10:

| Year | ++ blend vs KAI-ro (total) | Damping control vs KAI-ro (damping only) | ++ blend vs damping control (core share) | Core alone vs damping control | ++ blend vs damping control, cells better / worse (of 315) |
|---|---|---|---|---|---|
| 2017 | +5.8 / +3.7 / +5.0 / +8.6 / +14.4 | 0.0 / +0.3 / +1.7 / +5.3 / +12.6 | +5.8 / +3.4 / +3.4 / +3.5 / +1.9 | -29.3 / -25.4 / -15.6 / -8.5 / -5.3 | 284 / 4 |
| 2018 | +5.8 / +3.7 / +5.1 / +9.0 / +14.2 | +0.1 / +0.2 / +1.8 / +5.5 / +12.3 | +5.8 / +3.5 / +3.3 / +3.7 / +2.1 | -28.7 / -25.1 / -15.8 / -8.4 / -6.5 | 284 / 3 |
| 2020 | +6.3 / +4.0 / +5.6 / +8.7 / +14.1 | 0.0 / +0.3 / +1.8 / +4.9 / +11.4 | +6.3 / +3.7 / +3.9 / +4.0 / +2.9 | -27.3 / -23.0 / -13.8 / -7.9 / -5.4 | 288 / 2 |

(The remaining cells are ties at the rounding of the tables. The 2017 row here uses 63 channels and differs from the 64-channel values above by at most 0.3 percentage points.)

### 2.7 Earlier development experiments (prior work leading to the tendency core)

**(a) Ablation of the physics input and the memory, 5.625 degrees, CPU, single small core (0.26 M parameters, trunk width 48, residual CNN), test 2017.** nRMSE gain (%) over a plain one-day core without G(x) and without memory, days 1 / 3 / 5 / 7 / 10:

| Core variant | Total gain | One-step validation loss |
|---|---|---|
| Plain core (reference) | 0 | 0.2751 |
| + physics input G(x) only | +5.2 / +1.3 / -0.1 / -0.1 / +0.3 | 0.2637 |
| + memory (ConvGRU + Mori-Zwanzig sequence loss) only | +8.9 / +3.2 / +1.7 / +1.4 / +1.0 | 0.2522 |
| + both | +12.7 / +4.0 / +1.1 / +0.3 / -0.5 | 0.2449 |

Before training, today's G(x) explained 4.9 % of the variance of the true daily tendency on the 48 channels with equations, 8.8 % with yesterday's G(x) added, 9.1 % with 2-6 days added; G(x) correlated -0.15 with yesterday's G(x).

**(b) Normalisation drift.** With BatchNorm in the core trunk, evaluation-mode statistics produced an initial-condition-independent global-mean drift (z500 -0.025 / -0.066 / -0.095 / -0.139 standard deviations at days 1 / 3 / 5 / 10, against -0.006 for the base forecaster). Replacing BatchNorm with GroupNorm removed it (global bias 0) and changed the core's 65-channel nRMSE from 0.231 / 0.384 / 0.480 / 0.615 to 0.223 / 0.360 / 0.443 / 0.551 (days 1 / 3 / 5 / 10).

**(c) Where to connect the core to the base forecaster, 5.625 degrees, small base forecaster (0.43 M parameters, 2,000 iterations).** Base nRMSE 0.225 / 0.357 / 0.459 / 0.595 (days 1 / 3 / 5 / 10). Inserting the core's tendency inside the base network was unstable at the deepest stage and fell to persistence when the tendency was zeroed; the output-level lead-wise blend gave 0.197 / 0.331 / 0.417 / 0.517 (all 650 cells better than the base). A control that replaced the core by a second trained data-driven residual network reproduced the day-1 to day-5 gain of output correction, but the core blend was better at days 5-10.

**(d) Seed twin vs one wider core, 5.625 degrees.** One core with the parameter count of two cores, looped with the fine-tuned base, beat the two-core loop at every lead (+3.0 / +1.8 / +1.1 / +0.9 / +0.9 %).

**(e) Scaling of the core, 5.625 degrees.** Gain of one doubling for the core alone at days 1 / 3 / 5: parameters +6.9 / +6.2 / +4.6 %; iterations +5.6 / +5.3 / +4.0 %; training years 4 to 32 at fixed iterations +0.2 / +0.3 / +0.5 % per doubling; doubling the number of physics input terms at the same size +0.5 / +0.3 / +0.1 %. Increasing training years without increasing iterations did not help either the base forecaster or the core; iterations were therefore scaled with the number of years in the 32-year run.

**(f) First 1.5-degree run (4 years, one small core of 0.26 M parameters, 6,000 iterations, L40S).** Lead-wise blend vs KAI (65-channel nRMSE): +1.8 / +2.5 / +5.8 / +9.0 / +10.9 % at days 1 / 3 / 5 / 7 / 10, all 650 cells better; an approximate split into information and amplitude gave information +1.8 / +0.9 / +0.9 / +0.3 / -0.2 %, the remainder being damping. The small core alone was 64.6 % worse than KAI at day 1 (capacity limit), and its median day-1 blend weight was 0.12. The two seed cores with the multi-scale U-Net trunk (2.88 M parameters) were introduced next (the configuration of the main run).

**(g) Placing the equations in the loss instead of the input (earlier physics-informed flow-matching models, 5.625 degrees, 6-hourly).** A PINN-style primitive-equation residual loss on a data-limited tendency model pulled forecasts toward a resting atmosphere (amplitude damping) and constrained only the component of the error normal to the equation manifold; the discrete operator G(x) predicted the true 6-hour ERA5 tendency with correlation about 0.5 for winds and 0.35 for temperature and about twice its magnitude, so it was used as an input feature rather than integrated. In the earlier blended flow-matching ensemble model (blend_band), ablations showed that the physics features changed the score by 0 +/- 1 % and a PINN projection of ensemble members by 0 %; the gain came from blending two structurally different models.

**(h) Same-size core without the physics input, connected to the fine-tuned base (5.625 degrees, CPU, 8-day memory cores, test 2017, 119 initial conditions).** A memory core without G(x) (otherwise identical training) against the memory core with G(x): alone -4.6 / -0.5 / +1.0 / +1.2 / +1.9 % (days 1 / 3 / 5 / 7 / 10); in the daily loop with the base forecaster -3.3 / -1.2 / -0.4 / -0.6 / -1.0 % (10 cells better, 403 worse); in the loop with the fine-tuned base -3.3 / -0.9 / +0.1 / 0.0 / -0.2 %. Loop with the fine-tuned base vs the fine-tuned base alone: core without G(x) +17.5 / +5.7 / +3.8 / +2.5 / +1.8 %, core with G(x) +20.1 / +6.6 / +3.7 / +2.5 / +2.1 %. So the physics input pays at days 1-3 when the core is coupled to a data-driven base; alone, G(x) evaluated on the core's own drifting states hurts days 5-10. A lead-wise blend of the base with both cores (with and without G(x)) beat the blend with the G(x) core alone by +0.7 / +1.3 / +2.2 / +2.7 / +3.5 % (647 cells better, 0 worse): the two cores made different errors. This control was not repeated at 1.5 degrees.

**(i) Seed noise and averaging versus capacity (5.625 degrees).** Two cores that differ only in the seed: alone +0.1 / -0.1 / +0.2 / +0.2 / +0.1 % against each other, i.e. seed noise of 0.1-0.4 % on the 65-channel mean (1-1.5 % for a single variable). Looping both seed cores with the fine-tuned base vs one core: +1.7 / +1.3 / +1.0 / +0.6 / 0.0 % (505 cells better, 25 worse). One core with the parameters of both (width 48 -> 72) vs one core: +4.6 / +3.1 / +2.1 / +1.4 / +1.0 %; vs the two-core loop +3.0 / +1.8 / +1.1 / +0.9 / +0.9 % (day-10 bootstrap 95 % interval +0.3 to +1.6 %). The gain of a second core is mostly an averaging effect; extra capacity in one core is worth more.

**(j) The core's share shrinks when the base becomes stronger (5.625 degrees, small base of 0.43 M parameters).** Loop of the fine-tuned base with one wide core vs the fine-tuned base alone (days 1 / 3 / 5 / 7 / 10): undertrained base (2,000 iterations, about 11 epochs) +23.8 / +9.4 / +5.8 / +3.9 / +3.0 %; base trained 8x longer on 4 years +9.6 / +2.8 / +2.7 / +2.4 / +2.2 %; base trained 8x longer on 32 years +8.8 / +1.7 / +1.5 / +1.2 / +1.0 % (information part +8.3 / +1.1 / +0.7 / +0.4 / +0.2 %). What remained with the strongest base: surface variables (t2m +39 / +19 / +14 / +12 / +12 %), humidity and the tropics; z500 and u850 below +1 % from day 3. Base iterations mattered more than years: 8x iterations on 4 years +27.3 / +20.4 / +13.9 / +9.1 / +5.2 %; 32 instead of 4 years at the same 8x iterations +1.2 / +1.9 / +1.9 / +1.7 / +1.2 %; more years at the original iteration count +0.3 to +0.9 %. Gap of the base: +6.8 % (4 years, 8x iterations) and +1.7 % (32 years, 8x iterations). Fine-tuning the 32-year base only on the last 4 years instead of all years did not help (+0.1 / -0.2 / -0.4 / -0.6 / -0.7 %).

**(k) Integrating the equations instead of evaluating them once (5.625 degrees, memory-less cores of 0.21 M parameters, 3,000 iterations, one seed).** Instead of the instantaneous operator G(x), the input hint was the 24-hour increment of a dry spectral primitive-equation dynamical core (T21, 12 sigma levels, 90-minute implicit-explicit steps, hyperdiffusion) started from the current state, for the same 48 channels. On 48 ERA5 states the integrated 24-hour increment correlated with the observed daily increment 0.74 (u), 0.84 (v), 0.73 (T), 0.56 (q) with amplitude ratio 0.94-1.14, whereas G(x) times one day correlated 0.22 (u), 0.22 (v), 0.17 (T), 0.08 (q) with amplitude ratio 2.8-3.8. Integrated-hint core vs G(x)-hint core: total +6.2 / +8.0 / +7.4 / +6.4 / +4.9 %, information part +5.9 / +6.7 / +4.9 / +3.1 / +1.6 %, 647 of 650 cells better, ACC 0.913 / 0.744 / 0.575 / 0.424 / 0.266 vs 0.900 / 0.695 / 0.502 / 0.343 / 0.191 at equal activity (0.77-0.78 at day 10). Against a core without physics: integrated hint +11.1 / +9.2 / +7.3 / +6.3 / +5.3 %, G(x) hint +5.2 / +1.3 / -0.1 / -0.1 / +0.4 %. With the 8-day memory added, the integrated-hint core beat the G(x)-hint memory core by +4.9 / +8.1 / +7.5 / +6.2 / +6.1 % (information +4.6 / +6.9 / +5.2 / +3.4 / +1.7 %); memory gains (days 1-5) and integration gains (days 3-10) added up. Adding G(x) on top of the integrated hint added nothing (within +1.7 to -1.0 %). Using the dynamical-core forecast as the base state with a learned correction (instead of as an input) inherited the dry core's drift in z and surface pressure (z500 day-10 RMSE 990 vs 823 m2/s2). Cost: training 3x longer. Not run at 1.5 degrees.

**(l) Adding stochasticity to the core (5.625 degrees, 8 members, test 2017).** Variants with noise in the state, noise as an extra input, or noise inside the dynamical-core integration, trained with a two-member fair CRPS and a spread-skill band, reached calibrated spread (spread/error 0.93-1.13) but their member mean was worse than the corresponding deterministic core at most leads (for example noise inside the integration: nRMSE -10.6 / -10.1 / -6.6 / -2.6 / +1.7 %, ACC lower at every lead). An entropy-weighted (beta-NLL) loss improved day 1 (+1.6 %, information +1.8 %) but added no long-lead information (ACC at days 5-10 equal to the control, lower activity). The deterministic core was kept for the forecast.

**(m) Learned combination instead of the linear lead-wise blend (5.625 degrees, experts = fine-tuned base + cores, weights fitted on 2016).** Static weights per latitude band and grid point: +0.7 / +0.4 / +0.3 / +0.3 / +0.6 % over the lead-and-channel blend (information +0.7 / +0.4 / +0.2 / +0.1 / +0.1 %, 628 cells better, 0 worse). A gating CNN that also saw the forecasts (mixture-of-experts) added no information over a gate that saw only place and lead (0.0 / -0.1 / 0.0 / 0.0 / 0.0 %) and overfitted within 3-5 epochs. Hard per-point selection by a spherical Fourier neural operator trained on "which expert is closer" labels lost -3.6 / -4.3 / -4.0 / -3.9 / -3.9 % (label accuracy 55-64 %). A learned per-point mixing ratio by variable and zonal-wavenumber group gave +1.1 / +0.8 / +0.6 / +0.7 / +1.0 % (612 cells better, 0 worse). Better experts mattered more than finer weights: adding a wide core as a fourth expert improved the static blend by +3.5 / +2.3 / +1.6 / +1.4 / +1.4 %.

**(n) Stability of validation-year blend weights on an untouched year (earlier blend_band model, 5.625 degrees, weights fitted on 2016).** On 2020, never used for any choice, z500 RMSE at 24 / 72 / 144 h was 189 / 452 / 726 m2/s2 versus 188 / 451 / 723 on the test years 2017-18 (t850 1.58 / 2.45 / 3.31 vs 1.56 / 2.45 / 3.29 K); the ranking of all models was unchanged. No such check exists yet for the 32-year model.

### 2.8 Reference models (earlier experiments; protocols differ from the main run)

Comparability: only the 32-year and 4-year 1.5-degree runs share all conditions. All rows below differ from the main run in at least one of test year, scoring grid, target time (daily mean vs instantaneous) and initial-condition resolution, and are given for positioning only.

| Experiment | Models | Scoring grid | Test year / initial conditions | Target | Initial state | Training |
|---|---|---|---|---|---|---|
| Main run | KAI, cores, ++ blend | 1.5 deg | 2017 / 119 | daily mean, days 1-10 | 1.5 deg daily mean | 1980-2011, one GPU |
| NeuralGCM daily | NeuralGCM 2.8 deg deterministic | 5.625 deg | 2020 / 18 | daily mean, days 1-10 (start 12 UTC) | 0.25 deg ERA5 | 1979-2017, TPU |
| NeuralGCM paired | NeuralGCM 2.8 deg vs blend_band | 5.625 deg | 2020 / 18 | 12 UTC instantaneous, 24 / 72 / 144 h | 0.25 deg (NeuralGCM), 5.625 deg (ours) | |
| ClimODE paired | ClimODE public checkpoint vs blend_band | 5.625 deg | 2017-18 / 34 | 6-hourly instantaneous, 24 / 72 / 144 h | 5.625 deg | ClimODE 2006-2015, GPU |
| WeatherBench 2 | published forecasts | 5.625 deg | 2020 / 175-179 | instantaneous, 24 / 72 / 144 h | 0.25-1 deg | various |

**NeuralGCM 2.8 deg, daily means, 2020, 18 initial conditions, 5.625-degree scoring (RMSE, days 1 / 3 / 5 / 7 / 10):** z500 32 / 116 / 275 / 470 / 695 m2/s2 (ACC 0.999 / 0.989 / 0.938 / 0.818 / 0.614; activity 0.96-0.99); t850 0.35 / 0.71 / 1.28 / 2.08 / 2.96 K; u850 0.56 / 1.22 / 2.31 / 3.57 / 4.96 m/s; v850 0.61 / 1.25 / 2.37 / 3.58 / 5.02 m/s; q700 0.24 / 0.45 / 0.66 / 0.90 / 1.21 g/kg. Climatology on that grid and year: z500 about 790-805, t850 about 3.1-3.2 K, u850 about 4.9-5.0 m/s. For comparison, ++ blend (2017, 1.5 deg) z500 55.1 / 178 / 346 / 512 / 685: NeuralGCM is far better at days 1-7; at day 10 the RMSE values are similar but NeuralGCM keeps its forecast amplitude (activity 0.96) while the ++ blend is damped toward climatology, so equal RMSE does not mean equal skill.

**NeuralGCM paired with the earlier blend_band model (5.625 deg, 2020, 18 initial conditions, instantaneous):** z500 RMSE 24 / 72 / 144 h NeuralGCM 47 / 141 / 414, blend_band 197 / 457 / 721, persistence 582 / 925 / 1049. When NeuralGCM was started from our 5.625-degree, 12-level initial state (9 initial conditions), its z500 RMSE became 172 / 307 / 587; initial-state information explained about 81 % of the 24 h gap. Cost on the same 4 CPU cores: NeuralGCM 15 min per initial condition (1 member), blend_band 30 s (8 members).

**ClimODE paired with blend_band (5.625 deg, 2017-18, 34 initial conditions, instantaneous):** z500 RMSE 24 / 72 / 144 h ClimODE 222 / 516 / 865, blend_band 193 / 459 / 722 (paired difference significant at every lead); t2m 2.75 / 4.36 / 6.00 vs 1.44 / 2.21 / 2.80 K; t850 1.33 / 2.54 / 4.08 vs 1.58 / 2.49 / 3.39 K. ClimODE's predicted sigma had spread-skill ratio 0.87 / 0.33 / 0.12; blend_band 1.24 / 1.14 / 1.11.

**WeatherBench 2 and earlier models, 5.625 deg, 2020, instantaneous (z500 RMSE 24 / 72 / 144 h; t850 RMSE 24 / 72 / 144 h):**

| Model | Initial conditions | z500 | t850 |
|---|---|---|---|
| GraphCast | 179 | 34 / 112 / 346 | 0.36 / 0.72 / 1.67 |
| NeuralGCM 0.7 deg deterministic | 179 | 33 / 103 / 340 | 0.38 / 0.72 / 1.67 |
| GenCast (8 members, mean) | 179 | 35 / 116 / 336 | 0.39 / 0.76 / 1.61 |
| FuXi | 175 | 35 / 113 / 333 | 0.37 / 0.73 / 1.59 |
| Pangu-Weather | 179 | 38 / 122 / 372 | 0.41 / 0.80 / 1.81 |
| IFS HRES | 179 | 42 / 125 / 388 | 0.52 / 0.90 / 1.91 |
| blend_band (37 years, GPU) | 179 | 144 / 353 / 608 | 1.35 / 2.01 / 2.78 |
| ClimODE | 179 | 225 / 509 / 874 | 1.32 / 2.46 / 3.94 |
| Persistence | 179 | 576 / 924 / 1043 | 2.71 / 3.99 / 4.33 |

The 32-year ++ model has not been scored under the 5.625-degree instantaneous protocol of ClimODE or WeatherBench 2, nor on 2020.

## 3. Qualitative Observations

* All five headline variables and almost all channels improved when the training period grew from 4 to 32 years, with the largest gains at short leads (KAI day-1 RMSE +25 to +39 %). The 32-year KAI alone was better than the 4-year ++ blend at days 1-5.
* The 32-year KAI was worse than climatology at day 10 for all five headline variables (for example z500 819 vs 781 m2/s2): it keeps the full forecast amplitude while its errors grow. The ++ blend beat climatology at day 10 for all five.
* The 43 cells where the ++ blend was worse than KAI were all at days 1-2 (most pressure levels of q, t, u, v and tcwv at day 1; a few t levels at day 2), with losses of 1-3 %. They were inherited from the rollout fine-tuning of the base (KAI-ro is about 2 % worse than KAI at day 1); the ++ blend was better than KAI-ro in all 650 cells, and the blend built on the original KAI had no losing cell.
* The blend weights shifted from the base forecaster at short leads (mean 0.71 at day 1) to the cores at long leads (0.34 on the base at day 10).
* The tendency core alone was much weaker than KAI at day 1 (nRMSE -35.8 %), crossed KAI near day 7 and was better at day 10 (+11.6 %). Against the damping control it lost at every lead (-29.0 % at day 1 to -5.2 % at day 10): its long-lead advantage over KAI is a damping effect, and its value appears only in combination with the base forecaster.
* About seven eighths of the ++ blend's day-10 gain over KAI-ro (+12.5 of +14.4 %) was reproduced by the damping control. The core's own share was +2.1 % at day 10 and +3.2 to +5.8 % at days 1-7. With 4 years of training the blend lost to the damping control at day 10 (-2.4 %); with 32 years it won at every lead.
* The ++ loop (daily feedback) had no damping and was much worse than the blend at day 10 (nRMSE 0.508 vs 0.448), while being as good at days 1-3.
* Adding the second seed core gave a small but consistent improvement (+0.3 / +0.2 / +0.4 / +1.2 % at days 1 / 3 / 5 / 10, 631 of 650 cells better, none worse). The two seeds had validation losses 0.1621 and 0.1614.
* The generalisation gap separated the components: +9.2 % for KAI (data-limited; more years should help) and +1.6 % for the core (capacity- or iteration-limited; a wider core should come first). This matched the prediction from the 5.625-degree scaling ladder (about 1.3 % for a 32-year core).
* Surface pressure and skin temperature gained most (sp +42 % at day 1 for the blend, +32 % for the core alone). Part of this is a loss-weighting difference: the core loss divides errors by the daily-increment standard deviation, which weights slowly varying channels such as sp about 200 times more than v850, while the base forecaster's relative L2 loss does not.
* In development at 5.625 degrees, the physics input G(x) and the memory added at days 1-3 (+12.7 % at day 1 together), but G(x) alone hurt the core's own long-lead rollouts (the operator is evaluated on the core's drifting states); this weakness disappeared when the core was combined with the base forecaster.
* The results were stable across three unseen test years (2017, 2018, 2020) with the same checkpoints and the same 2016 blend weights: the day-10 nRMSE gain over KAI was +17.3 / +17.4 / +17.0 %, the ++ blend beat the damping control at every lead in every year on the 63-channel mean (core share at day 10 about +1.9 / +2.1 / +2.9 %, approximate), the ++ blend beat climatology at day 10 for all five headline variables in every year while KAI did not, and the core alone lost to the damping control at every lead in every year. 2020 gave slightly larger long-lead gains for z500 and t2m.
* Partial evidence on the open limitations comes only from the 5.625-degree development experiments: a same-size core without G(x) was weaker at days 1-3 in the coupled loop (development experiment h), seed noise was 0.1-0.4 % (development experiment i), and blend weights fitted on one validation year transferred to an untouched year for the earlier model (development experiment n). None of these was repeated at 1.5 degrees with 32 years.
* Limitations recorded: three test years (2017, 2018, 2020) but a single validation year (2016) for the blend weights and no refit on another year; one seed for the base forecaster; the damping decomposition is approximate because it was computed from rounded per-channel tables (raw score files were not available); an equal-smoothness (spectrum-matched) comparison was not run for the 32-year forecasts; a same-size core without the physics input was not trained at 1.5 degrees, so the share of the gain due to the physics feature versus extra model capacity is not isolated at this resolution; the two cores add 5.77 M parameters (+76 %) to the 7.57 M base and no base forecaster of equal total size was trained.
