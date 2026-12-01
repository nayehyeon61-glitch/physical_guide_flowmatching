## Problem Statement

Data-driven global weather forecasters trained on reanalysis now produce skilful
medium-range forecasts, but two weaknesses remain when the training budget is
modest (one GPU, a coarse 1.5-degree daily-mean grid, a 7.6 M-parameter
network). First, a model trained with a single-step loss keeps the full
amplitude of its forecast at long leads; because its errors grow with lead time,
its root-mean-square error (RMSE) at day 10 exceeds that of climatology for all
headline variables. Second, the physical laws of the atmosphere (the hydrostatic
primitive equations) are known exactly, yet there is no agreed way to feed this
knowledge to a data-driven forecaster without hurting it. Putting the equations
into the loss, as in physics-informed neural networks (PINNs), pulls a
data-limited model toward a resting atmosphere and only constrains the
component of the error normal to the equation manifold. Putting the equations
inside the model, as in hybrid dynamical-core models, requires minute-scale
time steps, sigma levels and large compute.

The technical problem is therefore: given a strong data-driven base forecaster
that maps a daily-mean state x_t (65 prognostic channels on 1.5 degrees:
geopotential z, temperature t, specific humidity q, winds u and v on 12
pressure levels, plus 2 m temperature, surface pressure, total column water
vapour, mean sea-level pressure and skin temperature) to x_{t+1}, build a
second, physics-informed model and a way of combining the two that improves the
10-day forecast at every lead, and measure honestly how much of the gain is
physical information and how much is statistical damping toward climatology.

## Core Hypothesis

A *tendency core* that receives the primitive-equation tendencies of the
current state as an **input feature** (not as a loss term and not as an
integrated dynamical core), and that learns the true one-day tendency inside a
fixed ODE solver from rollout errors, makes errors that are structurally
different from those of a single-step data-driven forecaster. Combining the two
with lead- and channel-wise weights fitted on one validation year therefore
improves the forecast at all leads: the base forecaster dominates at day 1, the
core contributes progressively more toward day 10. The hypothesis is
falsifiable through a *damping control*: the same lead-wise blend applied to the
base forecaster and climatology only (no core). If the core carries physical
information beyond damping, the blend with the core must beat the damping
control at every lead.

A secondary hypothesis concerns scaling: the base forecaster is data-limited
and the tendency core is capacity-limited, so increasing the training period
from 4 to 32 years should help both, and should turn the core's long-lead
contribution from damping-dominated into a measurable information gain.

## Proposed Methodology (Detailed Technical Approach)

**Notation.** x_t in R^{C x H x W} with C = 65 prognostic channels (66 with
the prescribed top-of-atmosphere solar radiation), H x W = 121 x 240 (1.5
degrees, poles included). All channels are standardised by their climatological
mean and standard deviation. Leads k = 1..10 days.

**1. Base forecaster K.** A lightweight convolutional forecaster (KAI-alpha: InceptionNeXt-style
blocks with depthwise square / horizontal / vertical kernels, geocyclic
padding, no down- or up-sampling path) with 7.57 M parameters (stage depths
3/3/15/3, widths 48/96/192/288), predicting the full next-day state, trained with a
single-step relative L2 loss on standardised fields (AdamW, learning rate 1e-3,
cosine schedule), then fine-tuned with a 3-day rollout loss for 1,000
iterations (K_ro). The fine-tuned version slightly worsens day 1 and improves
days 3-10.

**2. Physics operator G.** G(x) is the right-hand side of the hydrostatic
primitive equations in pressure coordinates, evaluated forward on today's state
with finite differences on the sphere, with no learned parameters:

- u: -(u/(a cos phi)) d_lambda u - (v/a) d_phi u - omega d_p u + (f + u tan(phi)/a) v - d_lambda Phi / (a cos phi)
- v: -(u/(a cos phi)) d_lambda v - (v/a) d_phi v - omega d_p v - (f + u tan(phi)/a) u - d_phi Phi / a
- T: -(u/(a cos phi)) d_lambda T - (v/a) d_phi T + omega (R_d T_v / (c_p p) - d_p T)
- q: -(u/(a cos phi)) d_lambda q - (v/a) d_phi q - omega d_p q

with omega diagnosed from the continuity equation d_lambda u/(a cos phi) +
d_phi(v cos phi)/(a cos phi) + d_p omega = 0, geopotential Phi from the data, and
T_v = T(1 + 0.608 q). This gives 48 channels (u, v, T, q on 12 levels). G is
computed without gradient, divided by its area-weighted ERA5 RMS per channel,
clamped to +/-5, set to zero below ground and on the two pole rows. G is a
hint, never integrated: on reanalysis it correlates with the true tendency only
about 0.5 (winds) and 0.35 (temperature) and is about twice too large, so
integrating it directly is unstable.

**3. Tendency core C.** The core models the one-day tendency
dx/dt = f_theta(x, G(x), m_t, position, time) and advances the state with a
fixed Heun integrator (4 substeps per day; f is evaluated twice per substep).
Only f_theta is learned. Components:

- Trunk: multi-scale U-Net on 1.5 / 3 / 6 degrees with widths 64 / 128 / 192,
  3x3 convolutions with periodic longitude and reflective latitude padding,
  GroupNorm (BatchNorm caused a systematic global-mean drift in rollout and was
  replaced), no dropout. Input = [x, G(x), m_t, positional and orographic
  features, time features].
- Head: 1x1 convolution initialised at zero (the core starts as persistence),
  output multiplied by the per-channel standard deviation of daily increments.
- Memory m_t: a 48-channel ConvGRU state updated once per day from a two-layer
  encoder (width 128) of [x_t, trend x_t - x_{t-1}, innovation e_t (yesterday's
  forecast error, zero during the forecast), G(x_t), G(x_{t-1})]. The memory is
  warmed up on the 8 days before the initial condition and then follows the
  forecast states. This is a Mori-Zwanzig-style closure: G(x) is the physical
  part of the Markov term and the memory carries what the daily-mean state does
  not resolve.
- Positivity correction for q and total column water vapour (global mass
  preserving).
- Loss: latitude-weighted MSE in units of the daily-increment standard
  deviation over the 8 warm-up forecasts plus a 1-4 day rollout, plus the
  squared lag-1 and lag-2 autocorrelation of consecutive one-day residuals
  (the noise term should be orthogonal to the past). There is **no equation
  residual term in the loss**: physics enters only through G(x).
- Size 2.88 M parameters. Two cores are trained with identical settings and
  seeds 0 and 1 (C_0, C_1).

The resulting contrast with existing approaches: PINN = equation in the loss;
hybrid dynamical core = equation inside the model; tendency core = equation as
an input feature, with the remaining tendency learned inductively from data.

**4. Combination (++ blend).** For lead k and channel c,

x_hat_{k,c} = beta^0_{k,c} + beta^K_{k,c} K_ro(x)_{k,c} + beta^{C0}_{k,c} C_0(x)_{k,c} + beta^{C1}_{k,c} C_1(x)_{k,c}

where each model is run autoregressively on its own for 10 days and the
coefficients are fitted by least squares on the validation year only. A
trajectory variant (++ loop) instead mixes the three one-day forecasts with
channel weights and feeds the mixed state back to all models every day.

**5. Controls.** (i) Damping control: the same lead-wise least-squares blend of
K_ro with climatology only, which captures pure shrinkage toward climatology.
(ii) Core alone. (iii) Blend on the original (non-fine-tuned) base. (iv) One
core versus two (seed twin). (v) The identical configuration trained on 4
years. (vi) Generalisation gap: one-day loss on unseen years divided by the
loss on training years, minus one; >= 5 % suggests more data helps, <= 3 %
suggests more capacity or iterations.

**6. Training and evaluation protocol.** ERA5 daily means at 1.5 degrees,
training 1980-2011 (32 years), validation 2016 (blend weights), test 2017 with
119 initial conditions and 10-day forecasts, repeated on test years 2018 and 2020. Iterations scale with the number
of years: base 160,000 iterations, each core 48,000 iterations (8x the 4-year
run). Scores: latitude-weighted RMSE in physical units, a 65-channel normalised
RMSE (nRMSE), anomaly correlation (ACC), and gain in percent where + means
better.

## Expected Contribution

1. A simple and transparent way to give a data-driven weather forecaster
   physical knowledge: the primitive-equation tendency as an input feature of
   a separately trained tendency core inside a fixed solver, contrasted with
   loss-based (PINN) and model-based (hybrid dynamical core) placements of the
   equations.
2. Evidence that the combination of a 32-year data-driven forecaster with two
   32-year tendency cores improves the 65-channel nRMSE by +0.4 / +3.9 / +7.9 /
   +17.3 % at days 1 / 3 / 5 / 10, improves 602 of 650 channel-lead cells, and
   beats climatology at day 10 for all five headline variables where the base
   forecaster does not. The gains repeat on three unseen test years (2017, 2018, 2020;
   day-10 gain +17.3 / +17.4 / +17.0 %).
3. An honest decomposition of the gain: at day 10 most of the improvement is
   statistical damping toward climatology (+12.5 of +14.4 % over the
   fine-tuned base), the core's own share is +2.1 %, but with 32 years of
   training the blend with the core beats the damping control at every lead
   (313 of 320 channel-lead cells), whereas with 4 years it lost at day 10.
4. A scaling diagnosis: the base forecaster is data-limited (gap +9.2 %), the
   tendency core is capacity-limited (gap +1.6 %), so the next lever differs
   between the two components.
5. A positioning against public baselines with explicit comparability limits
   (ClimODE, NeuralGCM, WeatherBench 2 models): the method is a low-cost
   complement to a data-driven forecaster, not a replacement for large hybrid
   or generative models.
