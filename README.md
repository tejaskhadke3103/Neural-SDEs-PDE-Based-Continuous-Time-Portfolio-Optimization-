# Neural SDEs & PDE-Based Continuous-Time Portfolio Optimization

*Short-rate SDEs, dual-process embeddings, Lévy neural SDEs and HJB solvers (finite differences and PINNs) under stochastic interest rates.*

This repository connects three strands of work: stochastic differential equations for interest rates, partial differential equations from stochastic control, and neural networks. They are combined in one continuous-time asset-allocation problem: an investor splits wealth between cash, a rolling 5-year Treasury zero-coupon bond and the S&P 500 while the short rate moves stochastically.

The project is organised in four modules that feed into each other:

1. **Short-rate SDEs (Module 1).** Vasicek, CIR, Hull–White, CKLS and a Dynamic Nelson–Siegel term structure, calibrated to U.S. Treasury data (2005–2024), with a stability study of their discretisations (Feller condition, explicit vs. truncated schemes).
2. **Dual-process neural networks (Module 2).** Conditional moments of the short rate from the backward Kolmogorov equation, following *Sugishita & Ohkubo (2023)*. The equation is turned into coefficient ODEs, matched by a sigmoid network's Taylor series, and moved to an **Itô-shifted origin** around the long-run mean θ.
3. **Lévy neural SDEs (Module 3).** *Yang et al. (2023)* LDE-Net: an α-stable-driven neural SDE for S&P 500 forecasting, with phase-space diagnostics (Cao embedding dimension, Wolf Lyapunov exponent) and an out-of-distribution uncertainty network.
4. **Portfolio control (Module 4).** The CRRA Hamilton–Jacobi–Bellman (HJB) equation solved three ways and cross-checked: the Korn–Kraft closed form, Crank–Nicolson finite differences with policy iteration, and a physics-informed neural network (PINN). These feed an out-of-sample backtest of mean-variance and HJB strategies in which LDE-Net's uncertainty signal caps leverage.

All numbers below are produced by the scripts in `experiments/` on FRED and Yahoo Finance data. Training data is 2005-01-03 to 2016-12-30 and the out-of-sample test period is 2017-01-03 to 2024-04-30.

---

## Highlights

* **Three independent HJB solvers agree.** On the calibrated Vasicek market, Crank–Nicolson matches the Korn–Kraft closed form to relative L2 errors of 1e-7 or better, and the tanh PINN to 7.4e-5 or better in g, for γ ∈ {−2, −0.5, 0, 0.5, 0.75}; the target was 1%. Exact affine solutions were derived for the box-constrained Vasicek and 3-factor Nelson–Siegel problems, and the PINN matches them to 2.4e-4 and 1.1e-4.
* **The Itô-shifted origin makes dual-process networks about 50× more accurate** for the second moment of Vasicek and CIR near the long-run mean. The full dual pipeline (2.9 s) is about 5× faster than training a backpropagation network on Monte Carlo samples (14.4 s).
* **Discretisation matters.** Naive Euler for CIR loses 12–23% of paths to negative or NaN rates at the Feller boundary, while full truncation never does. Explicit Euler for the HJB explodes at twice the CFL step, while Crank–Nicolson stays stable.
* **Lévy neural SDE forecasts are no better than a random walk** (one-day RMSE 1.21% vs 1.21%). Their diffusion network is still useful: the out-of-distribution signal nearly triples in the 2020 crash and drives an uncertainty-dependent leverage cap.
* **The out-of-sample backtest (2017–2024) gives an honest negative result.** Unconstrained HJB is ruinous (−64% drawdown), and the constrained PINN-HJB keeps risk at equity-index levels. Still, no dynamic strategy beats a static 60/40 portfolio, because the 2005–2016 training window leads every model to hold leveraged bonds into the 2022 rate shock.

---

## Repository layout

```
neural_sde_portfolio_hjb/
├── README.md
├── requirements.txt              pinned early-2024 releases (numpy 1.26, scipy 1.12, pandas 2.2, torch 2.2)
├── pytest.ini
├── data/                         CSV cache (created by src/data_loader.py; not redistributed)
├── src/
│   ├── data_loader.py            FRED Treasury yields + Yahoo S&P 500, cached, offline synthetic fallback (seed 42)
│   ├── sde_models/
│   │   ├── short_rates.py        Vasicek, CIR (exact / Euler / full truncation / Milstein), CKLS, Hull–White
│   │   ├── calibration.py        exact MLEs, CKLS GMM with Newey–West errors, par-to-zero bootstrap, spline forwards
│   │   └── yield_curve.py        Dynamic Nelson–Siegel (VAR(1) → OU), rolling constant-maturity bond, λ_r
│   ├── dual_embedding/
│   │   ├── dual_odes.py          backward-Kolmogorov monomial ODEs, Itô-shifted origin
│   │   └── taylor_nn.py          sigmoid network trained by exact Taylor-coefficient matching
│   ├── lde_net/
│   │   ├── chaos_embedding.py    delay embedding, Cao's E1/E2, Wolf's largest Lyapunov exponent
│   │   ├── levy_noise.py         Chambers–Mallows–Stuck α-stable sampler, Δt^{1/α} increments
│   │   └── model.py              LDE-Net / SDE-Net, LSTM and ARIMA(p,1,0) baselines
│   └── portfolio_control/
│       ├── market.py             three-asset market, exact box QP, Korn–Kraft and constrained affine solutions
│       ├── hjb_fdm.py            Crank–Nicolson + Howard policy iteration (explicit Euler for the CFL study)
│       ├── hjb_pinn.py           PINN for 1-D short-rate and 3-D Nelson–Siegel states, parametric cap input
│       ├── mean_variance.py      SLSQP Markowitz, moving-origin dual-moment forecaster, Zhou–Li LQ control
│       └── backtest.py           weekly rebalancing engine with costs, CAGR / Sharpe / Sortino / MDD / CE wealth
├── experiments/
│   ├── exp1_rates_and_stability.py
│   ├── exp2_dual_shifted_origin.py
│   ├── exp3_ldenet_jumps.py
│   ├── exp4_portfolio_hjb.py
│   └── run_all.py                runs everything, writes results/run_all_summary.json
├── tests/                        63 white-box tests against closed forms (≈30 s)
└── results/                      figures (.png) and tables (.csv) written by the experiments
```

---

## Methods

### 1. Short-rate SDEs, calibration and the yield curve (`src/sde_models/`)

| Model | Dynamics | Simulation schemes | Calibration |
|---|---|---|---|
| Vasicek (1977) | $dr_t=\kappa(\theta-r_t)\,dt+\sigma\,dW_t$ | exact Gaussian AR(1), Euler | exact conditional MLE |
| CIR (1985) | $dr_t=\kappa(\theta-r_t)\,dt+\sigma\sqrt{r_t}\,dW_t$ | exact $\chi'^2$, naive Euler, full-truncation Euler, reflected Milstein | weighted OLS start + exact $\chi'^2$ MLE |
| Hull–White (1990) | $dr_t=[\theta(t)-a r_t]\,dt+\sigma\,dW_t$ | exact (OU + deterministic shift) | fitted exactly to the spline forward curve |
| CKLS (1992) | $dr_t=(\alpha+\beta r_t)\,dt+\sigma (r_t^+)^\gamma\,dW_t$ | full-truncation Euler | exactly identified GMM, Newey–West HAC errors |

**Vasicek MLE.** With $b=e^{-\kappa\Delta t}$ the exact transition is an AR(1),

```math
r_{k+1} = \theta(1-b) + b\,r_k + \varepsilon_k,\qquad \varepsilon_k\sim\mathcal N\!\Big(0,\ \sigma^2\tfrac{1-b^2}{2\kappa}\Big),
```

so the conditional MLE is OLS and maps one-to-one onto $(\kappa,\theta,\sigma)$.

**CIR.** The exact likelihood uses $2c\,r_{k+1}\mid r_k\sim\chi'^2\big(4\kappa\theta/\sigma^2,\ 2c\,r_k e^{-\kappa\Delta t}\big)$ with $c=2\kappa/(\sigma^2(1-e^{-\kappa\Delta t}))$. The Feller ratio $2\kappa\theta/\sigma^2\ge 1$ decides whether zero is attainable.

**Hull–White.** A natural cubic spline of $G(t)=-\ln P^M(0,t)$ gives the forward curve $f^M(0,t)=G'(t)$ and its slope analytically. The drift

```math
\theta(t) = \frac{\partial f^M(0,t)}{\partial t} + a f^M(0,t) + \frac{\sigma^2}{2a}\left(1-e^{-2at}\right)
```

then reproduces today's discount curve exactly.

**CKLS GMM.** With $e_{k+1}=r_{k+1}-r_k-(\alpha+\beta r_k)\Delta t$, the estimator uses the four moment conditions
$\mathbb E\big[(e,\ e\,r_k,\ e^2-\sigma^2 r_k^{2\gamma}\Delta t,\ (e^2-\sigma^2 r_k^{2\gamma}\Delta t)\,r_k)\big]=\mathbf 0$.

**Dynamic Nelson–Siegel (Diebold & Li 2006).** For a maturity $\tau$ in months and $\lambda=0.0609$,
$y_t(\tau) = L_t + S_t\frac{1-e^{-\lambda\tau}}{\lambda\tau} + C_t\big(\frac{1-e^{-\lambda\tau}}{\lambda\tau}-e^{-\lambda\tau}\big)$.
The factors are estimated by cross-sectional OLS on every date. Their VAR(1) maps to a vector OU process $d\boldsymbol\beta_t=K(\boldsymbol\mu-\boldsymbol\beta_t)\,dt+\Sigma_\beta\,d\mathbf W_t$ with $e^{-K\Delta t}=\Phi$.

**Restricted calibration.** Over 2005–2024 the 3-month bill behaves like a unit root: the unrestricted MLE drives κ to 0, so θ is not identified. The restricted fits used downstream therefore fix θ to the sample mean and floor κ at 0.15, a half-life of at most 4.6 years.

### 2. Dual-process embedding with an Itô-shifted origin (`src/dual_embedding/`)

The conditional moment $M^{(m)}(x_0,t)=\mathbb E[x_t^m\mid x_0]$ solves the backward Kolmogorov equation $\partial_t\varphi=\mathcal L^\dagger\varphi$ with $\varphi(x,0)=x^m$. Expanding $\varphi(x,t)=\sum_n P^{(m)}(n,t)\,x^n$ turns this PDE into linear ODEs for the coefficients. The coefficients are then matched directly against the Taylor coefficients of a sigmoid network, so no Monte Carlo samples and no backpropagation data set are needed (Sugishita & Ohkubo 2023).

**Origin shift.** A Taylor embedding is accurate only near its expansion point, but short rates sit near θ, not near 0. Itô's lemma with $y_t=(r_t-\theta)/s_y$ gives

```math
dy_t=-\kappa y_t\,dt+\tilde\sigma(y_t)\,dW_t,\qquad
\tilde\sigma(y)^2=\frac{\sigma^2}{s_y^2}(s_y y+\theta)^{2\gamma}=\sum_{j\ge 0}c_j y^j,\qquad
c_j=\frac{\sigma^2}{s_y^2}\theta^{2\gamma-j}s_y^j\binom{2\gamma}{j},
```

The diffusion is a finite polynomial for Vasicek ($\gamma=0$) and CIR ($\gamma=\tfrac12$), and a truncated binomial series for a fractional CKLS γ, which converges only for $|r-\theta|<\theta$. The coefficient ODEs are

```math
\frac{d}{dt}P^{(m)}(n,t) = -\kappa n\,P^{(m)}(n,t)+\frac12\sum_{j}c_j\,(n+2-j)(n+1-j)\,P^{(m)}(n+2-j,t),\qquad P^{(m)}(n,0)=\delta_{nm}.
```

For Vasicek and CIR the system closes exactly ($P^{(m)}(n,t)=0$ for $n>m$).

**Taylor matching.** For a network $\hat M(y_0)=\sum_i q_i\,\sigma(r_iy_0+s_i)$, the power-series coefficients are $P_{\text{NN}}(l)=\sum_{k\ge l}\sum_i\frac{\sigma^{(k)}(0)}{l!(k-l)!}q_ir_i^{\,l}s_i^{\,k-l}$. The derivatives $\sigma^{(k)}(0)=p_k(1/2)$ are evaluated exactly from the recursion $p_0(u)=u$, $p_{k+1}(u)=u(1-u)p_k'(u)$; this gives 0.5, 0.25, 0 and −1/8 for $k=0..3$. The weights minimise $\sum_l(P^{(m)}(l,t)-P_{\text{NN}}(l))^2$ by multi-start least squares, with $|r_i|,|s_i|\le 1$ so that the matched polynomial still describes the network.

**Moving origin (used in Module 4).** For the backtest the expansion point follows the rate across a geometric ladder of origins $o_k$, with $|r-o_k|/o_k\le 0.23$. A second network fits the central-moment polynomial $P^{(2)}-(P^{(1)})^2$ directly, which avoids the cancellation in $\mathbb E[x^2]-\mathbb E[x]^2$.

### 3. α-stable Lévy neural SDEs: LDE-Net (`src/lde_net/`)

LDE-Net (Yang, Gao, Lu, Duan & Liu 2023) replaces the Brownian motion of SDE-Net (Kong et al. 2020) with a symmetric α-stable Lévy motion. It discretises $[0,T]$ into $K$ weight-shared Euler layers:

```math
X_{k+1}=X_k+f(X_k;\theta_f)\,\Delta t+g(X_0;\theta_g)\,(\Delta t)^{1/\alpha}L_k,\qquad L_k\sim S_\alpha(1,0,0).
```

The $(\Delta t)^{1/\alpha}$ factor is the self-similarity of α-stable motion. With the Brownian $(\Delta t)^{1/2}$ instead, the summed noise is mis-scaled by $K^{1/\alpha-1/2}$; a test checks both cases through the characteristic function $e^{-|u|^\alpha}$. The noise uses the Chambers–Mallows–Stuck sampler, clipped at ±10.

The drift network is spectrally normalised, so it is Lipschitz. The diffusion network $g$ is trained with binary cross-entropy to output ≈0 on training windows and ≈1 on perturbed windows, which makes it an out-of-distribution (epistemic-uncertainty) signal. Cao's E1/E2 statistics choose the embedding dimension m*, and Wolf's algorithm estimates the largest Lyapunov exponent.

### 4. Portfolio control (`src/portfolio_control/`)

Wealth is split between cash, the rolling 5-year zero bond and the equity index:

```math
dX_t=X_t\big(r_t+\boldsymbol\pi_t^\top\boldsymbol\eta_t\big)dt+X_t\boldsymbol\pi_t^\top\boldsymbol\Sigma(r_t)\,d\mathbf W_t,\qquad
\boldsymbol\Sigma(r)=\begin{bmatrix}-B\,\sigma_r(r)&0\\ \sigma_S\rho&\sigma_S\sqrt{1-\rho^2}\end{bmatrix},\qquad \eta^B=-\lambda_rB\sigma_r(r).
```

**HJB in certainty-equivalent form.** For CRRA utility $U_\gamma(x)=(x^\gamma-1)/\gamma$ (with $U_0=\ln x$), take $V=\frac{x^\gamma}{\gamma}e^{\gamma\psi}-\frac1\gamma$. The HJB equation then reduces, for every $\gamma<1$ including the Kelly investor $\gamma=0$, to

```math
\psi_t+a\psi_r+\frac{\sigma_r^2}{2}\big(\psi_{rr}+\gamma\psi_r^2\big)+r
+\sup_{\boldsymbol\pi\in\mathcal K}\Big\{\boldsymbol\pi^\top\boldsymbol\eta-\frac{1-\gamma}{2}\boldsymbol\pi^\top\boldsymbol\Sigma\boldsymbol\Sigma^\top\boldsymbol\pi+\gamma\sigma_r\psi_r\,\boldsymbol\pi^\top\boldsymbol\Sigma\mathbf e_1\Big\}=0,\qquad\psi(T,\cdot)=0 .
```

Here ψ is the certainty-equivalent log return, $\mathrm{CE}=x\,e^{\psi}$, and the value factor is $g=e^{\gamma\psi}$, with $g(T)=1$.

**Korn & Kraft (2001), Vasicek, unconstrained.** $\psi_r=B(T-t)$ for every γ, and the policy splits into a myopic and an intertemporal-hedging demand:

```math
\boldsymbol\pi^*=\underbrace{\frac{1}{1-\gamma}(\boldsymbol\Sigma\boldsymbol\Sigma^\top)^{-1}\boldsymbol\eta}_{\text{myopic}}
+\underbrace{\Big(-\frac{\gamma}{1-\gamma}\frac{B(T-t)}{B},\ 0\Big)^{\!\top}}_{\text{hedging}} .
```

The hedge vanishes at γ = 0 and does not depend on σ_r, because $(\boldsymbol\Sigma\boldsymbol\Sigma^\top)^{-1}\boldsymbol\Sigma\mathbf e_1=\boldsymbol\Sigma^{-\top}\mathbf e_1$.

**Exact constrained benchmarks.** Under Vasicek, η and Σ do not depend on r. Even with a leverage box $\mathcal K=[0,\bar\pi]^2$ the solution therefore stays affine, $\psi=A_{\mathcal K}(\tau)+B(\tau)r$, where $A_{\mathcal K}'$ contains the box-QP value. The same holds for the 3-factor Nelson–Siegel state: $\psi=A(\tau)+D(\tau)^\top Z$ with $D(\tau)=(I-e^{-K^\top\tau})(K^\top)^{-1}\phi_r$. Only state-dependent volatility (CKLS) genuinely needs a numerical PDE solver.

**Crank–Nicolson (`hjb_fdm.py`).** For a fixed policy the $g$-equation is linear. CN steps are alternated with Howard policy updates, and each update solves the 2-D box-constrained concave QP exactly by checking the interior point, the four edges and the corners. At r = 0 under CKLS the diffusion vanishes and the drift points inward, so no boundary condition is needed there (Fichera) and an upwind stencil is used. Explicit Euler is included only to show that it blows up beyond the parabolic CFL limit $\Delta t\le\Delta r^2/\sigma_r^2$.

**PINN (`hjb_pinn.py`).** The ansatz is $\psi_\theta=(T-t)\,\mathrm{MLP}_\theta$ and $g_\theta=\exp\big((T-t)\,\gamma\,\mathrm{MLP}_\theta\big)$, with a 3×64 tanh network in float64. The terminal condition therefore holds exactly. Training minimises the squared HJB residual on random collocation points, with derivatives from `torch.autograd` (`create_graph=True`), using Adam and then L-BFGS. The inner maximiser is the exact box QP evaluated under `no_grad`; by the envelope theorem it can be held fixed while differentiating. Optional network inputs, the leverage cap and the equity premium, let one network serve every cap level and every drift forecast. A ReLU network has zero second derivative, so it cannot represent $\tfrac12\sigma_r^2\psi_{rr}$.

**Uncertainty-capped leverage.** $\pi_{\max}(t)=\bar\pi\,(1-0.5\,g_{\text{LDE}}(X_t))$, where $g_{\text{LDE}}\in(0,1)$ is LDE-Net's out-of-distribution signal.

**Mean-variance stages.** Stage 1 is rolling Markowitz, solved with SLSQP. Bond moments come from the moving-origin dual network and the equity drift from LDE-Net. Stage 2 is the Zhou & Li (2000) LQ embedding, with feedback $\mathbf u^*=(\boldsymbol\Sigma\boldsymbol\Sigma^\top)^{-1}\boldsymbol\eta\,(\xi^*h(t)-X_t)$ and frontier $\mathrm{Var}X_T=\frac{e^{-I}}{1-e^{-I}}(\mathbb EX_T-x_0e^{\int r})^2$.

---

## Results

### Experiment 1: calibration and discretisation stability

Full-sample (2005–2024) daily fits on the 3-month T-bill (`results/exp1_calibration.csv`):

| Model | κ | θ | σ | elasticity γ | note |
|---|---|---|---|---|---|
| Vasicek, unrestricted MLE | 2.5e-8 | — | 0.0074 | 0 | unit root: κ at the 0 boundary, θ not identified |
| Vasicek, θ = mean, κ ≥ 0.15 | 0.150 | 1.52% | 0.0074 | 0 | half-life 4.6 y |
| CIR, θ = mean, κ ≥ 0.15 | 0.288 | 1.52% | 0.092 | ½ | Feller ratio 1.04 (barely satisfied) |
| CKLS, unrestricted GMM | −0.032 | — | 0.0139 | 0.123 (s.e. 0.053) | explosive drift |
| CKLS, Vasicek drift + GMM diffusion | 0.150 | 1.52% | 0.0139 | 0.123 | used downstream |

* **Hull–White** reproduces the observed discount curve to machine precision (max $|P_{HW}/P_{mkt}-1|\le 2.2\times10^{-16}$) on 2007-06-29, 2015-12-31, 2021-12-31 and 2024-04-30.
* **Dynamic Nelson–Siegel** fits all six maturities with 7.5–13.9 bp RMSE. Its factors track the empirical level, slope and curvature proxies with correlations 0.89, 0.996 and 0.97.
* **Discretisation.** The term-premium parameter $\lambda_r=-0.54$ is matched to the mean 5-year yield. Naive Euler for CIR loses 12–23% of paths to negative or NaN values even exactly at the Feller boundary, and 84% at a Feller ratio of 0.25. Full truncation and reflected Milstein never fail. Milstein's terminal mean bias is 0.9 bp, against 5.2 bp for full truncation and 74 bp for naive Euler with failed paths dropped.

![Feller diagnostic](results/exp1_feller_diagnostic.png)

### Experiment 2: dual-process networks and the shifted origin

| Calibrated model, horizon 1 y | moment | MSE near θ (shifted origin) | MSE near θ (unshifted) |
|---|---|---|---|
| Vasicek | E[r] | 5.8e-15 | 5.4e-11 |
| Vasicek | E[r²] | **2.0e-8** | 9.1e-7 |
| CIR | E[r] | 4.2e-14 | 9.7e-12 |
| CIR | E[r²] | **9.4e-9** | 5.0e-7 |

Moving the expansion point to θ makes the second moment about 50× more accurate where the rate actually spends its time. The radial plot also shows the price of this: the embedding is local, and three standard deviations away the unshifted network catches up. This is the reason Module 4 uses a moving origin.

For CKLS (γ = 0.12, no closed form), the shifted network's error against a 10⁵-path Monte Carlo (1.4e-5 near θ for E[r]) equals that of the un-fitted N = 12 dual polynomial. The network fit is therefore essentially exact, and the remaining error is the truncation of the non-affine binomial series. The whole dual pipeline (ODE solve and Taylor fit) takes 2.9 s, against 6.6 s for Monte Carlo alone and 14 s more to train a backpropagation network on Monte Carlo samples.

![Radial error of the dual embedding](results/exp2_radial_mse_affine.png)

### Experiment 3: chaos diagnostics and LDE-Net on the S&P 500

* **Cao** gives m* = 7. E2 stays within [0.97, 1.02] for every m ≤ 35, which is the signature of a stochastic signal rather than low-dimensional chaos.
* **Wolf** gives a largest Lyapunov exponent of 0.139 per day, about a 7-day horizon. A positive exponent is expected from noise alone, so together with the Cao result this is not evidence of deterministic chaos.

Out-of-sample error of the price forecast, in % of the price, averaged over 3 seeds (`results/exp3_metrics.csv`):

| Model | RMSE h=1 | RMSE h=2 | RMSE h=3 | RMSE h=4 | MAE h=1 |
|---|---|---|---|---|---|
| Random walk | 1.213 | 1.574 | 1.946 | 2.258 | 0.771 |
| ARIMA(1,1,0) | 1.199 | 1.573 | 1.943 | 2.250 | 0.771 |
| LSTM | 1.193 | 1.580 | 1.968 | 2.283 | 0.763 |
| SDE-Net (α = 2) | 1.210 | 1.580 | 1.947 | 2.260 | 0.770 |
| LDE-Net (α = 1.3) | 1.210 | 1.580 | 1.947 | 2.260 | 0.770 |
| LDE-Net (α = 1.5) | 1.209 | 1.580 | 1.946 | 2.260 | 0.770 |
| LDE-Net (α = 1.8) | 1.209 | 1.580 | 1.947 | 2.260 | 0.770 |

No model beats the random walk by more than about 1.5%. That is what one should expect for daily index levels, and it differs from the large gains reported on normalised price levels. The value of LDE-Net here is its **uncertainty network**: its OOD signal averages 0.12 in calm periods and 0.33 in February–June 2020, and its correlation with the next day's absolute return is 0.42. Experiment 4 turns this signal into a leverage cap.

![LDE-Net forecasts and uncertainty](results/exp3_forecasts_uncertainty.png)

### Experiment 4: HJB verification, hedging demand and the backtest

**Inputs** (fitted on 2005–2016 only; `results/exp4_inputs.csv`):

* **Rate model:** Vasicek κ = 0.15, θ = 1.24%, σ = 0.85%, and CKLS γ = 0.14.
* **Equity:** premium 5.9%, volatility 19.6%, ρ = 0.39 with the rate shock.
* **Bond:** the one-factor model implies a 5-year-zero volatility of B(5)σ = 3.0%, but the realised volatility is 4.7%. A single factor cannot carry the volatility of both short and long yields. The bond's rate loading is therefore calibrated to the realised volatility, with effective duration B_eff = 5.60. λ_r is rescaled from −0.67 to −0.42 so that the term premium implied by the 5-year yield (2.0%, against 1.8% realised) is unchanged.

**Part A, white-box verification.** Relative L2 errors on an interior grid of (t, r):

| γ | Crank–Nicolson: g | PINN: g | PINN: ψ | PINN: hedging signal ψ_r |
|---|---|---|---|---|
| −2 | 2.8e-9 | 7.4e-5 | 6.9e-4 | 4.7e-3 |
| −0.5 | 3.0e-10 | 2.1e-5 | 4.4e-4 | 4.4e-3 |
| 0 (Kelly) | g ≡ 1 exactly | g ≡ 1 exactly | 3.1e-4 | 4.8e-3 |
| 0.5 | 3.4e-9 | 2.9e-5 | 2.1e-4 | 7.3e-3 |
| 0.75 | 9.9e-8 | 6.7e-5 | 1.5e-4 | 1.2e-2 |

| Case (γ = −2, box [0, 1.5]²) | Reference | Solver | g | ψ |
|---|---|---|---|---|
| Vasicek, box-constrained | exact affine solution | Crank–Nicolson | 1.8e-9 | 2.5e-8 |
| Vasicek, box-constrained | exact affine solution | PINN | 2.4e-4 | 3.1e-3 |
| 3-factor Nelson–Siegel state | affine semi-closed form | PINN (4-D input) | 1.1e-4 | 1.5e-3 |
| CKLS (no closed form) | 801 × 800 Crank–Nicolson | parametric PINN (cap, η_S inputs) | 4.1e-3 | 4.0e-2 (8.2e-3 for r ≥ 0.5%) |

The 1% target is met for g in every case. For CKLS the largest absolute error in the PINN's portfolio weights is 0.03, and the ψ error sits in a boundary layer at r → 0, where $\sigma_r\propto r^{0.14}$ is not differentiable.

Two further checks:
* **Explicit Euler** is stable below the CFL bound $dt^*=\Delta r^2/\sigma^2$ and blows up to $\sup|g|\approx10^{58}$ at 2·dt*, while Crank–Nicolson is stable at the same step (`results/exp4_cfl_stability.png`). Just above the bound (1.05·dt*) the unstable grid mode grows by only 1.1× per step from round-off, which is still invisible after one year.
* **ReLU vs tanh:** a ReLU network has identically zero $\partial_r^2\log g$, and its PDE residual is about twice that of the tanh network (1.2e-3 vs 6.2e-4) (`results/exp4_relu_vs_tanh.png`).

**Part B, myopic vs. intertemporal hedging demand.**
* **Hedging demand** has the closed form $-\frac{\gamma}{1-\gamma}B(T-t)/B$. It grows with the horizon, and its sign flips at the Kelly investor: risk-averse investors (γ < 0) hold extra bonds against falling rates, aggressive ones (γ > 0) hold fewer.
* **Unconstrained leverage** blows up like 1/(1 − γ).
* **Box constraint:** the box-constrained optimum (exact affine solution) stays inside K for every γ.

![Hedging decomposition](results/exp4_hedging_decomposition.png)

**Part C, out-of-sample backtest, 2017-01 to 2024-04.**
* **Execution:** weekly rebalancing, 5 bp per unit of turnover, annual investment horizon (T = 1, reset every January).
* **Evaluation:** CE wealth is computed at γ = −2 (relative risk aversion 3).
* **Signals:** the equity drift forecasts are shrunk a priori (25% network forecast, 75% training mean), and nothing was tuned on the test window.

| Strategy | CAGR | Vol | Sharpe | Sortino | Max DD | CE wealth | Avg gross leverage | Avg turnover |
|---|---|---|---|---|---|---|---|---|
| (1) Rolling Markowitz (dual-NN rate moments, LDE-Net drift) | 4.1% | 19.3% | 0.26 | 0.36 | −33.6% | 1.10 | 2.14 | 0.43 |
| (2) Zhou–Li continuous-time LQ mean-variance | 1.2% | 13.3% | 0.04 | 0.06 | −35.0% | 0.99 | 1.65 | 0.17 |
| (3) SDE-Net drift + unconstrained Korn–Kraft HJB | −0.9% | 33.7% | 0.18 | 0.26 | −64.3% | 0.50 | 5.35 | 1.29 |
| (4) LDE-Net drift + uncertainty-capped PINN-HJB (CKLS) | 3.8% | 18.9% | 0.25 | 0.35 | −33.5% | 1.09 | 2.03 | 0.47 |
| Static constrained Merton | 5.7% | 13.7% | 0.34 | 0.47 | −33.0% | 1.32 | 2.16 | 0.05 |
| 60/40 equity/bond | 7.4% | 11.4% | 0.52 | 0.72 | −19.9% | 1.54 | 1.00 | 0.01 |
| 100% equity (S&P 500 price index) | 11.8% | 19.1% | 0.58 | 0.80 | −33.9% | 1.72 | 1.00 | 0.01 |
| 100% cash | 2.0% | 0.1% | — | — | 0.0% | 1.16 | 0.00 | 0.00 |

![Out-of-sample wealth and drawdowns](results/exp4_wealth_drawdown.png)

**What the backtest shows.**

* **Constraints matter more than the solver.** The unconstrained HJB policy (3) runs 5.4× gross leverage; the ±5 solvency clip binds at 10% of rebalances. It is wiped out in the March-2020 crash and again in the 2022 bond sell-off (−64% drawdown). The same theory inside the box (4) keeps the drawdown at the level of the equity index.
* **The uncertainty cap works mechanically.** π_max(t) falls when LDE-Net's OOD signal spikes in March 2020 and in late 2022. The bond, at its cap almost throughout, is cut with it.
* **None of the dynamic strategies beat a static 60/40 over 2017–2024.** The training window (2005–2016) was a bond bull market, so every model-based allocation holds the bond near its cap of 1.5 (average 1.42) and finances it at the short rate. That position was hit hard when the 5-year yield rose from 1.26% to 3.99% during 2022. The weekly-revised drift forecast also adds turnover without adding information (Experiment 3), which is why (1) and (4) trail the static constrained Merton portfolio.
* **Return-maximisation sweep** (strategy (4) re-solved for each γ, `results/exp4_gamma_sweep.csv`): lowering risk aversion raises the equity weight from 0.61 to 1.37 while the bond stays at the cap. CAGR rises from 3.8% (γ = −2) to 5.7%, 9.0%, 11.4% and 11.9% (γ = 0.75), and the maximum drawdown deepens from −33% to −42%.

![Uncertainty-capped leverage](results/exp4_uncertainty_cap.png)

---

## Tests

`pytest` runs 63 white-box tests in about 30 s. Each checks an implementation against an independent closed form:

* **SDEs and calibration**
  * Vasicek MLE recovers the true parameters within 10%.
  * Hull–White bond prices reproduce the input curve.
  * Full-truncation CIR stays non-negative over 10,000 paths.
  * The CKLS GMM and the exact CIR likelihood are checked.
* **Dual embedding**
  * The ODE closes ($P^{(m)}(n,t)=0$ for $n>m$) for shifted Vasicek and CIR.
  * $\sigma^{(k)}(0)=0.5, 0.25, 0, -1/8$.
  * The dual-NN moment MSE is below 1e-5 near θ.
* **LDE-Net**
  * The CMS sampler at α = 2 is Gaussian and matches the α-stable characteristic function.
  * Δt^{1/α} scaling is invariant and Brownian scaling is not.
  * Forward and backward passes are finite.
  * The drift network is 1-Lipschitz.
  * Cao and Wolf recover known deterministic signals.
* **HJB and control**
  * Crank–Nicolson and the tanh PINN match Korn–Kraft for g within 1.5% relative L2, and the hedging signal ψ_r too.
  * The Kelly investor (γ = 0) has zero hedging demand.
  * A ReLU network has zero second derivative and a tanh network does not.
  * The box QP matches brute force.
  * The constrained affine solution matches the FDM.
  * Explicit Euler blows up beyond the CFL limit.
  * SLSQP matches the closed-form Markowitz weights.
  * Zhou–Li E[X_T] and Var[X_T] match Monte Carlo.
  * The backtest engine is checked on static portfolios.

## Data

* **Treasury yields:** constant-maturity 3M, 1Y, 2Y, 5Y, 10Y and 30Y yields from FRED (DGS3MO … DGS30).
* **Equity:** S&P 500 closes (^GSPC) from Yahoo Finance via `yfinance`.
* **Sample:** 2005-01-03 to 2024-04-30, 4,829 aligned trading days.
* **Cache:** the series are cached in `data/` but not redistributed, because the providers' terms apply.
* **Offline fallback:** without network access, `src/data_loader.py` generates a calibrated synthetic market (seed 42), so every script and test still runs.

## Limitations

* The one-factor short-rate models are calibrated to the 3-month bill, which is close to a unit root over 2005–2024. Mean reversion is therefore imposed (κ ≥ 0.15) rather than estimated.
* The rolling bond's rate loading is calibrated to its realised volatility (see Experiment 4). A one-factor model cannot match the volatilities of short and long yields at the same time.
* The PINN's ψ error for CKLS is concentrated in a boundary layer near r = 0, where $\sigma_r\propto r^{0.12}$ has an infinite slope. The error in g and in the policy stays below 1%.
* The backtest is a single historical path (2017–2024) with one test window. Its conclusions are illustrative, not statistically significant.

## How to run

The steps below reproduce every table and figure from a fresh clone, on macOS or Linux with Python 3.10–3.12.

**1. Get the code and create an environment**

```bash
git clone https://github.com/tejaskhadke3103/Neural-SDEs-PDE-Based-Continuous-Time-Portfolio-Optimization-.git neural_sde_portfolio_hjb
cd neural_sde_portfolio_hjb
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt    # CPU-only torch: add --extra-index-url https://download.pytorch.org/whl/cpu
```

**2. Download the market data (optional, about 10 s)**

```bash
python -m src.data_loader --download    # FRED yields + S&P 500 into data/*.csv
```

If you skip this step, the first experiment downloads the data automatically. With no internet connection, everything falls back to the synthetic market.

**3. Run the tests (about 30 s)**

```bash
python -m pytest -v                # expected: 63 passed
```

**4. Run all experiments (about 5 minutes the first time, 2 minutes afterwards, measured on an Apple-silicon laptop CPU)**

```bash
python experiments/run_all.py                 # exp1 → exp4, summary in results/run_all_summary.json
python experiments/run_all.py --only exp4     # a single experiment
python experiments/run_all.py --synthetic     # fully offline, synthetic data (seed 42)
```

Each experiment can also be run on its own. Run the scripts from `experiments/`; `common.py` adds the repository to the import path:

```bash
cd experiments
python exp1_rates_and_stability.py    # calibration, Hull–White, Nelson–Siegel, Feller study      (~3 s)
python exp2_dual_shifted_origin.py    # dual-process networks, shifted origin, CKLS vs MC          (~1 min)
python exp3_ldenet_jumps.py           # Cao / Wolf, LDE-Net vs baselines, uncertainty signal       (~45 s)
python exp4_portfolio_hjb.py          # HJB verification, decomposition, backtest, gamma sweep     (~3 min first run, ~10 s after)
```

**5. Inspect the outputs.** Figures (`*.png`) and tables (`*.csv`) are written to `results/`. Trained PINN and equity-network weights are cached in `results/models/`, so later runs of Experiment 4 take about 10 seconds.

---

## References

* Vasicek, O. (1977). An equilibrium characterization of the term structure. *Journal of Financial Economics* 5(2), 177–188.
* Cox, J. C., Ingersoll, J. E. & Ross, S. A. (1985). A theory of the term structure of interest rates. *Econometrica* 53(2), 385–407.
* Hull, J. & White, A. (1990). Pricing interest-rate-derivative securities. *Review of Financial Studies* 3(4), 573–592.
* Chan, K. C., Karolyi, G. A., Longstaff, F. A. & Sanders, A. B. (1992). An empirical comparison of alternative models of the short-term interest rate. *Journal of Finance* 47(3), 1209–1227.
* Diebold, F. X. & Li, C. (2006). Forecasting the term structure of government bond yields. *Journal of Econometrics* 130(2), 337–364.
* Lord, R., Koekkoek, R. & van Dijk, D. (2010). A comparison of biased simulation schemes for stochastic volatility models. *Quantitative Finance* 10(2), 177–194.
* Sugishita, K. & Ohkubo, J. (2023). Embedding stochastic differential equations into neural networks via dual processes. arXiv:2306.04847.
* Yang, L., Gao, T., Lu, Y., Duan, J. & Liu, T. (2023). Neural network stochastic differential equation models with applications to financial data forecasting. *Applied Mathematical Modelling* 115, 279–299.
* Kong, L., Sun, J. & Zhang, C. (2020). SDE-Net: Equipping deep neural networks with uncertainty estimates. *ICML 2020*.
* Chambers, J. M., Mallows, C. L. & Stuck, B. W. (1976). A method for simulating stable random variables. *JASA* 71(354), 340–344.
* Cao, L. (1997). Practical method for determining the minimum embedding dimension of a scalar time series. *Physica D* 110, 43–50.
* Wolf, A., Swift, J. B., Swinney, H. L. & Vastano, J. A. (1985). Determining Lyapunov exponents from a time series. *Physica D* 16, 285–317.
* Merton, R. C. (1971). Optimum consumption and portfolio rules in a continuous-time model. *Journal of Economic Theory* 3(4), 373–413.
* Korn, R. & Kraft, H. (2001). A stochastic control approach to portfolio problems with stochastic interest rates. *SIAM Journal on Control and Optimization* 40(4), 1250–1269.
* Zhou, X. Y. & Li, D. (2000). Continuous-time mean-variance portfolio selection: a stochastic LQ framework. *Applied Mathematics and Optimization* 42, 19–33.
* Howard, R. A. (1960). *Dynamic Programming and Markov Processes*. MIT Press.
* Forsyth, P. A. & Labahn, G. (2007). Numerical methods for controlled Hamilton–Jacobi–Bellman PDEs in finance. *Journal of Computational Finance* 11(2), 1–44.
* Raissi, M., Perdikaris, P. & Karniadakis, G. E. (2019). Physics-informed neural networks. *Journal of Computational Physics* 378, 686–707.
* Sirignano, J. & Spiliopoulos, K. (2018). DGM: A deep learning algorithm for solving partial differential equations. *Journal of Computational Physics* 375, 1339–1364.
* Miyato, T., Kataoka, T., Koyama, M. & Yoshida, Y. (2018). Spectral normalization for generative adversarial networks. *ICLR 2018*.
* Hochreiter, S. & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation* 9(8), 1735–1780.
