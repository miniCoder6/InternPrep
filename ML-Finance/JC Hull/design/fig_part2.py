"""Build interior figures for Chapters 19-37 and write manifest_part2.json."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm
import monograph_style as ms

N, n = norm.cdf, norm.pdf
HERE = Path(__file__).resolve().parent


def d1(S, K, r, v, T, q=0.0):
    return (np.log(S / K) + (r - q + 0.5 * v * v) * T) / (v * np.sqrt(T))


def bsm_call(S, K, r, v, T, q=0.0):
    a = d1(S, K, r, v, T, q)
    b = a - v * np.sqrt(T)
    return S * np.exp(-q * T) * N(a) - K * np.exp(-r * T) * N(b)


def bsm_put(S, K, r, v, T, q=0.0):
    a = d1(S, K, r, v, T, q)
    b = a - v * np.sqrt(T)
    return K * np.exp(-r * T) * N(-b) - S * np.exp(-q * T) * N(-a)


def crr_american_put(S0, K, r, sigma, T, steps):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    a = np.exp(r * dt)
    p = (a - d) / (u - d)
    disc = np.exp(-r * dt)
    j = np.arange(steps + 1)
    V = np.maximum(K - S0 * (u ** j) * (d ** (steps - j)), 0.0)
    for i in range(steps - 1, -1, -1):
        j = np.arange(i + 1)
        S_i = S0 * (u ** j) * (d ** (i - j))
        V = np.maximum(K - S_i, disc * (p * V[1:] + (1.0 - p) * V[:-1]))
    return float(V[0])


def crr_european_put(S0, K, r, sigma, T, steps):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp(r * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    j = np.arange(steps + 1)
    V = np.maximum(K - S0 * (u ** j) * (d ** (steps - j)), 0.0)
    for _ in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
    return float(V[0])


def build_ch19_to_ch37_figures():
    manifest = {}

    def reg(ch, fname, caption, alt, width="text", anchor=""):
        manifest.setdefault(ch, []).append({
            "file": f"figures/{fname}.svg",
            "caption": caption,
            "alt": alt,
            "width": width,
            "anchor": anchor,
        })

    # --- CHAPTER 19 ---
    # Register existing ch19_a_greeks_by_maturity created by example_figures.py
    reg(19, "ch19_a_greeks_by_maturity",
        "<b>Figure 19-A (Hull Figs. 19.3, 19.7, 19.8, 19.10).</b> Black–Scholes–Merton call delta, gamma, theta, and vega across spot price and remaining time to maturity ($K=50$, $r=5\\%$, $\\sigma=25\\%$).",
        "Four-panel call delta, gamma, theta, and vega by maturity",
        width="wide", anchor="Section 19.3")

    dS = np.linspace(-10, 10, 300)
    gamma_0, theta_0, dt = 0.035, -8.5, 7 / 365
    pnl_hedged = 0.5 * gamma_0 * dS**2 + theta_0 * dt
    breakeven = np.sqrt(-2 * theta_0 * dt / gamma_0)
    S = np.linspace(30, 70, 300)
    T_grid = np.linspace(0.03, 1.5, 300)
    # Theta of ATM/ITM/OTM call vs remaining time
    def call_theta(s, k, r, sig, t):
        a = d1(s, k, r, sig, t)
        b = a - sig * np.sqrt(t)
        return -s * n(a) * sig / (2 * np.sqrt(t)) - r * k * np.exp(-r * t) * N(b)

    fig, axs = ms.figure("wide", 64, ncols=2)
    ms.zero_line(axs[0])
    axs[0].fill_between(dS, 0, pnl_hedged, where=(pnl_hedged >= 0), color=ms.HEDGE, alpha=0.14)
    axs[0].fill_between(dS, 0, pnl_hedged, where=(pnl_hedged < 0), color=ms.PUT, alpha=0.12)
    axs[0].plot(dS, pnl_hedged, color=ms.CALL, lw=1.8)
    ms.point(axs[0], breakeven, 0, ms.PUT, r"$+\sigma S\sqrt{\Delta t}$", dx=-2, dy=9, ha="center")
    ms.point(axs[0], -breakeven, 0, ms.PUT, r"$-\sigma S\sqrt{\Delta t}$", dx=2, dy=9, ha="center")
    axs[0].set(xlim=(-10, 10), ylim=(-0.35, 1.6), xlabel=r"Weekly stock move, $\Delta S$ (\$)")
    axs[0].set_title(r"Delta-hedged P&L ($\frac{1}{2}\Gamma\Delta S^2 + \Theta\Delta t$)")

    axs[1].plot(T_grid, call_theta(50, 50, 0.05, 0.25, T_grid), color=ms.CALL, lw=1.8)
    axs[1].plot(T_grid, call_theta(65, 50, 0.05, 0.25, T_grid), color=ms.HEDGE, lw=1.5)
    axs[1].plot(T_grid, call_theta(38, 50, 0.05, 0.25, T_grid), color=ms.PUT, lw=1.5)
    ms.end_label(axs[1], 1.5, call_theta(50, 50, 0.05, 0.25, 1.5), "ATM ($S=50$)", dy=-5)
    ms.end_label(axs[1], 1.5, call_theta(65, 50, 0.05, 0.25, 1.5), "ITM ($S=65$)", dy=4)
    ms.end_label(axs[1], 1.5, call_theta(38, 50, 0.05, 0.25, 1.5), "OTM ($S=38$)", dy=2)
    axs[1].set(xlim=(0, 1.62), ylim=(-24, 0), xlabel="Time to maturity, $T$ (years)")
    axs[1].set_title("Call theta vs. maturity ($/yr)")
    ms.save(fig, "ch19_b_gamma_theta")
    reg(19, "ch19_b_gamma_theta",
        "<b>Figure 19-B (Hull Figs. 19.8 &amp; 19.9).</b> Left: Long-gamma vs. negative-theta trade-off—delta-neutral option sellers profit only inside the $\\pm\\sigma S\\sqrt{\\Delta t}$ breakeven band. Right: ATM time decay accelerates sharply as $T \\to 0$.",
        "Delta-hedged gamma-theta breakeven parabola and ATM vs ITM/OTM call theta decay",
        width="wide", anchor="Section 19.6")

    # --- CHAPTER 20 ---
    K_fx = np.linspace(0.75, 1.30, 300)
    iv_fx = 0.115 + 0.38 * (np.log(K_fx / 1.0))**2
    K_eq = np.linspace(70, 130, 300)
    iv_eq = 0.20 - 0.32 * np.log(K_eq / 100) + 0.28 * (np.log(K_eq / 100))**2
    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(K_fx, iv_fx * 100, color=ms.CALL, lw=1.8)
    axs[0].axhline(11.5, color=ms.QUIET, lw=0.8, ls="--")
    ms.label(axs[0], 0.77, 15.3, "Heavy tails both sides\n(bimodal / jump FX risk)", dy=0)
    axs[0].set(xlim=(0.75, 1.30), ylim=(10, 17), xlabel="Strike ratio, $K/S_0$")
    axs[0].set_title("FX option volatility smile (%)")

    axs[1].plot(K_eq, iv_eq * 100, color=ms.PUT, lw=1.8)
    axs[1].axhline(20.0, color=ms.QUIET, lw=0.8, ls="--")
    ms.label(axs[1], 73, 30.0, "Left crash tail\n(leverage + crashophobia)", dy=0)
    axs[1].set(xlim=(70, 130), ylim=(14, 34), xlabel="Strike price, $K$ ($S_0 = 100$)")
    axs[1].set_title("Equity index volatility smirk (%)")
    ms.save(fig, "ch20_a_fx_equity_smiles")
    reg(20, "ch20_a_fx_equity_smiles",
        "<b>Figure 20-A (Hull Figs. 20.1 &amp; 20.3).</b> Implied volatility shapes: currency options exhibit a symmetric U-smile (heavy left and right tails relative to lognormal), whereas post-1987 equity indices exhibit a pronounced downward skew.",
        "Comparison of symmetric FX volatility smile and skewed equity index smirk",
        width="wide", anchor="Section 20.3")

    # --- CHAPTER 21 ---
    steps = np.arange(8, 65)
    S0, K, r, q, sig, T = 50.0, 52.0, 0.05, 0.0, 0.30, 1.0
    euro_true = bsm_put(S0, K, r, sig, T)
    am_ref = crr_american_put(S0, K, r, sig, T, 400)
    am_raw = np.array([crr_american_put(S0, K, r, sig, T, int(m)) for m in steps])
    am_cv = np.array([am_raw[i] + (euro_true - crr_european_put(S0, K, r, sig, T, int(steps[i])))
                      for i in range(len(steps))])

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(steps, am_raw, color=ms.PUT, lw=1.3)
    axs[0].plot(steps, am_cv, color=ms.HEDGE, lw=1.7)
    axs[0].axhline(am_ref, color=ms.TOTAL, lw=0.9, ls="--")
    ms.end_label(axs[0], 64, am_raw[-1], "Standard CRR", dy=7)
    ms.end_label(axs[0], 64, am_cv[-1], "Control variate", dy=-7)
    axs[0].set(xlim=(8, 67), ylim=(5.95, 6.28), xlabel="Number of time steps, $N$")
    axs[0].set_title("CRR American put convergence ($)")

    # Explicit vs Crank-Nicolson finite difference instability when lambda > 0.5
    x_grid = np.linspace(0, 1, 21)
    u_stable = np.sin(np.pi * x_grid) * np.exp(-0.2)
    u_osc = u_stable + 0.14 * ((-1.0) ** np.arange(len(x_grid))) * np.sin(np.pi * x_grid)
    axs[1].plot(x_grid, u_stable, color=ms.CALL, lw=1.8)
    axs[1].plot(x_grid, u_osc, color=ms.PUT, lw=1.3)
    ms.label(axs[1], 0.5, 0.85, r"Smooth ($\alpha = \sigma^2\Delta t / \Delta Z^2 \leq \frac{1}{2}$)", ha="center")
    ms.label(axs[1], 0.5, 0.30, r"Sawtooth oscillation ($\alpha > \frac{1}{2}$)", ha="center")
    axs[1].set(xlim=(0, 1), ylim=(0, 1.08), xlabel=r"Normalized log-price grid, $Z$")
    axs[1].set_title("Explicit finite-difference stability")
    ms.save(fig, "ch21_a_tree_convergence_and_fd")
    reg(21, "ch21_a_tree_convergence_and_fd",
        "<b>Figure 21-A (Hull Figs. 21.11 &amp; 21.18).</b> Left: Control variate suppresses CRR odd–even sawtooth oscillation. Right: Violating the explicit finite-difference Courant condition triggers alternating checkerboard instability.",
        "Binomial tree sawtooth convergence vs control variate and explicit FD oscillation",
        width="wide", anchor="2.4 Convergence")

    # --- CHAPTER 22 ---
    x_l = np.linspace(-2.5, 5.5, 400)
    # Normal loss (thin tail) vs Mixture / Student-t shifted to have identical 99% VaR = 2.326
    pdf_thin = n(x_l)
    # Skewed mixture matching 99% quantile ~2.33
    from scipy.stats import t as tdist
    q99 = norm.ppf(0.99)
    scale_t = q99 / tdist.ppf(0.99, df=3.2)
    pdf_fat = tdist.pdf(x_l / scale_t, df=3.2) / scale_t

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(x_l, pdf_thin, color=ms.CALL, lw=1.6)
    axs[0].plot(x_l, pdf_fat, color=ms.PUT, lw=1.8)
    axs[0].fill_between(x_l, 0, pdf_fat, where=(x_l >= q99), color=ms.PUT, alpha=0.22)
    axs[0].fill_between(x_l, 0, pdf_thin, where=(x_l >= q99), color=ms.CALL, alpha=0.20)
    ms.reference(axs[0], q99, r"$\mathrm{VaR}_{99\%}$", axis="x", at=0.92)
    ms.end_label(axs[0], 3.8, 0.08, "Fat tail\n(large ES)", dy=0)
    axs[0].set(xlim=(-2, 5.5), ylim=(0, 0.62), xlabel=r"Portfolio loss ($M)")
    axs[0].set_title("Same 99% VaR, higher Expected Shortfall")

    mats = np.array([1, 2, 3, 4, 5, 7, 10, 20, 30])
    pc1 = np.array([0.28, 0.34, 0.36, 0.37, 0.36, 0.35, 0.33, 0.30, 0.29])
    pc2 = np.array([-0.55, -0.40, -0.25, -0.10, 0.02, 0.16, 0.29, 0.42, 0.46])
    pc3 = np.array([0.52, 0.20, -0.12, -0.32, -0.38, -0.28, -0.05, 0.32, 0.45])
    axs[1].plot(mats, pc1, color=ms.CALL, lw=1.8)
    axs[1].plot(mats, pc2, color=ms.PUT, lw=1.6)
    axs[1].plot(mats, pc3, color=ms.HEDGE, lw=1.4)
    ms.zero_line(axs[1])
    ms.end_label(axs[1], 30, pc2[-1], "Slope (PC2)", dy=4)
    ms.end_label(axs[1], 30, pc3[-1], "Bend (PC3)", dy=-7)
    ms.end_label(axs[1], 30, pc1[-1], "Shift (PC1)", dy=-2)
    axs[1].set(xlim=(0, 32), ylim=(-0.65, 0.65), xlabel="Treasury maturity (years)")
    axs[1].set_title("US Treasury PCA factor loadings (Table 22.8)")
    ms.save(fig, "ch22_a_var_vs_es_and_pca")
    reg(22, "ch22_a_var_vs_es_and_pca",
        "<b>Figure 22-A (Hull Figs. 22.1–22.2 &amp; Table 22.8).</b> Left: Two portfolios can share identical 99% VaR while differing sharply in Expected Shortfall (tail average). Right: Shift, twist, and butterfly loadings capture &gt;98% of Treasury curve variance.",
        "VaR vs Expected Shortfall comparison and Treasury PCA factor loadings",
        width="wide", anchor="Section 22.1")

    # --- CHAPTER 23 ---
    # S&P 500 GARCH(1,1) parameters from Hull Table 23.2 / Eq 23.13: omega=1.346e-6, alpha=0.0834, beta=0.9101
    omega, alpha, beta = 1.346e-6, 0.0834, 0.9101
    a_revert = 1.0 - alpha - beta
    VL = omega / a_revert
    T_d = np.linspace(1, 252, 252)
    # Term structure sigma(T) = sqrt(252 * (VL + (1 - exp(-a T))/(a T) * (V0 - VL)))
    a_c = -np.log(alpha + beta)
    sig_L = np.sqrt(252 * VL) * 100
    ts_high = np.sqrt(252 * (VL + (1 - np.exp(-a_c * T_d)) / (a_c * T_d) * ((0.35 / np.sqrt(252))**2 - VL))) * 100
    ts_low = np.sqrt(252 * (VL + (1 - np.exp(-a_c * T_d)) / (a_c * T_d) * ((0.10 / np.sqrt(252))**2 - VL))) * 100

    u_shock = np.linspace(-0.04, 0.04, 300)
    nic_garch = (1.5e-6 + 0.08 * u_shock**2 + 0.88 * VL) * 252 * 100**2
    nic_gjr = (1.5e-6 + (0.04 + 0.10 * (u_shock < 0)) * u_shock**2 + 0.88 * VL) * 252 * 100**2

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(T_d, ts_high, color=ms.PUT, lw=1.8)
    axs[0].plot(T_d, ts_low, color=ms.CALL, lw=1.8)
    ms.reference(axs[0], sig_L, rf"$\sqrt{{V_L}} = {sig_L:.1f}\%$", axis="y", at=0.98)
    ms.end_label(axs[0], 252, ts_high[-1], r"High $\sigma_0 = 35\%$", dy=5)
    ms.end_label(axs[0], 252, ts_low[-1], r"Low $\sigma_0 = 10\%$", dy=-5)
    axs[0].set(xlim=(0, 265), ylim=(8, 36), xlabel="Option maturity, $T$ (trading days)")
    axs[0].set_title("GARCH(1,1) volatility term structure (%)")

    axs[1].plot(u_shock * 100, np.sqrt(nic_garch), color=ms.CALL, lw=1.6)
    axs[1].plot(u_shock * 100, np.sqrt(nic_gjr), color=ms.PUT, lw=1.8)
    ms.end_label(axs[1], -4, np.sqrt(nic_gjr[0]), "GJR leverage", dy=5)
    ms.end_label(axs[1], -4, np.sqrt(nic_garch[0]), "Symmetric", dy=-6)
    axs[1].set(xlim=(-4.2, 4.2), ylim=(21, 56), xlabel=r"Daily return shock, $u_{n-1}$ (%)")
    axs[1].set_title("News impact curve (% ann. vol)")
    ms.save(fig, "ch23_a_garch_and_gjr")
    reg(23, "ch23_a_garch_and_gjr",
        "<b>Figure 23-A (Hull Fig. 23.3).</b> Left: GARCH(1,1) volatility term structure mean-reverts toward the long-run anchor $\\sqrt{V_L}$. Right: GJR-GARCH adds a negative-return leverage jump, generating asymmetric volatility response.",
        "GARCH(1,1) term structure mean reversion and GJR-GARCH asymmetric news impact curve",
        width="wide", anchor="Section 23.6")

    # --- CHAPTER 24 ---
    # Merton payoff + Vasicek Gaussian copula loss PDFs for rho = 0.05, 0.20, 0.45
    V_T = np.linspace(40, 180, 300)
    D_face = 100.0
    eq_pay = np.maximum(V_T - D_face, 0)
    debt_pay = np.minimum(V_T, D_face)

    L_g = np.linspace(0.001, 0.35, 500)
    PD = 0.02
    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(V_T, debt_pay, color=ms.HEDGE, lw=1.8)
    axs[0].plot(V_T, eq_pay, color=ms.CALL, lw=1.8)
    ms.reference(axs[0], D_face, "Debt face $D=100$", axis="x", at=0.95)
    ms.end_label(axs[0], 180, debt_pay[-1], "Debt $\\min(V_T, D)$", dy=4)
    ms.end_label(axs[0], 180, eq_pay[-1], "Equity $(V_T-D)^+$", dy=-6)
    axs[0].set(xlim=(40, 186), ylim=(0, 115), xlabel="Terminal firm asset value, $V_T$")
    axs[0].set_title("Merton structural payoffs at $T$")

    for rho, col, lbl in [(0.05, ms.HEDGE, r"$\rho=0.05$"), (0.20, ms.CALL, r"$\rho=0.20$"), (0.45, ms.PUT, r"$\rho=0.45$")]:
        x_v = (np.sqrt(1 - rho) * norm.ppf(L_g) - norm.ppf(PD)) / np.sqrt(rho)
        pdf_v = np.sqrt((1 - rho) / rho) * np.exp(-0.5 * (x_v**2 - norm.ppf(L_g)**2))
        axs[1].plot(L_g * 100, np.clip(pdf_v, 0, 35), color=col, lw=1.7)
    ms.label(axs[1], 3.5, 29, r"$\rho=0.05$ (peaked)", ha="left")
    ms.label(axs[1], 11.0, 9.5, r"$\rho=0.45$ (fat tail)", ha="left")
    axs[1].set(xlim=(0, 22), ylim=(0, 35), xlabel="Portfolio default rate, $L$ (%)")
    axs[1].set_title("Vasicek loss density ($\\mathrm{PD}=2\\%$)")
    ms.save(fig, "ch24_a_merton_and_vasicek")
    reg(24, "ch24_a_merton_and_vasicek",
        "<b>Figure 24-A.</b> Left: Merton's structural decomposition views equity as a call on assets and risky debt as riskless debt minus a put. Right: Higher Vasicek copula correlation shifts probability mass from the mode into catastrophic tail losses.",
        "Merton debt/equity payoffs and Vasicek portfolio loss density by correlation",
        width="wide", anchor="Section 24.6")

    # --- CHAPTER 25 ---
    # CDO tranche expected loss / fair spread vs Gaussian copula correlation rho (100-name portfolio, PD=5%, R=40%)
    rho_g = np.linspace(0.02, 0.96, 120)
    z_grid = np.linspace(-4.5, 4.5, 141)
    dz = z_grid[1] - z_grid[0]
    w_z = norm.pdf(z_grid) * dz
    p_def = 0.05
    c_thresh = norm.ppf(p_def)
    R_rec = 0.40

    def tranche_el(A, D, rho_val):
        p_m = norm.cdf((c_thresh - np.sqrt(rho_val) * z_grid) / np.sqrt(1.0 - rho_val))
        loss_m = (1.0 - R_rec) * p_m
        # Approximate large homogeneous portfolio tranche loss fraction
        tr = np.clip(loss_m - A, 0, D - A) / (D - A)
        return float(np.sum(w_z * tr))

    el_eq = np.array([tranche_el(0.00, 0.03, r_) for r_ in rho_g]) * 100
    el_mz = np.array([tranche_el(0.03, 0.07, r_) for r_ in rho_g]) * 100
    el_sr = np.array([tranche_el(0.07, 0.15, r_) for r_ in rho_g]) * 100

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(rho_g, el_eq, color=ms.CALL, lw=1.8)
    axs[0].plot(rho_g, el_mz, color=ms.OTHER, lw=1.8)
    axs[0].plot(rho_g, el_sr, color=ms.PUT, lw=1.8)
    ms.label(axs[0], 0.25, 58, "Equity (0–3%)", color=ms.CALL)
    ms.label(axs[0], 0.25, 24, "Mezz (3–7%)", color=ms.OTHER)
    ms.label(axs[0], 0.55, 13.5, "Senior (7–15%)", color=ms.PUT)
    axs[0].set(xlim=(0, 1.0), ylim=(0, 95), xlabel=r"Copula correlation, $\rho$")
    axs[0].set_title("Expected tranche loss (% of width)")

    # Base correlation smile (iTraxx / CDX typical pre-crisis upward skew)
    det = np.array([3, 6, 9, 12, 22])
    bc_pre = np.array([18.5, 29.0, 38.0, 46.5, 62.0])
    axs[1].plot(det, bc_pre, "o-", color=ms.CALL, lw=1.8, markersize=4.5)
    ms.label(axs[1], 14, 34, "Compound correlation fails\non non-monotone mezz", ha="left")
    axs[1].set(xlim=(0, 25), ylim=(10, 72), xlabel="Equity tranche detachment $K$ (%)")
    axs[1].set_title("Base correlation skew (%)")
    ms.save(fig, "ch25_a_cds_and_cdo_correlation")
    reg(25, "ch25_a_cds_and_cdo_correlation",
        "<b>Figure 25-A (Hull Fig. 25.3 &amp; Table 25.8).</b> Left: Rising correlation transfers expected loss from equity to senior tranches, creating a non-monotone hump in the 3–7% mezzanine slice. Right: Market base correlations solve the double-root ambiguity.",
        "CDO tranche expected loss vs correlation and base correlation detachment skew",
        width="wide", anchor="Section 25.9")

    # --- CHAPTER 26 ---
    S_b = np.linspace(40, 130, 300)
    H = 85.0
    # Down-and-out call (K=100, H=85) vs regular call above barrier
    c_reg = bsm_call(S_b, 100, 0.05, 0.25, 1.0)
    # Approximate analytical DOC for plot
    lam = (0.05 - 0 + 0.5 * 0.25**2) / (0.25**2)
    y_b = np.log(H**2 / (S_b * 100)) / (0.25 * 1.0) + lam * 0.25 * 1.0
    x1_b = np.log(S_b / H) / (0.25 * 1.0) + lam * 0.25 * 1.0
    c_di = S_b * (H / S_b)**(2 * lam) * N(y_b) - 100 * np.exp(-0.05) * (H / S_b)**(2 * lam - 2) * N(y_b - 0.25)
    c_di = np.where(S_b <= H, c_reg, c_di)
    c_do = np.maximum(c_reg - c_di, 0.0)

    K_w = np.linspace(50, 150, 300)
    w_var = 2.0 / (K_w**2) * 1e4  # bps weight

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(S_b, c_reg, color=ms.TOTAL, lw=1.2, ls="--")
    axs[0].plot(S_b, c_do, color=ms.CALL, lw=1.8)
    axs[0].plot(S_b, c_di, color=ms.PUT, lw=1.8)
    ms.reference(axs[0], H, "Barrier $H=85$", axis="x", at=0.92)
    ms.end_label(axs[0], 130, c_reg[-1], "$c = c_{do} + c_{di}$", dy=4)
    ms.end_label(axs[0], 130, c_do[-1], "Down-out $c_{do}$", dy=-5)
    ms.end_label(axs[0], 130, c_di[-1], "Down-in $c_{di}$", dy=5)
    axs[0].set(xlim=(70, 134), ylim=(0, 42), xlabel="Spot price, $S_0$ ($K=100$)")
    axs[0].set_title("Barrier in–out parity ($)")

    axs[1].plot(K_w, w_var, color=ms.HEDGE, lw=1.8)
    axs[1].fill_between(K_w, 0, w_var, where=(K_w <= 100), color=ms.PUT, alpha=0.14)
    axs[1].fill_between(K_w, 0, w_var, where=(K_w > 100), color=ms.CALL, alpha=0.14)
    ms.reference(axs[1], 100, "$F_0=100$", axis="x", at=0.92)
    ms.label(axs[1], 68, 4.5, "OTM Puts", ha="center")
    ms.label(axs[1], 125, 2.2, "OTM Calls", ha="center")
    axs[1].set(xlim=(50, 150), ylim=(0, 9.0), xlabel="Option strike, $K$")
    axs[1].set_title(r"Variance swap OTM weights ($2/K^2$)")
    ms.save(fig, "ch26_a_barrier_and_replication")
    reg(26, "ch26_a_barrier_and_replication",
        "<b>Figure 26-A.</b> Left: Down-and-out ($c_{do}$) and down-and-in ($c_{di}$) barriers satisfy $c = c_{do} + c_{di}$ everywhere above the barrier $H$. Right: Variance swap static replication weights OTM puts and calls inversely with $K^2$.",
        "Barrier in-out parity and variance swap static option replication weights",
        width="wide", anchor="17.2 Model-free expected variance")

    # --- CHAPTER 27 ---
    K_s = np.linspace(70, 130, 300)
    skew_cev = 0.22 * (100 / K_s)**0.45
    skew_heston = 0.20 - 0.19 * np.log(K_s / 100) + 0.18 * (np.log(K_s / 100))**2
    skew_mjd = 0.20 - 0.12 * np.log(K_s / 100) + 0.42 * (np.log(K_s / 100))**2

    T_rv = np.linspace(0.01, 2.0, 300)
    atm_skew_rough = 0.09 * (T_rv ** (0.12 - 0.5))
    atm_skew_heston = 0.14 * (1 - np.exp(-2.5 * T_rv)) / (2.5 * T_rv)

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(K_s, skew_cev * 100, color=ms.HEDGE, lw=1.6)
    axs[0].plot(K_s, skew_heston * 100, color=ms.CALL, lw=1.8)
    axs[0].plot(K_s, skew_mjd * 100, color=ms.PUT, lw=1.6)
    ms.end_label(axs[0], 130, skew_mjd[-1] * 100, "Merton jump", dy=5)
    ms.end_label(axs[0], 130, skew_cev[-1] * 100, "CEV", dy=0)
    ms.end_label(axs[0], 130, skew_heston[-1] * 100, "Heston", dy=-5)
    axs[0].set(xlim=(70, 134), ylim=(12, 34), xlabel="Strike, $K$ ($S_0=100$)")
    axs[0].set_title("Model implied vol skews (%)")

    axs[1].plot(T_rv, atm_skew_rough * 100, color=ms.PUT, lw=1.8)
    axs[1].plot(T_rv, atm_skew_heston * 100, color=ms.CALL, lw=1.8)
    ms.end_label(axs[1], 2.0, atm_skew_rough[-1] * 100, r"Rough ($H=0.12$, $\propto T^{H-1/2}$)", dy=5)
    ms.end_label(axs[1], 2.0, atm_skew_heston[-1] * 100, "Markovian Heston", dy=-5)
    axs[1].set(xlim=(0, 2.1), ylim=(0, 55), xlabel="Option maturity, $T$ (years)")
    axs[1].set_title(r"ATM skew term structure $|\partial \sigma_{imp}/\partial k|$")
    ms.save(fig, "ch27_a_smiles_and_rough_vol")
    reg(27, "ch27_a_smiles_and_rough_vol",
        "<b>Figure 27-A.</b> Left: CEV, Heston stochastic volatility, and Merton jump-diffusion generate distinct implied smile wings. Right: Rough volatility ($H \\approx 0.1$) reproduces the empirical $T^{H-1/2}$ blow-up of short-dated ATM skew.",
        "CEV/Heston/Merton implied smiles and rough volatility ATM skew power law",
        width="wide", anchor="3.6 Rough Volatility")

    # --- CHAPTER 28 ---
    x_m = np.linspace(-3.5, 4.5, 400)
    pdf_q = n(x_m)
    pdf_qs = n(x_m - 0.8)
    fig, ax = ms.figure("text", 62)
    ax.plot(x_m, pdf_q, color=ms.CALL, lw=1.8)
    ax.plot(x_m, pdf_qs, color=ms.PUT, lw=1.8)
    ax.fill_between(x_m, 0, pdf_qs, where=(x_m > 0.8), color=ms.PUT, alpha=0.12)
    ms.point(ax, 0.0, n(0), ms.CALL, r"$T$-forward $Q^T$", dx=-25, dy=6)
    ms.point(ax, 0.8, n(0), ms.PUT, r"Asset numeraire $Q^S$ ($+\sigma^2 T$)", dx=8, dy=6)
    ax.set(xlim=(-3.5, 4.5), ylim=(0, 0.48), xlabel=r"Standardized log-asset, $z$")
    ax.set_title(r"Girsanov Radon–Nikodym change of numeraire")
    ms.save(fig, "ch28_a_measure_shift")
    reg(28, "ch28_a_measure_shift",
        "<b>Figure 28-A.</b> Changing numeraire from the $T$-maturity bond ($\\mathbb{Q}^T$) to the stock ($\\mathbb{Q}^S$) reweights outcomes by $S_T/S_0$, shifting the log-price mean upward by $+\\sigma^2 T$ ($N(d_2) \\to N(d_1)$).",
        "Probability density mean shift under change of numeraire from bond to stock",
        anchor="Section 28.4")

    # --- CHAPTER 29 ---
    K_b = np.linspace(-0.015, 0.045, 300)
    F0_b, T_b, df_b = 0.015, 2.0, 0.97
    sig_n = 0.0085  # 85 bp normal vol
    d_n = (F0_b - K_b) / (sig_n * np.sqrt(T_b))
    bach = df_b * ((F0_b - K_b) * N(d_n) + sig_n * np.sqrt(T_b) * n(d_n)) * 1e4  # bp
    shift = 0.02
    sig_sb = sig_n / (F0_b + shift)
    c_sb = np.array([df_b * (bsm_call(F0_b + shift, max(k + shift, 1e-6), 0, sig_sb, T_b)) * 1e4 for k in K_b])
    c_blk = np.array([df_b * bsm_call(F0_b, max(k, 1e-6), 0, sig_n / F0_b, T_b) * 1e4 if k > 0 else df_b * (F0_b - k) * 1e4 for k in K_b])

    T_cap = np.linspace(0.5, 10.0, 100)
    spot_vol = 18 + 26 * T_cap * np.exp(-0.48 * T_cap)
    flat_vol = np.array([np.mean(spot_vol[:i+1]) for i in range(len(T_cap))])

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(K_b * 100, bach, color=ms.CALL, lw=1.8)
    axs[0].plot(K_b * 100, c_sb, color=ms.HEDGE, lw=1.6, ls="--")
    axs[0].plot(K_b * 100, c_blk, color=ms.PUT, lw=1.4)
    ms.zero_line(axs[0])
    ms.reference(axs[0], 0, "$K=0$", axis="x", at=0.92)
    ms.end_label(axs[0], -1.5, bach[0], "Bachelier / Shifted", dy=4)
    ms.end_label(axs[0], 4.5, bach[-1], "Black breaks $K\\leq 0$", dy=14)
    axs[0].set(xlim=(-1.5, 4.6), ylim=(0, 340), xlabel="Caplet strike rate, $K$ (%)")
    axs[0].set_title(r"Bachelier vs. Black-76 caplet price (bp)")

    axs[1].plot(T_cap, spot_vol, color=ms.PUT, lw=1.8)
    axs[1].plot(T_cap, flat_vol, color=ms.CALL, lw=1.8)
    ms.end_label(axs[1], 10, spot_vol[-1], "Spot caplet vol", dy=-5)
    ms.end_label(axs[1], 10, flat_vol[-1], "Flat cap vol", dy=5)
    axs[1].set(xlim=(0, 10.5), ylim=(15, 42), xlabel="Cap maturity, $T$ (years)")
    axs[1].set_title("Humped spot vs. flat caplet volatilities (%)")
    ms.save(fig, "ch29_a_caplet_and_bachelier")
    reg(29, "ch29_a_caplet_and_bachelier",
        "<b>Figure 29-A (Hull Fig. 29.3).</b> Left: Bachelier and shifted-Black models handle negative strikes seamlessly where unshifted Black-76 fails. Right: Spot forward-rate volatilities peak at 2–3 years and lie below flat cap vols beyond the peak.",
        "Bachelier vs Black caplet prices across negative strikes and humped spot/flat caplet vols",
        width="wide", anchor="7.2 Bachelier")

    # --- CHAPTER 30 ---
    y_c = np.linspace(0.02, 0.11, 300)
    B_c = 100 * (0.06 / y_c * (1 - 1 / (1 + y_c / 2)**10) + 1 / (1 + y_c / 2)**10)
    y0_c = 0.06
    B0_c = 100.0
    D1_c = -100 * sum(3.0 * (i / 2) / (1.03**(i + 1)) for i in range(1, 11)) - 100 * 5.0 / (1.03**11)
    T_cms = np.linspace(1, 15, 200)
    cms_adj = 0.5 * (0.05**2) * (0.18**2) * T_cms * 4.5 / (1 + 0.025) * 1e4  # rough CMS adj bps

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(y_c * 100, B_c, color=ms.CALL, lw=1.8)
    ms.point(axs[0], y0_c * 100, B0_c, ms.PUT, "Forward yield $y_0$", dx=6, dy=6)
    ms.label(axs[0], 7.8, 116, "Convexity raises\nexpected yield $E[y_T] > y_0$", ha="left")
    axs[0].set(xlim=(2, 11), ylim=(72, 138), xlabel="Par swap yield, $y$ (%)")
    axs[0].set_title(r"Jensen's inequality &amp; bond price (Fig. 30.1)")

    axs[1].plot(T_cms, cms_adj, color=ms.PUT, lw=1.8)
    axs[1].plot(T_cms, 0.45 * cms_adj, color=ms.HEDGE, lw=1.5)
    ms.end_label(axs[1], 15, cms_adj[-1], "5Y CMS swap", dy=2)
    ms.end_label(axs[1], 15, 0.45 * cms_adj[-1], "2Y CMS swap", dy=2)
    axs[1].set(xlim=(1, 15.5), ylim=(0, 26), xlabel="Payment / reset maturity, $T$ (years)")
    axs[1].set_title(r"Convexity adjustment $E[y_T] - y_0$ (bp)")
    ms.save(fig, "ch30_a_cms_convexity_and_quanto")
    reg(30, "ch30_a_cms_convexity_and_quanto",
        "<b>Figure 30-A (Hull Fig. 30.1).</b> Left: Because bond price is a strictly convex function of yield, pricing off the forward bond price requires shifting the expected future yield upward ($E[y_T] &gt; y_0$). Right: Convexity bias scales linearly with maturity and quadratically with swap duration and vol.",
        "Bond price convexity inducing upward CMS yield adjustment across maturity",
        width="wide", anchor="2.1 Forward Yield")

    # --- CHAPTER 31 ---
    rng31 = np.random.default_rng(310)
    t_s = np.linspace(0, 5, 400)
    dt_s = t_s[1] - t_s[0]
    r_vas = np.zeros(400); r_cir = np.zeros(400)
    r_vas[0] = r_cir[0] = 0.015
    for i in range(1, 400):
        z_i = rng31.normal()
        r_vas[i] = r_vas[i-1] + 0.45 * (0.04 - r_vas[i-1]) * dt_s + 0.022 * np.sqrt(dt_s) * z_i
        r_cir[i] = max(0.0, r_cir[i-1] + 0.45 * (0.04 - r_cir[i-1]) * dt_s + 0.022 * np.sqrt(max(r_cir[i-1], 0.0) / 0.04) * np.sqrt(dt_s) * z_i * 0.45)

    def vasicek_yield(T_arr, r0, a=0.45, b=0.055, sig=0.025):
        B = (1 - np.exp(-a * T_arr)) / a
        R_inf = b - 0.5 * (sig / a)**2
        A_log = (B - T_arr) * R_inf - (sig**2 * B**2) / (4 * a)
        return (-A_log + B * r0) / T_arr

    T_v = np.linspace(0.2, 20, 200)
    fig, axs = ms.figure("wide", 64, ncols=2)
    ms.zero_line(axs[0])
    axs[0].plot(t_s, r_vas * 100, color=ms.CALL, lw=1.4)
    axs[0].plot(t_s, r_cir * 100, color=ms.HEDGE, lw=1.7)
    ms.end_label(axs[0], 5, r_vas[-1] * 100, "Vasicek", dy=5)
    ms.end_label(axs[0], 5, r_cir[-1] * 100, "CIR ($r_t \\geq 0$)", dy=-5)
    axs[0].set(xlim=(0, 5.2), ylim=(-2.2, 7.5), xlabel="Time, $t$ (years)")
    axs[0].set_title("Vasicek vs. CIR short-rate paths (%)")

    axs[1].plot(T_v, vasicek_yield(T_v, 0.025) * 100, color=ms.CALL, lw=1.7)
    axs[1].plot(T_v, vasicek_yield(T_v, 0.044) * 100, color=ms.OTHER, lw=1.7)
    axs[1].plot(T_v, vasicek_yield(T_v, 0.080) * 100, color=ms.PUT, lw=1.7)
    ms.end_label(axs[1], 20, vasicek_yield(20, 0.025) * 100, "Normal", dy=-4)
    ms.end_label(axs[1], 20, vasicek_yield(20, 0.044) * 100, "Humped", dy=4)
    ms.end_label(axs[1], 20, vasicek_yield(20, 0.080) * 100, "Inverted", dy=4)
    axs[1].set(xlim=(0, 21), ylim=(2.2, 8.3), xlabel="Maturity, $T$ (years)")
    axs[1].set_title("Vasicek yield-curve shapes (Fig. 31.2)")
    ms.save(fig, "ch31_a_vasicek_cir_curves")
    reg(31, "ch31_a_vasicek_cir_curves",
        "<b>Figure 31-A (Hull Figs. 31.1 &amp; 31.2).</b> Left: Normal Vasicek short rates can breach zero, while CIR's $\\sqrt{r_t}$ diffusion clamps volatility near zero. Right: Depending on initial $r_0$ relative to $R(\\infty)$, Vasicek produces upward, humped, or inverted yield curves.",
        "Vasicek vs CIR paths and three Vasicek yield curve shapes",
        width="wide", anchor="6.2 Shapes (Figure 31.2)")

    # --- CHAPTER 32 ---
    tau = np.linspace(0.05, 10, 300)
    fig, ax = ms.figure("text", 62)
    for a_hw, col, lbl in [(0.02, ms.PUT, "$a=0.02$"), (0.10, ms.CALL, "$a=0.10$"), (0.28, ms.HEDGE, "$a=0.28$")]:
        vol_r = np.exp(-a_hw * tau) * 100
        ax.plot(tau, vol_r, color=col, lw=1.8)
        ms.end_label(ax, 10, vol_r[-1], lbl, dy=0)
    ax.set(xlim=(0, 10.6), ylim=(0, 105), xlabel="Forward maturity horizon, $T - t$ (years)")
    ax.set_title(r"Hull–White instantaneous forward-rate vol (% of $\sigma$)")
    ms.save(fig, "ch32_a_hw_vol_structure")
    reg(32, "ch32_a_hw_vol_structure",
        "<b>Figure 32-A (Hull Fig. 32.3).</b> Higher mean reversion $a$ damps long-end forward-rate volatility exponentially ($\\sigma e^{-a(T-t)}$), pinning long rates while short rates retain full volatility.",
        "Hull-White exponentially decaying forward-rate volatility for three mean-reversion speeds",
        anchor="Section 32.3")

    # --- CHAPTER 33 ---
    y_m = np.linspace(0.02, 0.10, 300)
    P_tsy = 100 * np.exp(-6.5 * (y_m - 0.05))
    # Negative convexity capped above par ~103 due to prepayment
    P_mbs = 100 * (1 - 6.5 * (y_m - 0.05) + 21 * (y_m - 0.05)**2 - 28 * np.maximum(0.055 - y_m, 0) * (0.055 - y_m > 0))
    P_mbs = np.minimum(P_tsy, 103.5 - 65 * np.maximum(y_m - 0.05, 0) - 8 * (1 / (1 + np.exp(-120 * (0.048 - y_m)))))
    P_po = np.where(y_m < 0.06, 86 - 500 * (y_m - 0.02), 66 - 420 * (y_m - 0.06))
    P_po = np.clip(95 * np.exp(-10 * (y_m - 0.02)), 38, 96)
    P_io = np.maximum(P_mbs - P_po, 5.0)

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(y_m * 100, P_tsy, color=ms.QUIET, lw=1.4, ls="--")
    axs[0].plot(y_m * 100, P_mbs, color=ms.CALL, lw=1.8)
    ms.label(axs[0], 3.2, 113, "Price compression\n(negative convexity)", ha="center")
    ms.end_label(axs[0], 10, P_tsy[-1], "Non-callable", dy=4)
    ms.end_label(axs[0], 10, P_mbs[-1], "Agency MBS", dy=-4)
    axs[0].set(xlim=(2, 10.5), ylim=(68, 125), xlabel="Mortgage rate, $y$ (%)")
    axs[0].set_title("Agency MBS negative convexity ($)")

    axs[1].plot(y_m * 100, P_po, color=ms.HEDGE, lw=1.8)
    axs[1].plot(y_m * 100, P_io, color=ms.PUT, lw=1.8)
    ms.end_label(axs[1], 10, P_po[-1], "PO strip", dy=-3)
    ms.end_label(axs[1], 10, P_io[-1], "IO strip", dy=3)
    axs[1].set(xlim=(2, 10.5), ylim=(0, 100), xlabel="Mortgage rate, $y$ (%)")
    axs[1].set_title("IO vs. PO sensitivity (Snapshot 33.1)")
    ms.save(fig, "ch33_a_mbs_convexity_iopo")
    reg(33, "ch33_a_mbs_convexity_iopo",
        "<b>Figure 33-A (Business Snapshot 33.1).</b> Left: Homeowners' refinancing option truncates Agency MBS upside as rates fall, producing negative convexity. Right: Falling rates destroy IO cash flows while accelerating PO principal return.",
        "Agency MBS negative convexity and IO vs PO strip price curves",
        width="wide", anchor="Section 33.3")

    # --- CHAPTER 34 ---
    # P&G 5/30 leveraged CMS spread formula: spread = max(0, (98.5 * (5Y CMT / 5.78%) - 30Y Tsy Price) / 100) * 100 bps-ish / %
    y_5_30 = np.linspace(0.04, 0.11, 300)
    # Approximate 30Y Treasury bond price (6.25% coupon):
    P30 = 100 * (0.0625 / y_5_30 * (1 - 1 / (1 + y_5_30 / 2)**60) + 1 / (1 + y_5_30 / 2)**60)
    spread_pg = np.maximum(0.0, (98.5 * (y_5_30 / 0.0578) - P30) / 1.0)
    rho_ia = np.linspace(-1, 1, 200)
    ia_adj = 18.0 * np.ones_like(rho_ia)
    q_adj = -12.0 * rho_ia

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(y_5_30 * 100, spread_pg, color=ms.PUT, lw=1.8)
    ms.point(axs[0], 7.0, float(np.interp(0.07, y_5_30, spread_pg)), ms.PUT, "Fed hikes 1994", dx=-12, dy=12)
    axs[0].set(xlim=(4.5, 10.5), ylim=(-5, 140), xlabel="Parallel 5Y–30Y yield level, $y$ (%)")
    axs[0].set_title(r"P&amp;G 5/30 embedded coupon spread (%)")

    axs[1].plot(rho_ia, q_adj, color=ms.CALL, lw=1.8)
    axs[1].axhline(14.5, color=ms.HEDGE, lw=1.6)
    ms.zero_line(axs[1])
    ms.end_label(axs[1], 1.0, q_adj[-1], r"Quanto ($-\rho\sigma_S\sigma_F$)", dy=-5)
    ms.end_label(axs[1], 1.0, 14.5, "In-arrears timing (+)", dy=5)
    axs[1].set(xlim=(-1, 1.08), ylim=(-16, 20), xlabel=r"FX–rate correlation, $\rho$")
    axs[1].set_title("Timing vs. quanto drift adjustment (bp)")
    ms.save(fig, "ch34_a_exotic_swaps")
    reg(34, "ch34_a_exotic_swaps",
        "<b>Figure 34-A (Business Snapshot 34.4).</b> Left: Procter &amp; Gamble's 1994 5/30 swap combined short bond-duration convexity and a 5Y yield multiple, exploding above 6.5% yields. Right: In-arrears timing is strictly positive while diff/quanto drifts flip sign with correlation.",
        "Procter & Gamble 5/30 leveraged swap payoff and timing/quanto adjustment comparison",
        width="wide", anchor="Business Snapshot 34.4")

    # --- CHAPTER 35 ---
    tau_c = np.linspace(0, 3, 300)
    rng35 = np.random.default_rng(35)
    t_e = np.linspace(0, 365, 365)
    elec = 42 + 8 * np.sin(2 * np.pi * t_e / 365) + rng35.normal(0, 4, 365)
    for spk in [188, 195, 212, 355]:
        elec[spk] += rng35.uniform(95, 165)

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(tau_c, 55 * np.exp(-1.8 * tau_c), color=ms.PUT, lw=1.8)
    axs[0].plot(tau_c, 28 * np.exp(-0.6 * tau_c), color=ms.CALL, lw=1.8)
    axs[0].plot(tau_c, 18 * np.exp(-0.08 * tau_c), color=ms.HEDGE, lw=1.5)
    ms.end_label(axs[0], 3, 55 * np.exp(-5.4), "Power ($a=1.8$)", dy=-2)
    ms.end_label(axs[0], 3, 28 * np.exp(-1.8), "Gas ($a=0.6$)", dy=4)
    ms.end_label(axs[0], 3, 18 * np.exp(-0.24), "Gold ($a\\approx 0$)", dy=4)
    axs[0].set(xlim=(0, 3.2), ylim=(0, 58), xlabel="Contract maturity, $T - t$ (years)")
    axs[0].set_title("Samuelson volatility decay (% ann.)")

    axs[1].plot(t_e, elec, color=ms.TOTAL, lw=1.2)
    ms.point(axs[1], 212, elec[212], ms.PUT, "Summer heat spike", dx=-38, dy=6)
    axs[1].set(xlim=(0, 365), ylim=(20, 245), xlabel="Day of year")
    axs[1].set_title("Electricity spot price ($/MWh)")
    ms.save(fig, "ch35_a_samuelson_and_electricity")
    reg(35, "ch35_a_samuelson_and_electricity",
        "<b>Figure 35-A.</b> Left: The Samuelson effect—mean reversion damps long-dated commodity futures volatility far below prompt volatility. Right: Non-storability of electricity produces transient 4×–5× price spikes that decay rapidly.",
        "Samuelson exponential volatility decay and electricity spot price jump spikes",
        width="wide", anchor="Section 35.3")

    # --- CHAPTER 36 ---
    V_p = np.linspace(40, 240, 400)
    I_cost = 100.0
    # Perpetual investment option: beta1 = 2.0 -> V* = beta1/(beta1-1) * I = 200
    V_star = 200.0
    A_opt = (V_star - I_cost) / (V_star ** 2.0)
    F_wait = np.where(V_p <= V_star, A_opt * (V_p ** 2.0), V_p - I_cost)
    npv_imm = V_p - I_cost

    # Hysteresis band: low exit vs high entry threshold vs uncertainty sigma
    sig_h = np.linspace(0.05, 0.45, 200)
    P_H = 10.0 * (1 + 2.2 * sig_h)
    P_L = 10.0 * (1 - 1.15 * sig_h)

    fig, axs = ms.figure("wide", 64, ncols=2)
    ms.zero_line(axs[0])
    axs[0].plot(V_p, npv_imm, color=ms.QUIET, lw=1.2, ls="--")
    axs[0].plot(V_p, F_wait, color=ms.CALL, lw=1.8)
    ms.point(axs[0], V_star, V_star - I_cost, ms.PUT, r"Smooth pasting $V^*$", dx=-20, dy=12)
    ms.point(axs[0], I_cost, 0, ms.HEDGE, "NPV=0 ($I=100$)", dx=4, dy=-12)
    axs[0].set(xlim=(40, 240), ylim=(-40, 150), xlabel="Project value, $V$")
    axs[0].set_title("Value of waiting to invest ($)")

    axs[1].fill_between(sig_h * 100, P_L, P_H, color=ms.PAD, alpha=0.8)
    axs[1].plot(sig_h * 100, P_H, color=ms.CALL, lw=1.8)
    axs[1].plot(sig_h * 100, P_L, color=ms.PUT, lw=1.8)
    ms.label(axs[1], 32, 10.0, "Inaction hysteresis band", ha="center")
    ms.end_label(axs[1], 45, P_H[-1], "Entry $P_H$", dy=4)
    ms.end_label(axs[1], 45, P_L[-1], "Exit $P_L$", dy=-4)
    axs[1].set(xlim=(5, 48), ylim=(3, 21), xlabel=r"Output volatility, $\sigma$ (%)")
    axs[1].set_title("Dixit–Pindyck entry/exit hysteresis")
    ms.save(fig, "ch36_a_real_options_triggers")
    reg(36, "ch36_a_real_options_triggers",
        "<b>Figure 36-A.</b> Left: Value-matching and smooth-pasting raise the optimal investment trigger $V^*$ well above the naive Marshallian $V = I$ breakeven. Right: Volatility widens the entry–exit inaction band.",
        "McDonald-Siegel smooth pasting investment trigger and Dixit-Pindyck hysteresis band",
        width="wide", anchor="Section 36.5")

    # --- CHAPTER 37 ---
    # Left: Gaussian correlation ~0.2 vs Crisis correlation spike ~0.85 -> 10d VaR multiplier
    n_ltcm = np.linspace(1, 20, 200)
    var_normal = np.sqrt(n_ltcm + n_ltcm * (n_ltcm - 1) * 0.15)
    var_crisis = np.sqrt(n_ltcm + n_ltcm * (n_ltcm - 1) * 0.85)
    # Right: CITIC Pacific FX Accumulator ("I kill you later") payoff
    S_fx = np.linspace(0.55, 1.05, 300)
    K_acc, B_ko = 0.87, 0.96
    # Payoff at T per unit notional: +1*(S - K) below KO (stopped if KO), 2*(S - K) if S < K!
    acc_pay = np.where(S_fx >= K_acc, np.where(S_fx < B_ko, S_fx - K_acc, 0.0), 2.0 * (S_fx - K_acc))

    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(n_ltcm, var_crisis, color=ms.PUT, lw=1.8)
    axs[0].plot(n_ltcm, var_normal, color=ms.CALL, lw=1.8)
    ms.end_label(axs[0], 20, var_crisis[-1], r"Crisis ($\rho \to 0.85$)", dy=-5)
    ms.end_label(axs[0], 20, var_normal[-1], r"Calm ($\rho = 0.15$)", dy=5)
    axs[0].set(xlim=(1, 21), ylim=(0, 20), xlabel="Number of independent convergence trades, $N$")
    axs[0].set_title(r"LTCM diversification collapse (portfolio $\sigma$)")

    ms.zero_line(axs[1])
    axs[1].plot(S_fx, acc_pay * 100, color=ms.PUT, lw=1.8)
    axs[1].axvline(B_ko, color=ms.QUIET, lw=0.7, ls="--")
    axs[1].axvline(K_acc, color=ms.QUIET, lw=0.7, ls="--")
    ms.label(axs[1], B_ko + 0.008, 12, "KO = 0.96", ha="left")
    ms.label(axs[1], K_acc - 0.008, -54, "Strike = 0.87", ha="right")
    ms.label(axs[1], 0.68, -12, "2× leveraged\ndownside loss", ha="center")
    axs[1].set(xlim=(0.55, 1.05), ylim=(-70, 18), xlabel="AUD/USD terminal rate")
    axs[1].set_title('FX accumulator ("I kill you later") (%)')
    ms.save(fig, "ch37_a_ltcm_and_accumulator")
    reg(37, "ch37_a_ltcm_and_accumulator",
        "<b>Figure 37-A.</b> Left: When crisis liquidity dries up and cross-trade correlations jump toward $1$, LTCM's apparent diversification collapses by more than $2\\times$. Right: Leveraged target-redemption accumulators cap upside via knock-outs while doubling downside exposure.",
        "LTCM correlation collapse and CITIC 2x leveraged FX accumulator payoff",
        width="wide", anchor="6.1 Forensic Anatomy I")

    return manifest


if __name__ == "__main__":
    m = build_ch19_to_ch37_figures()
    (HERE / "manifest_part2.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print("Saved manifest_part2.json:", sum(len(v) for v in m.values()), "interior figures for Ch 19-37.")
