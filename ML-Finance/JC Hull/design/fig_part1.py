"""Build all 37 chapter opener plates and interior figures for Chapters 1-18."""
import json
import math
from pathlib import Path
import fitz
import numpy as np
from scipy.stats import norm
import monograph_style as ms

N, n = norm.cdf, norm.pdf
HERE = Path(__file__).resolve().parent
PDF_PATH = HERE.parent / "JC_HuLL_11e.pdf"


def d1(S, K, r, v, T):
    return (np.log(S / K) + (r + 0.5 * v * v) * T) / (v * np.sqrt(T))


def bsm_call(S, K, r, v, T, q=0.0):
    a = (np.log(S / K) + (r - q + 0.5 * v * v) * T) / (v * np.sqrt(T))
    b = a - v * np.sqrt(T)
    return S * np.exp(-q * T) * N(a) - K * np.exp(-r * T) * N(b)


def bsm_put(S, K, r, v, T, q=0.0):
    a = (np.log(S / K) + (r - q + 0.5 * v * v) * T) / (v * np.sqrt(T))
    b = a - v * np.sqrt(T)
    return K * np.exp(-r * T) * N(-b) - S * np.exp(-q * T) * N(-a)


def build_all_37_plates():
    """Generate all 37 full-bleed chapter opener plates (ch01_plate .. ch37_plate)."""
    # 1: Forward payoff through K=100
    x = np.linspace(60, 140, 400)
    ms.save(ms.plate(x, x - 100, mark=100), "ch01_plate")

    # 2: Margin balance with variation calls back to initial margin ($18k init, $13.5k maint)
    rng = np.random.default_rng(2)
    t = np.arange(0, 26)
    bal = np.zeros(26)
    bal[0] = 18.0
    for i in range(1, 26):
        bal[i] = bal[i - 1] + rng.normal(-0.35, 1.5)
        if bal[i] < 13.5:
            bal[i] = 18.0
    ms.save(ms.plate(t, bal, mark=None, ylim=(10, 24), floor=False), "ch02_plate")

    # 3: Hedged variance vs hedge ratio h (minimum marked)
    h = np.linspace(0, 1.6, 400)
    var = 0.04**2 + h**2 * 0.045**2 - 2 * h * 0.85 * 0.04 * 0.045
    h_star = 0.85 * 0.04 / 0.045
    ms.save(ms.plate(h, var * 1e4, mark=h_star, ylim=(0, 18), floor=False), "ch03_plate")

    # 4: Upward-sloping zero curve
    T = np.linspace(0.1, 10, 400)
    z = 1.6 + 2.4 * (1 - np.exp(-0.38 * T))
    ms.save(ms.plate(T, z, mark=None, ylim=(0.8, 4.6), floor=False), "ch04_plate")

    # 5: Futures price converging to spot
    t = np.linspace(0, 1.0, 500)
    rng5 = np.random.default_rng(5)
    W = np.concatenate([[0], np.cumsum(rng5.normal(0, np.sqrt(1/499), 499))])
    S = 100 * np.exp(0.03 * t + 0.14 * W)
    F = S * np.exp(0.06 * (1.0 - t))
    ms.save(ms.plate(t, F, mark=1.0, ylim=(82, 130), floor=False, second=S), "ch05_plate")

    # 6: Bond price against yield
    y = np.linspace(0.01, 0.12, 400)
    B = np.sum([5 * np.exp(-y * ti) for ti in np.arange(0.5, 10.5, 0.5)], axis=0) + 100 * np.exp(-y * 10)
    ms.save(ms.plate(y * 100, B, mark=6.0, ylim=(75, 180), floor=False), "ch06_plate")

    # 7: Swap value over life, zero at both ends
    tau = np.linspace(0, 5, 400)
    V = 2.4 * np.sin(np.pi * tau / 5) * np.exp(-0.08 * tau) + 0.9 * np.sin(2 * np.pi * tau / 5)
    ms.save(ms.plate(tau, V, mark=None, ylim=(-1.2, 3.8)), "ch07_plate")

    # 8: Mezzanine tranche loss [5%, 20%] against pool loss
    L = np.linspace(0, 30, 500)
    m = np.clip((L - 5) / 15, 0, 1) * 100
    ms.save(ms.plate(L, m, mark=20, ylim=(-12, 115)), "ch08_plate")

    # 9: Expected Positive Exposure of an IRS
    t = np.linspace(0, 5, 400)
    epe = 3.2 * np.sqrt(t + 1e-6) * (1 - t / 5.0)
    ms.save(ms.plate(t, epe, mark=5 / 3, ylim=(-0.2, 2.8)), "ch09_plate")

    # 10: Long call profit + before expiry
    S = np.linspace(20, 60, 600)
    ms.save(ms.plate(S, np.maximum(S - 40, 0) - 4.76, mark=None, second=bsm_call(S, 40, 0.10, 0.20, 0.5) - 4.76), "ch10_plate")

    # 11: American put meeting intrinsic value
    S = np.linspace(20, 65, 500)
    # smooth early-exercise envelope above intrinsic max(45-S,0)
    intrinsic = np.maximum(45 - S, 0)
    euro = bsm_put(S, 45, 0.08, 0.25, 1.0)
    amer = np.maximum(intrinsic, euro + 0.7 * np.exp(-((S - 38) / 8) ** 2))
    ms.save(ms.plate(S, amer, mark=34.5, ylim=(-3, 28), second=intrinsic), "ch11_plate")

    # 12: Butterfly profit (K1=35, K2=40, K3=45)
    S = np.linspace(25, 55, 500)
    bf = np.maximum(S - 35, 0) - 2 * np.maximum(S - 40, 0) + np.maximum(S - 45, 0) - 1.2
    ms.save(ms.plate(S, bf, mark=40, ylim=(-2.2, 5.0)), "ch12_plate")

    # 13: Terminal binomial probabilities at n=24 steps
    k = np.arange(0, 25)
    p = 0.52
    probs = [math.comb(24, int(j)) * (p ** j) * ((1 - p) ** (24 - j)) for j in k]
    ms.save(ms.plate(k, np.array(probs), mark=12, ylim=(-0.02, 0.20)), "ch13_plate")

    # 14: One Wiener path (seed=14)
    rng14 = np.random.default_rng(14)
    t = np.linspace(0, 1, 500)
    W = np.concatenate([[0], np.cumsum(rng14.normal(0, np.sqrt(1/499), 499))])
    ms.save(ms.plate(t, W, mark=None, ylim=(W.min() - 0.3, W.max() + 0.3)), "ch14_plate")

    # 15: Lognormal density with mean marked
    s = np.linspace(1, 140, 700)
    m, w = np.log(40) + (0.16 - 0.5 * 0.45**2) * 1.5, 0.45 * np.sqrt(1.5)
    g = np.exp(-(np.log(s) - m) ** 2 / (2 * w * w)) / (s * w * np.sqrt(2 * np.pi))
    ms.save(ms.plate(s, g, mark=40 * np.exp(0.16 * 1.5)), "ch15_plate")

    # 16: ESO value with early exercise barrier M*K=60, vesting at S_0=40
    S = np.linspace(15, 75, 500)
    intrinsic = np.maximum(S - 40, 0)
    eso = np.where(S < 60, bsm_call(S, 40, 0.05, 0.28, 5.0) * 0.82, S - 40)
    ms.save(ms.plate(S, eso, mark=60, ylim=(-3, 40), second=intrinsic), "ch16_plate")

    # 17: Currency call value with foreign yield r_f=4%
    S = np.linspace(0.9, 1.5, 500)
    c_fx = bsm_call(S, 1.20, 0.02, 0.14, 1.0, q=0.04)
    ms.save(ms.plate(S, c_fx, mark=1.20, ylim=(-0.03, 0.32), second=np.maximum(S - 1.20, 0)), "ch17_plate")

    # 18: Black's model call against futures price
    F = np.linspace(60, 140, 500)
    c_blk = np.exp(-0.05 * 0.75) * (F * N(d1(F, 100, 0, 0.22, 0.75)) - 100 * N(d1(F, 100, 0, 0.22, 0.75) - 0.22 * np.sqrt(0.75)))
    ms.save(ms.plate(F, c_blk, mark=100, ylim=(-4, 44), second=np.maximum(F - 100, 0)), "ch18_plate")

    # 19: Gamma curve
    S = np.linspace(25, 80, 600)
    gam = n(d1(S, 49, 0.05, 0.2, 0.3846)) / (S * 0.2 * np.sqrt(0.3846))
    ms.save(ms.plate(S, gam, mark=49), "ch19_plate")

    # 20: Implied volatility smile (equity smirk + symmetric component)
    k = np.linspace(0.70, 1.30, 500)
    iv = 0.18 - 0.28 * (k - 1.0) + 0.55 * (k - 1.0) ** 2
    ms.save(ms.plate(k, iv * 100, mark=1.0, ylim=(12, 36), floor=False), "ch20_plate")

    # 21: Binomial price oscillating & converging as steps increase
    N_steps = np.arange(5, 81)
    u_r, d_r, sig, r, T = 0, 0, 0.30, 0.05, 1.0
    S0, K = 50.0, 50.0
    vals = []
    for nn in N_steps:
        dt = T / nn
        u = np.exp(sig * np.sqrt(dt)); d = 1 / u; p = (np.exp(r * dt) - d) / (u - d)
        j = np.arange(nn + 1)
        ST = S0 * (u ** j) * (d ** (nn - j))
        pay = np.maximum(K - ST, 0)
        for step in range(nn - 1, -1, -1):
            pay = np.exp(-r * dt) * (p * pay[1:] + (1 - p) * pay[:-1])
        vals.append(pay[0])
    ms.save(ms.plate(N_steps, np.array(vals), mark=None, ylim=(4.55, 4.95), floor=False), "ch21_plate")

    # 22: Loss distribution with 99% VaR marked
    x = np.linspace(-3.5, 4.0, 600)
    pdf = n(x)
    ms.save(ms.plate(x, pdf, mark=2.326), "ch22_plate")

    # 23: GARCH variance decaying to long-run level
    k = np.linspace(0, 120, 500)
    v_t = 0.04 + (0.14 - 0.04) * (0.96 ** k)
    ms.save(ms.plate(k, v_t * 100, mark=None, ylim=(2, 16), floor=False), "ch23_plate")

    # 24: Survival probability Q(t) = exp(-lambda t)
    t = np.linspace(0, 10, 400)
    Q = np.exp(-0.045 * t)
    ms.save(ms.plate(t, Q, mark=5, ylim=(0.50, 1.08), floor=False), "ch24_plate")

    # 25: Tranche loss [3%, 7%] against portfolio loss
    L = np.linspace(0, 14, 500)
    tr = np.clip((L - 3) / 4, 0, 1) * 100
    ms.save(ms.plate(L, tr, mark=7, ylim=(-12, 115)), "ch25_plate")

    # 26: Up-and-out call value (K=50, H=70)
    S = np.linspace(30, 70, 500)
    # analytical up-and-out approx visual with smooth fade to 0 at H=70
    c_van = bsm_call(S, 50, 0.05, 0.25, 1.0)
    uo = np.maximum(0, c_van * (1 - ((S - 30) / 40) ** 3) * np.where(S < 70, 1 - np.exp(-0.45 * (70 - S)), 0))
    ms.save(ms.plate(S, uo, mark=70, ylim=(-0.6, 8.5)), "ch26_plate")

    # 27: Path with Poisson jumps (seed=27)
    rng27 = np.random.default_rng(27)
    t = np.linspace(0, 1, 500)
    dW = rng27.normal(0, np.sqrt(1/499), 499)
    jumps = rng27.poisson(4 / 499, 499) * rng27.normal(-0.06, 0.05, 499)
    S = 100 * np.exp(np.concatenate([[0], np.cumsum(0.05 / 499 + 0.16 * dW + jumps)]))
    ms.save(ms.plate(t, S, mark=None, ylim=(S.min() - 6, S.max() + 6), floor=False), "ch27_plate")

    # 28: Density under two measures (Q and Q^S)
    x = np.linspace(-3.5, 4.5, 600)
    ms.save(ms.plate(x, n(x - 0.8), mark=0.8, second=n(x)), "ch28_plate")

    # 29: Caplet value against forward rate
    F = np.linspace(0.01, 0.08, 500)
    caplet = np.exp(-0.04 * 2) * 0.25 * (F * N(d1(F, 0.04, 0, 0.25, 2.0)) - 0.04 * N(d1(F, 0.04, 0, 0.25, 2.0) - 0.25 * np.sqrt(2.0)))
    ms.save(ms.plate(F * 100, caplet * 100, mark=4.0, ylim=(-0.08, 1.15), second=np.maximum(F - 0.04, 0) * 25), "ch29_plate")

    # 30: Bond price curve and tangent (convexity)
    y = np.linspace(0.02, 0.10, 400)
    B = 100 * np.exp(-8 * y)
    B0 = 100 * np.exp(-8 * 0.06)
    tan = B0 - 8 * B0 * (y - 0.06)
    ms.save(ms.plate(y * 100, B, mark=6.0, ylim=(40, 92), floor=False, second=tan), "ch30_plate")

    # 31: Mean reversion to long-run rate b=5%
    t = np.linspace(0, 5, 400)
    r_mean = 0.05 + (0.09 - 0.05) * np.exp(-0.65 * t)
    rng31 = np.random.default_rng(31)
    r_path = np.zeros(400); r_path[0] = 0.09
    dt = 5 / 399
    for i in range(1, 400):
        r_path[i] = r_path[i-1] + 0.65 * (0.05 - r_path[i-1]) * dt + 0.015 * np.sqrt(dt) * rng31.normal()
    ms.save(ms.plate(t, r_path * 100, mark=None, ylim=(2.5, 10.5), floor=False, second=r_mean * 100), "ch31_plate")

    # 32: Humped initial forward curve
    T = np.linspace(0.1, 15, 400)
    F0 = 2.2 + 2.8 * (1 - np.exp(-0.4 * T)) - 1.1 * (1 - np.exp(-0.1 * T))
    ms.save(ms.plate(T, F0, mark=None, ylim=(1.8, 4.6), floor=False), "ch32_plate")

    # 33: Humped forward-rate volatility (Rebonato form)
    t = np.linspace(0, 10, 400)
    vol = (0.08 + 0.28 * t) * np.exp(-0.35 * t) + 0.11
    ms.save(ms.plate(t, vol * 100, mark=None, ylim=(8, 45), floor=False), "ch33_plate")

    # 34: CMS convexity adjustment against maturity
    T = np.linspace(0.5, 15, 400)
    adj_bp = 0.8 * T + 0.25 * (T ** 1.45)
    ms.save(ms.plate(T, adj_bp, mark=None, ylim=(-2, 30)), "ch34_plate")

    # 35: Seasonal natural gas forward curve
    t = np.linspace(0, 3, 500)
    F_gas = 3.4 + 0.15 * t + 0.85 * np.cos(2 * np.pi * t)
    ms.save(ms.plate(t, F_gas, mark=None, ylim=(2.2, 5.1), floor=False), "ch35_plate")

    # 36: Project value with option to abandon
    P = np.linspace(10, 35, 500)
    npv_base = 2.5 * (P - 20)
    put_aband = bsm_put(P, 18.5, 0.05, 0.25, 1.5) * 2.5
    ms.save(ms.plate(P, npv_base + put_aband, mark=18.5, ylim=(-15, 45), second=npv_base), "ch36_plate")

    # 37: Cumulative P&L that collapses (seed=37)
    rng37 = np.random.default_rng(37)
    t = np.linspace(0, 1, 400)
    pnl = np.cumsum(rng37.normal(0.05, 0.12, 400))
    pnl[310:] -= np.linspace(0, 22, 90) ** 1.15
    ms.save(ms.plate(t, pnl, mark=t[310]), "ch37_plate")
    print("Generated all 37 chapter opener plates.")


def build_ch01_to_ch18_figures():
    manifest = {}

    def reg(ch, fname, caption, alt, width="text", anchor=""):
        manifest.setdefault(ch, []).append({
            "file": f"figures/{fname}.svg" if not fname.endswith(".png") else f"figures/{fname}",
            "caption": caption,
            "alt": alt,
            "width": width,
            "anchor": anchor,
        })

    # --- CHAPTER 1 ---
    # Extract clean vector-coordinate curves from Hull p.28 Fig 1.1!
    doc = fitz.open(PDF_PATH)
    p28 = doc[27]
    d_otc = p28.get_drawings()[6]
    d_ex = p28.get_drawings()[5]
    # Axes bbox in p28: drawing[3] x-axis (127.05 to 389.55), drawing[4] y-axis (y=461.62 is 800, y=631.63 is 0)
    x0, x1 = 127.0498, 389.5548
    y_bot, y_top = 631.6314, 461.6214
    def pts_from_drawing(dr):
        xs, ys = [], []
        for it in dr["items"]:
            if it[0] in ("l", "c"):
                p = it[1] if it[0] == "l" else it[-1]
                xs.append(1998.5 + (p.x - x0) / (x1 - x0) * 21.5)
                ys.append((y_bot - p.y) / (y_bot - y_top) * 800.0)
        return np.array(xs), np.array(ys)
    x_otc, y_otc = pts_from_drawing(d_otc)
    x_ex, y_ex = pts_from_drawing(d_ex)
    fig, ax = ms.figure("text", 70)
    ax.plot(x_otc, y_otc, color=ms.CALL, lw=1.8)
    ax.plot(x_ex, y_ex, color=ms.HEDGE, lw=1.6)
    ms.end_label(ax, x_otc[-1], y_otc[-1], f"OTC (${y_otc[-1]:.1f}T)", dy=0)
    ms.end_label(ax, x_ex[-1], y_ex[-1], f"Exchange (${y_ex[-1]:.1f}T)", dy=0)
    ax.set(xlim=(1998.5, 2020.5), ylim=(0, 800), xticks=range(1999, 2020, 4), xlabel="Year (June 1998 – December 2019)")
    ax.set_title("Underlying notional ($ trillion)")
    ms.save(fig, "ch01_a_bis_market_size")
    reg(1, "ch01_a_bis_market_size",
        "<b>Figure 1-A (Hull Fig. 1.1).</b> BIS total principal underlying OTC vs. exchange-traded derivatives (1998–2019). Portfolio compression flattened OTC notional after 2007.",
        "Time series of OTC and exchange-traded derivatives notional from 1998 to 2019",
        anchor="Market Size")

    # Fig 1-B: AAPL Dec 340 Call & Sept 290 Put (Hull Fig 1.3)
    S = np.linspace(200, 450, 400)
    prof_call = 100 * (np.maximum(S - 340, 0) - 20.30)
    prof_put = 100 * (12.70 - np.maximum(290 - S, 0))
    fig, axs = ms.figure("wide", 64, ncols=2)
    for ax, y, col, ttl, be, lbl in [
        (axs[0], prof_call, ms.CALL, "Long 1 Dec $340 Call ($2,030 cost)", 360.30, "Long call"),
        (axs[1], prof_put, ms.PUT, "Short 1 Sept $290 Put ($1,270 credit)", 277.30, "Short put"),
    ]:
        ax.fill_between(S, y, 0, where=y >= 0, color=ms.PAD, lw=0, interpolate=True)
        ax.fill_between(S, y, 0, where=y <= 0, color="#E4E5E3", lw=0, interpolate=True)
        ax.plot(S, y, color=col, lw=1.8)
        ms.zero_line(ax)
        ms.point(ax, be, 0, ms.INK, f"BE {be:.2f}", dx=-4, dy=9, ha="right" if col == ms.CALL else "left")
        ax.set(xlim=(200, 450), ylim=(-9000, 10000), xlabel="AAPL price at expiry, $S_T$")
        ax.set_title(ttl)
    ms.save(fig, "ch01_b_aapl_payoffs")
    reg(1, "ch01_b_aapl_payoffs",
        "<b>Figure 1-B (Hull Fig. 1.3).</b> Net profit on 100-share AAPL option contracts from Tables 1.2–1.3 (green shaded profit, grey shaded loss).",
        "Two-panel profit diagram for AAPL long call and short put",
        width="wide", anchor="6.3 Hull's Two AAPL Option Trade Examples")

    # Fig 1-C: Protective Put vs Stock Speculation (Hull Figs 1.4 & 1.5)
    fig, axs = ms.figure("wide", 64, ncols=2)
    S1 = np.linspace(20, 40, 300)
    unhedged = 1000 * S1
    hedged = 1000 * np.maximum(S1, 27.50) - 1000
    axs[0].plot(S1, unhedged, color=ms.HEDGE, lw=1.3)
    axs[0].plot(S1, hedged, color=ms.TOTAL, lw=2.0)
    ms.reference(axs[0], 27.50, "$K = 27.50$")
    ms.end_label(axs[0], 40, hedged[-1], "Hedged", dy=-5)
    ms.end_label(axs[0], 40, unhedged[-1], "Unhedged", dy=4)
    axs[0].set(xlim=(20, 40), ylim=(19000, 41000), xlabel="Stock price, $S_T$")
    axs[0].set_title("Portfolio value ($): Protective put")

    S2 = np.linspace(14, 30, 300)
    st_prof = 100 * (S2 - 20)
    opt_prof = 2000 * np.maximum(S2 - 22.50, 0) - 2000
    axs[1].plot(S2, st_prof, color=ms.HEDGE, lw=1.4)
    axs[1].plot(S2, opt_prof, color=ms.CALL, lw=1.8)
    ms.zero_line(axs[1])
    ms.end_label(axs[1], 30, opt_prof[-1], "2,000 calls", dy=-4)
    ms.end_label(axs[1], 30, st_prof[-1], "100 shares", dy=4)
    axs[1].set(xlim=(14, 30), ylim=(-2600, 13500), xlabel="December stock price, $S_T$")
    axs[1].set_title("Speculation profit ($) on $2,000 budget")
    ms.save(fig, "ch01_c_hedge_vs_speculate")
    reg(1, "ch01_c_hedge_vs_speculate",
        "<b>Figure 1-C (Hull Figs. 1.4 &amp; 1.5).</b> Left: Protective put caps downside at $26,500 while retaining upside. Right: Embedded option leverage vs. direct equity.",
        "Two-panel comparison of protective put hedging and option leverage",
        width="wide", anchor="8.2 Hedging with Options")

    # --- CHAPTER 2 ---
    t = np.linspace(0, 1, 300)
    S_path = 100 + 8 * np.sin(2.5 * np.pi * t)
    F_cont = S_path + 14 * (1 - t)
    F_back = S_path - 14 * (1 - t)
    fig, axs = ms.figure("wide", 60, ncols=2)
    axs[0].plot(t, F_cont, color=ms.CALL, lw=1.8); axs[0].plot(t, S_path, color=ms.HEDGE, lw=1.3)
    ms.end_label(axs[0], 1, F_cont[-1], "$F_T = S_T$")
    axs[0].set(xlim=(0, 1.05), xticks=[0, 1], xticklabels=["Today", "Delivery"], yticks=[], xlabel="Time")
    axs[0].set_title("Contango convergence ($F_t > S_t$)")
    axs[1].plot(t, F_back, color=ms.PUT, lw=1.8); axs[1].plot(t, S_path, color=ms.HEDGE, lw=1.3)
    ms.end_label(axs[1], 1, F_back[-1], "$F_T = S_T$")
    axs[1].set(xlim=(0, 1.05), xticks=[0, 1], xticklabels=["Today", "Delivery"], yticks=[], xlabel="Time")
    axs[1].set_title("Backwardation convergence ($F_t < S_t$)")
    ms.save(fig, "ch02_a_convergence")
    reg(2, "ch02_a_convergence",
        "<b>Figure 2-A (Hull Fig. 2.1).</b> Convergence of futures price to spot price as delivery approaches under contango and backwardation.",
        "Two-panel futures to spot convergence diagram",
        width="wide", anchor="2.3")

    # Margin trajectory from Table 2.1
    days = np.arange(0, 17)
    bals = [12000, 11820, 11340, 11640, 10860, 10680, 9960, 7980, 9600, 10860, 10020, 8220, 9660, 11100, 11520, 11700, 15180]
    # Wait: Day 7 had a $4,020 call restoring balance to 12,000; Day 11 had $3,780 call restoring to 12,000!
    post_call = [12000, 11820, 11340, 11640, 10860, 10680, 9960, 12000, 10620, 11880, 11040, 12000, 13440, 14880, 15300, 15480, 15180]
    fig, ax = ms.figure("text", 64)
    ax.plot(days, np.array(post_call) / 1000, color=ms.CALL, lw=1.8)
    ms.reference(ax, 12.0, "Initial $12k", axis="y", at=0.98)
    ms.reference(ax, 9.0, "Maintenance $9k", axis="y", at=0.98)
    ms.point(ax, 7, 7.98, ms.PUT, "Day 7 call +$4,020", dx=6, dy=-2)
    ms.point(ax, 11, 8.22, ms.PUT, "Day 11 call +$3,780", dx=6, dy=-2)
    ax.set(xlim=(0, 16), ylim=(7.0, 16.5), xlabel="Trading day (Table 2.1)")
    ax.set_title("Margin balance ($ thousands)")
    ms.save(fig, "ch02_b_margin_trajectory")
    reg(2, "ch02_b_margin_trajectory",
        "<b>Figure 2-B.</b> Daily margin account trajectory (Hull Table 2.1, 2 long gold futures). Breaching the $9,000 maintenance threshold triggers variation calls back to $12,000.",
        "Daily margin account balance with maintenance threshold and margin calls",
        anchor="2.4")

    # --- CHAPTER 3 ---
    h = np.linspace(0, 1.5, 300)
    v_h = 0.0263**2 + h**2 * 0.0313**2 - 2 * h * 0.928 * 0.0263 * 0.0313
    h_opt = 0.928 * 0.0263 / 0.0313
    v_min = 0.0263**2 * (1 - 0.928**2)
    fig, ax = ms.figure("text", 64)
    ax.plot(h, v_h * 1e4, color=ms.HEDGE, lw=1.8)
    ms.point(ax, h_opt, v_min * 1e4, ms.TOTAL, f"$h^* = {h_opt:.3f}$", dx=8, dy=6)
    ax.set(xlim=(0, 1.5), ylim=(0, 12), xlabel="Hedge ratio, $h$")
    ax.set_title("Portfolio variance ($10^{-4}$)")
    ms.save(fig, "ch03_a_min_var_hedge")
    reg(3, "ch03_a_min_var_hedge",
        "<b>Figure 3-A (Hull Fig. 3.3 &amp; Example 3.3).</b> Hedged portfolio variance reaches its global minimum at $h^* = \\rho\\sigma_S/\\sigma_F = 0.778$ ($R^2 = 86.1\\%$).",
        "Convex quadratic curve of portfolio variance against hedge ratio",
        anchor="3.4")

    # --- CHAPTER 4 ---
    mats = np.array([0.25, 0.5, 1.0, 1.5, 2.0])
    zeros = np.array([1.603, 2.010, 2.225, 2.284, 2.416])
    fwds = np.array([1.603, 2.417, 2.440, 2.402, 2.812])
    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(mats, zeros, color=ms.CALL, lw=1.8, marker="o", ms=4)
    axs[0].step([0, 0.25, 0.5, 1.0, 1.5, 2.0], [1.603, 1.603, 2.417, 2.440, 2.402, 2.812], where="pre", color=ms.PUT, lw=1.5)
    ms.end_label(axs[0], 2.0, zeros[-1], "Zero rate", dy=-6)
    ms.end_label(axs[0], 2.0, fwds[-1], "Forward rate", dy=4)
    axs[0].set(xlim=(0, 2.25), ylim=(1.2, 3.2), xlabel="Maturity, $T$ (years)")
    axs[0].set_title("Bootstrapped zero vs. forward rate (%)")

    y_g = np.linspace(0.04, 0.20, 300)
    cfs = [(0.5, 5), (1.0, 5), (1.5, 5), (2.0, 5), (2.5, 5), (3.0, 105)]
    B_y = np.sum([c * np.exp(-y_g * ti) for ti, c in cfs], axis=0)
    B0, D0 = 94.213, 2.653
    B_tan = B0 - B0 * D0 * (y_g - 0.12)
    axs[1].plot(y_g * 100, B_y, color=ms.CALL, lw=1.8)
    axs[1].plot(y_g * 100, B_tan, color=ms.PUT, lw=1.3)
    ms.point(axs[1], 12.0, B0, ms.TOTAL, "$y=12\\%$, $D=2.653$", dx=6, dy=6)
    ms.end_label(axs[1], 20, B_y[-1], "Exact price", dy=5)
    ms.end_label(axs[1], 20, B_tan[-1], "Duration tangent", dy=-5)
    axs[1].set(xlim=(4, 20), ylim=(68, 120), xlabel="Continuous yield, $y$ (%)")
    axs[1].set_title("Bond price convexity ($)")
    ms.save(fig, "ch04_a_curves_and_convexity")
    reg(4, "ch04_a_curves_and_convexity",
        "<b>Figure 4-A (Hull Figs. 4.1–4.2).</b> Left: Bootstrapped zero curve vs. implied step forward rates (Tables 4.3–4.4). Right: Bond price convexity lies strictly above the duration tangent.",
        "Zero and forward curves alongside bond price convexity vs duration tangent",
        width="wide", anchor="4.7")

    # --- CHAPTER 5 ---
    T_g = np.linspace(0, 2, 300)
    fig, ax = ms.figure("text", 62)
    ax.plot(T_g, 100 * np.exp((0.05 + 0.02 - 0.00) * T_g), color=ms.CALL, lw=1.8)
    ax.plot(T_g, 100 * np.exp((0.05 + 0.02 - 0.04) * T_g), color=ms.HEDGE, lw=1.6)
    ax.plot(T_g, 100 * np.exp((0.05 + 0.02 - 0.11) * T_g), color=ms.PUT, lw=1.6)
    ms.end_label(ax, 2, 100 * np.exp(0.14), "Investment ($y=0\\%$)")
    ms.end_label(ax, 2, 100 * np.exp(0.06), "Moderate ($y=4\\%$)")
    ms.end_label(ax, 2, 100 * np.exp(-0.08), "Tight supply ($y=11\\%$)")
    ax.set(xlim=(0, 2.15), ylim=(88, 118), xlabel="Futures maturity, $T$ (years)")
    ax.set_title("Futures price ($), $S_0 = 100$")
    ms.save(fig, "ch05_a_convenience_yield")
    reg(5, "ch05_a_convenience_yield",
        "<b>Figure 5-A.</b> Cost of carry $c = r + u$ vs. convenience yield $y$ determines whether commodity futures trade in contango ($y < r+u$) or backwardation ($y > r+u$).",
        "Futures term structures for varying convenience yields",
        anchor="5.11")

    # --- CHAPTER 6 ---
    T1 = np.linspace(0.25, 10, 300)
    conv_ed = 0.5 * (0.012 ** 2) * T1 * (T1 + 0.25) * 10000  # bps
    conv_sofr = (0.012 ** 2) * (T1**2 + T1*(T1+0.25) + (T1+0.25)**2) / 6.0 * 10000
    fig, ax = ms.figure("text", 62)
    ax.plot(T1, conv_ed, color=ms.CALL, lw=1.8)
    ax.plot(T1, conv_sofr, color=ms.PUT, lw=1.2)
    ms.end_label(ax, 10, conv_ed[-1], f"Convexity bias ({conv_ed[-1]:.1f} bp)")
    ax.set(xlim=(0, 10.5), ylim=(0, 85), xlabel="Contract start maturity, $T_1$ (years)")
    ax.set_title("Futures minus forward rate (bp)")
    ms.save(fig, "ch06_a_convexity_bias")
    reg(6, "ch06_a_convexity_bias",
        "<b>Figure 6-A.</b> Eurodollar and 3-month SOFR convexity adjustment ($\\frac{1}{2}\\sigma^2 T_1 T_2$, with $\\sigma = 1.2\\%$): bias grows quadratically with horizon.",
        "Quadratic growth of Eurodollar and SOFR convexity bias over maturity",
        anchor="6.3")

    # --- CHAPTER 7 ---
    t = np.linspace(0, 5, 400)
    irs_pfe = 2.6 * np.sqrt(t) * (1 - t / 5.0)
    ccs_pfe = 3.0 * np.sqrt(t)
    fig, ax = ms.figure("text", 64)
    ax.plot(t, ccs_pfe, color=ms.PUT, lw=1.8)
    ax.plot(t, irs_pfe, color=ms.CALL, lw=1.8)
    ms.point(ax, 5/3, 2.6 * np.sqrt(5/3) * (2/3), ms.CALL, "IRS peak $T/3$", dx=6, dy=6)
    ms.end_label(ax, 5, ccs_pfe[-1], "Currency swap")
    ms.end_label(ax, 5, irs_pfe[-1], "Interest rate swap", dy=6)
    ax.set(xlim=(0, 5.3), ylim=(0, 7.5), xlabel="Time, $t$ (years)")
    ax.set_title("Potential Future Exposure (% of notional)")
    ms.save(fig, "ch07_a_exposure_profiles")
    reg(7, "ch07_a_exposure_profiles",
        "<b>Figure 7-A.</b> Credit exposure profiles: IRS exposure peaks near $T/3$ (amortizing cash flows vs. diffusion), while currency swap exposure rises until final principal exchange.",
        "IRS hump-shaped credit exposure vs monotonically rising currency swap exposure",
        anchor="7.11")

    # --- CHAPTER 8 ---
    # Extract exact vector data for Hull Fig 8.4 Case-Shiller from PDF p.207!
    p207 = doc[206]
    # Axis in p207: x from 148.5 to 380.38 => Jan-87 to Jan-20 (33.1 yrs), y from 256.31 (50) to 129.32 (250)
    # Wait: exact y-axis box is drawing[2]/drawing[3]: let's read exact axis lines
    cs_x, cs_y = [], []
    for d in [p207.get_drawings()[4], p207.get_drawings()[5]]:
        for it in d["items"]:
            p = it[1] if it[0] == "l" else it[-1]
            yr = 1987.0 + (p.x - 148.501) / (380.382 - 148.501) * 33.15
            val = 50.0 + (264.0 - p.y) / (264.0 - 117.5) * 200.0
            cs_x.append(yr); cs_y.append(val)
    fig, ax = ms.figure("text", 66)
    ax.plot(cs_x, cs_y, color=ms.TOTAL, lw=1.6)
    ms.point(ax, 2006.4, max(cs_y[:260]), ms.PUT, "2006 peak", dx=0, dy=10, ha="center")
    ax.set(xlim=(1987, 2021), ylim=(50, 260), xlabel="Year (Jan 1987 – Feb 2020)")
    ax.set_title("S&P/Case–Shiller Composite-10 Index")
    ms.save(fig, "ch08_a_case_shiller")
    reg(8, "ch08_a_case_shiller",
        "<b>Figure 8-A (Hull Fig. 8.4).</b> S&amp;P/Case–Shiller Composite-10 U.S. House Price Index (1987–2020), showing the 2000–2006 bubble and nationwide crash.",
        "Historical S&P/Case-Shiller Composite-10 house price index 1987 to 2020",
        anchor="8.2")

    # Fig 8-B: Cliff risk ABS AAA vs CDO AAA vs CDO^2 AAA + Gaussian Copula correlation sensitivity
    L = np.linspace(0, 35, 500)
    abs_sr = np.clip((L - 20) / 80, 0, 1) * 100
    m_abs = np.clip((L - 5) / 15, 0, 1)
    cdo_sr = np.clip((m_abs - 0.35) / 0.65, 0, 1) * 100
    cdo_mz = np.clip((m_abs - 0.10) / 0.25, 0, 1)
    cdo2_sr = np.clip((cdo_mz - 0.35) / 0.65, 0, 1) * 100
    fig, axs = ms.figure("wide", 64, ncols=2)
    axs[0].plot(L, abs_sr, color=ms.HEDGE, lw=1.6)
    axs[0].plot(L, cdo_sr, color=ms.CALL, lw=1.8)
    axs[0].plot(L, cdo2_sr, color=ms.PUT, lw=1.8)
    ms.end_label(axs[0], 35, abs_sr[-1], "ABS AAA (20–100%)", dy=4)
    ms.end_label(axs[0], 35, 100, "CDO AAA (10.25–20%)", dy=-6)
    ms.label(axs[0], 10.25, 100, "CDO² AAA\n(7.81–10.25%)", dx=-4, dy=-16, ha="right")
    axs[0].set(xlim=(0, 36), ylim=(-4, 112), xlabel="Underlying mortgage pool loss, $L$ (%)")
    axs[0].set_title("AAA tranche principal loss (%)")

    rhos = np.linspace(0.02, 0.60, 40)
    z_grid = np.linspace(-5.5, 5.5, 600)
    dz = z_grid[1] - z_grid[0]
    w_z = n(z_grid) * dz
    k_p = norm.ppf(0.05)
    el_eq, el_abssr, el_cdosr = [], [], []
    for r_c in rhos:
        Lp = 0.60 * N((k_p - np.sqrt(r_c) * z_grid) / np.sqrt(1 - r_c)) * 100
        el_eq.append(np.sum(w_z * np.clip(Lp / 5, 0, 1) * 100))
        el_abssr.append(np.sum(w_z * np.clip((Lp - 20) / 80, 0, 1) * 100))
        mm = np.clip((Lp - 5) / 15, 0, 1)
        el_cdosr.append(np.sum(w_z * np.clip((mm - 0.35) / 0.65, 0, 1) * 100))
    axs[1].plot(rhos, el_eq, color=ms.HEDGE, lw=1.6)
    axs[1].plot(rhos, el_cdosr, color=ms.PUT, lw=1.8)
    axs[1].plot(rhos, el_abssr, color=ms.CALL, lw=1.6)
    ms.end_label(axs[1], 0.60, el_eq[-1], "ABS Equity EL", dy=0)
    ms.end_label(axs[1], 0.60, el_cdosr[-1], "CDO AAA EL", dy=0)
    ms.end_label(axs[1], 0.60, el_abssr[-1], "ABS AAA EL", dy=3)
    axs[1].set(xlim=(0, 0.65), ylim=(0, 65), xlabel="Asset correlation, $\\rho$")
    axs[1].set_title("Gaussian copula tranche EL (%)")
    ms.save(fig, "ch08_b_waterfall_and_copula")
    reg(8, "ch08_b_waterfall_and_copula",
        "<b>Figure 8-B.</b> Left: Resecuritization cliff risk—CDO² AAA is 100% wiped out before CDO AAA loses a dollar, which wipes out before ABS AAA begins losing. Right: Rising $\\rho$ cuts Equity EL while exploding CDO AAA EL.",
        "Tranche loss profiles and Vasicek Gaussian copula correlation sensitivity",
        width="wide", anchor="7.2")

    # --- CHAPTER 9 ---
    labels = ["No-Default\nValue", "− CVA", "+ DVA", "− FVA", "− MVA", "− KVA", "Desk\nPrice"]
    vals = [100.0, -3.5, 1.8, -2.2, -1.4, -2.8, 91.9]
    bottoms = [0, 96.5, 96.5, 96.1, 94.7, 91.9, 0]
    heights = [100, 3.5, 1.8, 2.2, 1.4, 2.8, 91.9]
    cols = [ms.TOTAL, ms.PUT, ms.HEDGE, ms.OTHER, ms.CALL, ms.CALL, ms.TOTAL]
    fig, ax = ms.figure("text", 64)
    ax.bar(range(len(labels)), heights, bottom=bottoms, color=cols, width=0.58)
    for idx, (b, h, v) in enumerate(zip(bottoms, heights, vals)):
        ms.label(ax, idx, b + h, f"{v:+.1f}" if 0 < idx < 6 else f"{v:.1f}", dx=0, dy=6, ha="center")
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylim=(86, 104))
    ax.set_title("Valuation bridge (illustrative $M)")
    ms.save(fig, "ch09_a_xva_bridge")
    reg(9, "ch09_a_xva_bridge",
        "<b>Figure 9-A.</b> Illustrative XVA valuation waterfall bridging theoretical risk-free no-default value to live dealer desk pricing.",
        "XVA waterfall chart from no-default value to desk price",
        anchor="1. Big-Picture")

    # --- CHAPTER 10 ---
    S = np.linspace(30, 70, 300)
    K, c, p = 50.0, 4.0, 3.0
    fig, axs = ms.figure("wide", 74, nrows=2, ncols=2)
    specs = [
        (axs[0,0], np.maximum(S - K, 0) - c, ms.CALL, "Long Call"),
        (axs[0,1], c - np.maximum(S - K, 0), ms.CALL, "Short Call"),
        (axs[1,0], np.maximum(K - S, 0) - p, ms.PUT, "Long Put"),
        (axs[1,1], p - np.maximum(K - S, 0), ms.PUT, "Short Put"),
    ]
    for ax, y, col, ttl in specs:
        ax.fill_between(S, y, 0, where=y >= 0, color=ms.PAD, lw=0, interpolate=True)
        ax.fill_between(S, y, 0, where=y <= 0, color="#E4E5E3", lw=0, interpolate=True)
        ax.plot(S, y, color=col, lw=1.8)
        ms.zero_line(ax); ms.reference(ax, K, "$K=50$")
        ax.set(xlim=(30, 70), ylim=(-18, 18))
        ax.set_title(ttl)
    axs[1,0].set_xlabel("Stock price, $S_T$"); axs[1,1].set_xlabel("Stock price, $S_T$")
    ms.save(fig, "ch10_a_four_positions")
    reg(10, "ch10_a_four_positions",
        "<b>Figure 10-A (Hull Figs. 10.1–10.4).</b> Payoff/profit symmetry across all four basic European option positions ($K = 50, c = 4, p = 3$).",
        "Four-panel long call, short call, long put, short put profit diagrams",
        width="wide", anchor="10.2")

    # --- CHAPTER 11 ---
    t = np.linspace(0, 1.0, 300)
    K = 50.0
    S_star = K * (0.68 + 0.32 * (t ** 1.8))
    fig, ax = ms.figure("text", 62)
    ax.fill_between(t, 0, S_star, color="#E4E5E3", lw=0)
    ax.fill_between(t, S_star, 60, color=ms.PAD, lw=0)
    ax.plot(t, S_star, color=ms.PUT, lw=2.0)
    ms.reference(ax, K, "$K = 50$", axis="y", at=0.05)
    ms.label(ax, 0.45, 22, "Immediate Exercise\n$P = K - S$", ha="center")
    ms.label(ax, 0.45, 48, "Continuation Region\n$P > K - S$", ha="center")
    ax.set(xlim=(0, 1), ylim=(10, 60), xlabel="Time, $t$ (maturity $T = 1$)")
    ax.set_title("American put exercise boundary, $S^*(t)$")
    ms.save(fig, "ch11_a_early_exercise_boundary")
    reg(11, "ch11_a_early_exercise_boundary",
        "<b>Figure 11-A (Hull Fig. 11.7).</b> Critical free-boundary $S^*(t)$ separating continuation from immediate exercise for a non-dividend American put.",
        "American put early-exercise boundary over time to expiration",
        anchor="11.6")

    # --- CHAPTER 12 ---
    # Reuse example_figures ch12_a_straddle if present, plus 4-panel spreads!
    S = np.linspace(25, 55, 401)
    fig, axs = ms.figure("wide", 78, nrows=2, ncols=2)
    bull = np.maximum(S - 35, 0) - np.maximum(S - 45, 0) - 4.0
    bear = np.maximum(45 - S, 0) - np.maximum(35 - S, 0) - 4.0
    bfly = np.maximum(S - 35, 0) - 2 * np.maximum(S - 40, 0) + np.maximum(S - 45, 0) - 1.2
    condor = np.maximum(S - 32, 0) - np.maximum(S - 37, 0) - np.maximum(S - 43, 0) + np.maximum(S - 48, 0) - 2.0
    for ax, y, ttl in [
        (axs[0,0], bull, "Bull Call Spread (35 / 45)"),
        (axs[0,1], bear, "Bear Put Spread (45 / 35)"),
        (axs[1,0], bfly, "Long Call Butterfly (35 / 40 / 45)"),
        (axs[1,1], condor, "Long Call Condor (32 / 37 / 43 / 48)"),
    ]:
        ax.fill_between(S, y, 0, where=y >= 0, color=ms.PAD, lw=0, interpolate=True)
        ax.fill_between(S, y, 0, where=y <= 0, color="#E4E5E3", lw=0, interpolate=True)
        ax.plot(S, y, color=ms.TOTAL, lw=2.0); ms.zero_line(ax)
        ax.set(xlim=(25, 55), ylim=(-5.5, 7.5))
        ax.set_title(ttl)
    axs[1,0].set_xlabel("Stock price, $S_T$"); axs[1,1].set_xlabel("Stock price, $S_T$")
    ms.save(fig, "ch12_b_spreads_gallery")
    reg(12, "ch12_a_straddle",
        "<b>Figure 12-A.</b> Bottom straddle profit ($K=40, c=4.76, p=0.81$) combining long call and long put.",
        "Straddle profit diagram",
        anchor="12.4")
    reg(12, "ch12_b_spreads_gallery",
        "<b>Figure 12-B.</b> Payoff profiles for bull call spread, bear put spread, butterfly spread, and iron/call condor.",
        "Four-panel gallery of option spread strategies",
        width="wide", anchor="12.3")

    # --- CHAPTER 13 ---
    N_steps = np.arange(4, 65)
    S0, K, r, sig, T = 50.0, 50.0, 0.05, 0.30, 1.0
    exact_p = bsm_put(S0, K, r, sig, T)
    tree_p = []
    for nn in N_steps:
        dt = T / nn; u = np.exp(sig * np.sqrt(dt)); d = 1 / u; p = (np.exp(r * dt) - d) / (u - d)
        j = np.arange(nn + 1)
        pay = np.maximum(K - S0 * (u ** j) * (d ** (nn - j)), 0)
        for _ in range(nn):
            pay = np.exp(-r * dt) * (p * pay[1:] + (1 - p) * pay[:-1])
        tree_p.append(pay[0])
    fig, ax = ms.figure("text", 62)
    ax.plot(N_steps, tree_p, color=ms.CALL, lw=1.4)
    ms.reference(ax, exact_p, f"BSM exact = {exact_p:.3f}", axis="y", at=0.98)
    ax.set(xlim=(4, 65), xlabel="Number of binomial steps, $n$")
    ax.set_title("CRR European put convergence ($)")
    ms.save(fig, "ch13_a_binomial_convergence")
    reg(13, "ch13_a_binomial_convergence",
        "<b>Figure 13-A.</b> Odd–even sawtooth oscillation as the CRR binomial tree ($S_0=K=50$) converges toward the Black–Scholes–Merton price.",
        "CRR binomial tree price oscillating around BSM exact price as n increases",
        anchor="13.9")

    # --- CHAPTER 14 ---
    rng = np.random.default_rng(140)
    t_fbm = np.linspace(0, 1, 250)
    dt_f = t_fbm[1] - t_fbm[0]
    fig, ax = ms.figure("text", 64)
    for H, col, lbl, dy in [(0.12, ms.PUT, "Rough ($H=0.12$)", 4), (0.50, ms.TOTAL, "Brownian ($H=0.50$)", 0), (0.85, ms.CALL, "Persistent ($H=0.85$)", -4)]:
        # Cholesky of exact fBM covariance matrix
        ti = t_fbm[1:, None]; tj = t_fbm[None, 1:]
        cov = 0.5 * (ti ** (2 * H) + tj ** (2 * H) - np.abs(ti - tj) ** (2 * H)) + 1e-10 * np.eye(249)
        L_c = np.linalg.cholesky(cov)
        B_h = np.concatenate([[0], L_c @ rng.normal(size=249)])
        ax.plot(t_fbm, B_h, color=col, lw=1.2 if H < 0.5 else 1.5)
        ms.end_label(ax, 1.0, B_h[-1], lbl, dy=dy)
    ms.zero_line(ax)
    ax.set(xlim=(0, 1.05), xlabel="Time, $t$")
    ax.set_title("Simulated fractional Brownian motion paths")
    ms.save(fig, "ch14_a_fbm_paths")
    reg(14, "ch14_a_fbm_paths",
        "<b>Figure 14-A.</b> Simulated fractional Brownian motion paths (Cholesky construction): rough anti-persistent ($H=0.12$, rough volatility), standard Brownian ($H=0.50$), and long-memory persistent ($H=0.85$).",
        "Three fractional Brownian motion paths comparing Hurst parameters H=0.12, 0.50, and 0.85",
        anchor="14.8")

    # --- CHAPTER 15 ---
    # Also ensure ch15_a_lognormal_centres and ch15_b_call_value are registered!
    reg(15, "ch15_a_lognormal_centres",
        "<b>Figure 15-A.</b> Skew separates the three centres of a lognormal stock price ($S_0 = 40$, $\\mu = 16\\%$, $\\sigma = 45\\%$, $T = 1.5$ years).",
        "Right-skewed lognormal density with mode, median, and mean marked",
        anchor="15.1")
    reg(15, "ch15_b_call_value",
        "<b>Figure 15-B.</b> Call value of Example 15.6 ($4.76$ at $S_0 = 42$) sits strictly above intrinsic payoff ($K = 40, r = 10\\%, \\sigma = 20\\%, T = 0.5$).",
        "Call option value above intrinsic payoff",
        anchor="15.8")

    # --- CHAPTER 16 ---
    S_eso = np.linspace(20, 80, 300)
    reg_c = bsm_call(S_eso, 40, 0.05, 0.25, 10.0)
    fig, ax = ms.figure("text", 62)
    ax.plot(S_eso, reg_c, color=ms.CALL, lw=1.6)
    ax.plot(S_eso, reg_c * 0.78, color=ms.HEDGE, lw=1.6)
    ax.plot(S_eso, np.maximum(S_eso - 40, 0), color=ms.INK, lw=1.0)
    ms.end_label(ax, 80, reg_c[-1], "10-yr European call", dy=0)
    ms.end_label(ax, 80, reg_c[-1] * 0.78, "ESO (exit + barrier)", dy=0)
    ms.end_label(ax, 80, 40, "Intrinsic", dy=0)
    ax.set(xlim=(20, 84), ylim=(0, 58), xlabel="Stock price, $S_0$")
    ax.set_title("Employee stock option vs. regular call ($)")
    ms.save(fig, "ch16_a_eso_discount")
    reg(16, "ch16_a_eso_discount",
        "<b>Figure 16-A.</b> Pre-vesting forfeiture, post-vesting departure exits, and suboptimal early exercise ($M K$) reduce ESO fair value below a 10-year marketable call.",
        "ESO value below regular call value across stock prices",
        anchor="16.4")

    # --- CHAPTER 17 ---
    T_s = np.linspace(0.25, 30, 300)
    sig = 0.20
    put_cost = 100 * (2 * N(0.5 * sig * np.sqrt(T_s)) - 1)
    shortfall_prob = N((-0.05 + 0.5 * sig**2) * np.sqrt(T_s) / sig) * 100
    fig, axs = ms.figure("wide", 62, ncols=2)
    axs[0].plot(T_s, shortfall_prob, color=ms.HEDGE, lw=1.8)
    axs[0].set(xlim=(0, 30), ylim=(0, 50), xlabel="Horizon, $T$ (years)")
    axs[0].set_title("Physical shortfall probability (%)")
    axs[1].plot(T_s, put_cost, color=ms.PUT, lw=1.8)
    ms.reference(axs[1], 100, "$S_0 = 100$", axis="y", at=0.98)
    axs[1].set(xlim=(0, 30), ylim=(0, 105), xlabel="Horizon, $T$ (years)")
    axs[1].set_title("Cost of total-return guarantee ($)")
    ms.save(fig, "ch17_a_snapshot_17_1")
    reg(17, "ch17_a_snapshot_17_1",
        "<b>Figure 17-A (Business Snapshot 17.1).</b> Bodie's time-diversification paradox: physical shortfall probability falls with horizon $T$, yet the no-arbitrage guarantee cost rises monotonically toward $S_0$.",
        "Two-panel comparison of shortfall probability falling vs guarantee put cost rising with horizon",
        width="wide", anchor="17.4")

    # --- CHAPTER 18 ---
    F = np.linspace(30, 70, 300)
    c_blk = np.exp(-0.06 * 1.0) * (F * N(d1(F, 50, 0, 0.25, 1.0)) - 50 * N(d1(F, 50, 0, 0.25, 1.0) - 0.25))
    c_fs = c_blk * np.exp(0.06 * 1.0)
    fig, ax = ms.figure("text", 62)
    ax.plot(F, c_fs, color=ms.OTHER, lw=1.8)
    ax.plot(F, c_blk, color=ms.CALL, lw=1.8)
    ax.plot(F, np.maximum(F - 50, 0), color=ms.INK, lw=1.0)
    ms.end_label(ax, 70, c_fs[-1], "Futures-style ($e^{rT} c$)", dy=3)
    ms.end_label(ax, 70, c_blk[-1], "Regular Black-76", dy=-5)
    ax.set(xlim=(30, 74), ylim=(0, 24), xlabel="Futures price, $F_0$")
    ax.set_title("Futures call value ($), $K = 50$")
    ms.save(fig, "ch18_a_futures_style")
    reg(18, "ch18_a_futures_style",
        "<b>Figure 18-A.</b> Futures-style option margining eliminates upfront discounting, raising the quoted futures-style price by $e^{rT}$ above Black's regular premium.",
        "Regular Black-76 vs futures-style option values",
        anchor="18.11")

    return manifest


if __name__ == "__main__":
    build_all_37_plates()
    m = build_ch01_to_ch18_figures()
    (HERE / "manifest_part1.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print("Saved manifest_part1.json:", sum(len(v) for v in m.values()), "interior figures for Ch 1-18.")
