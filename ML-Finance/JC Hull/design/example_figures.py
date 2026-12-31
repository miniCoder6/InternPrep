"""Reference figures for the design specification. Run: python example_figures.py
All curves are computed from the formulas in the chapters."""
import numpy as np
from scipy.stats import norm
import monograph_style as ms

N, n = norm.cdf, norm.pdf

def d1(S, K, r, v, T): return (np.log(S / K) + (r + v * v / 2) * T) / (v * np.sqrt(T))
def call(S, K, r, v, T):
    a = d1(S, K, r, v, T); return S * N(a) - K * np.exp(-r * T) * N(a - v * np.sqrt(T))
def lognormal(s, S0, mu, v, T):
    m, w = np.log(S0) + (mu - v * v / 2) * T, v * np.sqrt(T)
    return np.exp(-(np.log(s) - m) ** 2 / (2 * w * w)) / (s * w * np.sqrt(2 * np.pi))


def plates():
    s = np.linspace(1, 140, 700)
    y = lognormal(s, 40, .16, .45, 1.5)
    ms.save(ms.plate(s, y, mark=40 * np.exp(.16 * 1.5)), "ch15_plate")
    S = np.linspace(20, 60, 600)
    ms.save(ms.plate(S, np.maximum(S - 40, 0) - 4.76, mark=None,
                     second=call(S, 40, .10, .20, .5) - 4.76), "ch10_plate")
    S = np.linspace(25, 80, 600)
    ms.save(ms.plate(S, n(d1(S, 49, .05, .2, .3846)) / (S * .2 * np.sqrt(.3846)), mark=49), "ch19_plate")


def lognormal_centres():
    S0, mu, v, T = 40, .16, .45, 1.5
    s = np.linspace(.5, 140, 800); g = lognormal(s, S0, mu, v, T)
    fig, ax = ms.figure("text", 70)
    ax.fill_between(s, g, color=ms.HEDGE, alpha=.10, lw=0); ax.plot(s, g, color=ms.HEDGE)
    for name, k, y, ha, dx in [("Mode", mu - 1.5 * v * v, 1.10, "right", -4),
                               ("Median", mu - .5 * v * v, 1.10, "left", 4), ("Mean", mu, .90, "left", 4)]:
        x = S0 * np.exp(k * T); h = lognormal(x, S0, mu, v, T)
        ax.plot([x, x], [0, h], color=ms.INK, lw=.7); ms.point(ax, x, h, ms.HEDGE)
        ms.label(ax, x, h, f"{name} {x:.1f}", dx=dx + (3 if ha == "left" else -3), dy=5, ha=ha)
    ax.set(xlim=(0, 140), ylim=(0, g.max() * 1.15), xlabel="Stock price at maturity, $S_T$", yticks=[])
    ax.set_title("Probability density")
    ms.save(fig, "ch15_a_lognormal_centres", png=True)


def call_value():
    S = np.linspace(28, 56, 500); c = call(S, 40, .10, .20, .5)
    fig, ax = ms.figure("text", 74)
    ax.plot(S, np.maximum(S - 40, 0), color=ms.INK, lw=1); ax.plot(S, c, color=ms.CALL, lw=1.8)
    ms.reference(ax, 40, "$K = 40$")
    ms.end_label(ax, 56, c[-1], "Value today", dy=3); ms.end_label(ax, 56, 16, "Payoff at expiry", dy=-4)
    ms.point(ax, 42, call(42, 40, .10, .20, .5), ms.CALL, "$S_0 = 42$\n$c = 4.76$", dx=-3, dy=24)
    ax.set(xlim=(28, 56), ylim=(0, 18.5), xlabel="Stock price, $S$", yticks=range(0, 19, 3)); ax.set_title("Call option ($)")
    ms.save(fig, "ch15_b_call_value", png=True)


def straddle():
    S = np.linspace(20, 60, 401); c, p = 4.76, 0.81
    lc, lp = np.maximum(S - 40, 0) - c, np.maximum(40 - S, 0) - p; t = lc + lp
    fig, ax = ms.figure("text", 76)
    ax.fill_between(S, t, 0, where=t >= 0, color=ms.PAD, lw=0, interpolate=True)
    ax.fill_between(S, t, 0, where=t <= 0, color="#E4E5E3", lw=0, interpolate=True)
    ax.plot(S, lc, color=ms.CALL, lw=1.1); ax.plot(S, lp, color=ms.PUT, lw=1.1); ax.plot(S, t, color=ms.TOTAL, lw=2.2)
    ms.zero_line(ax)
    ms.end_label(ax, 60, lc[-1], "Long call", dy=4); ms.end_label(ax, 60, t[-1], "Straddle", dy=-4); ms.end_label(ax, 60, lp[-1], "Long put", dy=0)
    for b, dx, ha in ((40 - c - p, 4, "left"), (40 + c + p, -4, "right")):
        ms.point(ax, b, 0, ms.INK); ms.label(ax, b, 0, f"{b:.2f}", dx=dx, dy=8, ha=ha)
    ax.set(xlim=(20, 60), ylim=(-8, 21), xlabel="Stock price at expiry, $S_T$", yticks=range(-5, 21, 5)); ax.set_title("Profit ($)")
    ms.save(fig, "ch12_a_straddle", png=True)


def greeks():
    S = np.linspace(25, 80, 400); K, r, v = 49, .05, .2
    fig, axs = ms.figure("wide", 62, ncols=3)
    shades = [ms.SEQ(.35), ms.SEQ(.65), ms.SEQ(1.)]
    for T, col in zip((1, .3846, .08), shades):
        a = d1(S, K, r, v, T)
        for ax, y in zip(axs, (N(a), n(a) / (S * v * np.sqrt(T)), S * np.sqrt(T) * n(a) / 100)):
            ax.plot(S, y, color=col, label={1: "1 year", .3846: "20 weeks", .08: "1 month"}[T])
    for ax, t in zip(axs, ("Delta", "Gamma (per $)", "Vega (per volatility point)")):
        ax.set_title(t); ax.axvline(K, color=ms.QUIET, lw=.9, ls=(0, (5, 3)), zorder=1); ax.set(xlim=(25, 80), xticks=(30, 49, 70), xlabel="Stock price, $S$"); ax.set_ylim(0)
    axs[2].set_yticks((0, .05, .10, .15, .20))
    axs[0].legend(title="Time to maturity", title_fontsize=8, alignment="left", loc="upper left", bbox_to_anchor=(-.02, 1.0))
    ms.save(fig, "ch19_a_greeks_by_maturity", png=True)


if __name__ == "__main__":
    for f in (plates, lognormal_centres, call_value, straddle, greeks): f()
