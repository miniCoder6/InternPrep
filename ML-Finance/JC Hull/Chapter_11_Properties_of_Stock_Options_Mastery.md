# Chapter 11: Properties of Stock Options — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 11 (pp. 247–267)

> **Chapter Thesis:** A surprising amount can be said about option prices **without any model of how stock prices move**. Portfolio-dominance arguments alone give upper and lower bounds, tie calls to puts through **put–call parity**, and settle most early-exercise questions: an American call on a non-dividend-paying stock should **never** be exercised early, an American put **sometimes should**, and with dividends a call may be exercised **only immediately before an ex-dividend date**. Any pricing model (binomial trees, Black–Scholes–Merton, stochastic volatility) must respect every result in this chapter.

---

## Table of Contents

1. [Big-Picture Foundations & Chapter Roadmap](#1-big-picture-foundations--chapter-roadmap)
2. [Section 11.1 — Factors Affecting Option Prices](#2-section-111--factors-affecting-option-prices)
3. [Section 11.2 — Assumptions and Notation](#3-section-112--assumptions-and-notation)
4. [Section 11.3 — Upper and Lower Bounds for Option Prices](#4-section-113--upper-and-lower-bounds-for-option-prices)
5. [Section 11.4 — Put–Call Parity](#5-section-114--putcall-parity)
6. [Section 11.5 — Calls on a Non-Dividend-Paying Stock](#6-section-115--calls-on-a-non-dividend-paying-stock)
7. [Section 11.6 — Puts on a Non-Dividend-Paying Stock](#7-section-116--puts-on-a-non-dividend-paying-stock)
8. [Section 11.7 — Effect of Dividends](#8-section-117--effect-of-dividends)
9. [Advanced Quantitative Extensions & Practitioner Theory](#9-advanced-quantitative-extensions--practitioner-theory)
10. [Complete Worked Solutions to All Practice Questions (11.1–11.26)](#10-complete-worked-solutions-to-all-practice-questions-1111126)
11. [Python Verification Toolkit](#11-python-verification-toolkit)
12. [Mastery Checklist & Self-Test Synthesis](#12-mastery-checklist--self-test-synthesis)

---

## 1. Big-Picture Foundations & Chapter Roadmap

### 1.1 The One Tool Used Everywhere: Portfolio Dominance
Every result in this chapter is an application of one principle.

**Dominance principle.** Let portfolios $X$ and $Y$ have no interim cash flows. If $X_T \ge Y_T$ in *every* state of the world, then absent arbitrage $X_0 \ge Y_0$. If $X_T = Y_T$ in every state, then $X_0 = Y_0$.

*Proof.* Suppose $X_0 < Y_0$. Buy $X$, short $Y$, and pocket $Y_0 - X_0 > 0$ today. At $T$ the position is worth $X_T - Y_T \ge 0$. You were paid to take a position that can never lose money, which is an arbitrage. The equality case follows by applying the argument in both directions. $\blacksquare$

No probabilities, no volatility and no risk preferences appear. That is why the results are called **model-free**.

### 1.2 Three Layers of Option Theory
| Layer | Assumptions | What you get | Where in Hull |
|---|---|---|---|
| **1. Model-free** | No arbitrage, $r > 0$, frictionless trading | Bounds, parity, early-exercise rules | **Chapter 11** |
| **2. Discrete model** | Stock follows a binomial tree | Prices, deltas, American exercise by backward induction | Chapters 13, 21 |
| **3. Continuous model** | Geometric Brownian motion | Black–Scholes–Merton (BSM) formulas | Chapter 15 |

### 1.3 The Chapter on One Page
| Result | No dividends | Dividends with present value $D$ |
|---|---|---|
| Call upper bound | $c \le S_0,\; C \le S_0$ | Same (for the European call, also $c \le S_0 - D$) |
| Put upper bound | $p \le Ke^{-rT},\; P \le K$ | Same |
| European call lower bound | $\max(S_0 - Ke^{-rT}, 0)$ | $\max(S_0 - D - Ke^{-rT}, 0)$ |
| European put lower bound | $\max(Ke^{-rT} - S_0, 0)$ | $\max(D + Ke^{-rT} - S_0, 0)$ |
| European parity | $c + Ke^{-rT} = p + S_0$ | $c + D + Ke^{-rT} = p + S_0$ |
| American bounds | $S_0 - K \le C - P \le S_0 - Ke^{-rT}$ | $S_0 - D - K \le C - P \le S_0 - Ke^{-rT}$ |
| Early exercise of call | Never optimal | Possible only just before an ex-dividend date |
| Early exercise of put | Optimal when sufficiently deep in the money | Possible, but dividends discourage it |

---

## 2. Section 11.1 — Factors Affecting Option Prices

Six factors drive a stock option's price:
1. The current stock price, $S_0$
2. The strike price, $K$
3. The time to expiration, $T$
4. The volatility of the stock price, $\sigma$
5. The risk-free interest rate, $r$
6. The dividends expected to be paid

The analysis is **ceteris paribus**: move one factor and hold the other five fixed.

### 2.1 Table 11.1 — Effect of Increasing One Variable

| Variable increased | European call $c$ | European put $p$ | American call $C$ | American put $P$ |
|---|:---:|:---:|:---:|:---:|
| Current stock price $S_0$ | $+$ | $-$ | $+$ | $-$ |
| Strike price $K$ | $-$ | $+$ | $-$ | $+$ |
| Time to expiration $T$ | **?** | **?** | $+$ | $+$ |
| Volatility $\sigma$ | $+$ | $+$ | $+$ | $+$ |
| Risk-free rate $r$ | $+$ | $-$ | $+$ | $-$ |
| Amount of future dividends | $-$ | $+$ | $-$ | $+$ |

*Key: $+$ means the price rises or stays the same; $-$ means it falls or stays the same; **?** means the direction is uncertain.*

### 2.2 The Base Case for Figures 11.1 and 11.2
Hull's figures use $S_0 = 50$, $K = 50$, $r = 5\%$, $\sigma = 30\%$, $T = 1$ year and no dividends, giving **$c = 7.116$** and **$p = 4.677$**. The points on the curves can be tabulated with the BSM formula (a preview of Chapter 15):

**Figure 11.1 (a, b) — varying $S_0$:**

| $S_0$ | 0 | 20 | 30 | 40 | **50** | 60 | 70 | 80 | 100 |
|---|---|---|---|---|---|---|---|---|---|
| $c$ | 0.000 | 0.005 | 0.303 | 2.277 | **7.116** | 14.440 | 23.240 | 32.748 | 52.483 |
| $p$ | 47.561 | 27.567 | 17.865 | 9.838 | **4.677** | 2.002 | 0.802 | 0.309 | 0.044 |

**Figure 11.1 (c, d) — varying $K$:**

| $K$ | 20 | 30 | 40 | **50** | 60 | 70 | 80 | 100 |
|---|---|---|---|---|---|---|---|---|
| $c$ | 30.977 | 21.598 | 13.231 | **7.116** | 3.452 | 1.559 | 0.673 | 0.117 |
| $p$ | 0.002 | 0.134 | 1.280 | **4.677** | 10.526 | 18.145 | 26.772 | 45.240 |

**Figure 11.1 (e, f) — varying $T$:**

| $T$ (years) | 0.1 | 0.4 | 0.8 | **1.0** | 1.2 | 1.6 |
|---|---|---|---|---|---|---|
| $c$ | 2.014 | 4.257 | 6.270 | **7.116** | 7.896 | 9.315 |
| $p$ | 1.765 | 3.267 | 4.309 | **4.677** | 4.984 | 5.471 |

**Figure 11.2 (a, b) — varying $\sigma$:**

| $\sigma$ | 0% | 10% | 20% | **30%** | 40% | 50% |
|---|---|---|---|---|---|---|
| $c$ | 2.439 | 3.402 | 5.225 | **7.116** | 9.011 | 10.896 |
| $p$ | 0.000 | 0.964 | 2.787 | **4.677** | 6.573 | 8.458 |

**Figure 11.2 (c, d) — varying $r$:**

| $r$ | 0% | 2% | 4% | **5%** | 6% | 8% |
|---|---|---|---|---|---|---|
| $c$ | 5.962 | 6.411 | 6.877 | **7.116** | 7.359 | 7.856 |
| $p$ | 5.962 | 5.421 | 4.916 | **4.677** | 4.447 | 4.011 |

Three features to notice:
- At $\sigma = 0$ the call is worth $50 - 50e^{-0.05} = 2.439$, exactly its **model-free lower bound** (Section 4). Volatility adds value on top of the bound.
- At $S_0 = 0$ the put is worth $50e^{-0.05} = 47.561$, exactly its **upper bound** $Ke^{-rT}$.
- At $r = 0$ and $S_0 = K$, $c = p$. This is parity: $c - p = S_0 - Ke^{-rT} = 0$.

### 2.3 Stock Price and Strike Price
A call pays $\max(S_T - K, 0)$: it gains from a higher $S_0$ and loses from a higher $K$. A put pays $\max(K - S_T, 0)$ and does the reverse.

### 2.4 Time to Expiration — The Most Subtle Row

**American options: always non-decreasing in $T$.** The owner of the long-life option has every exercise opportunity open to the owner of the short-life option, *and more*. So $C(T_2) \ge C(T_1)$ and $P(T_2) \ge P(T_1)$ for $T_2 > T_1$.

**European options: ambiguous.** The holder cannot use the earlier dates, so the nesting argument fails. There are two distinct mechanisms:

1. **European call with a large dividend.** Compare a 1-month and a 2-month call when a very large dividend is due in 6 weeks. The dividend cuts the stock price before the 2-month option expires, but not before the 1-month option expires. The **short-life call can be worth more**. (Hull's footnote 1: when the life of the option changes, the dividends and their timing are held fixed.)
2. **European put deep in the money, even with no dividend.** The payoff is close to a certain receipt of $K$ at $T$. Waiting longer only discounts it more. With $S_0 = 20$ and the other base-case inputs:

| $T$ (years) | 0.25 | 0.5 | 1 | 2 | 5 |
|---|---|---|---|---|---|
| European $p$ ($S_0 = 20, K = 50$) | 29.379 | 28.766 | 27.567 | 25.372 | 20.465 |
| Intrinsic value $K - S_0$ | 30 | 30 | 30 | 30 | 30 |

The price **falls** as $T$ rises, and is **below intrinsic value** throughout. An American put with the same terms would be exercised immediately for 30.

> **Sharper statement.** With **no dividends and $r \ge 0$**, the European call *is* non-decreasing in $T$, because $c = C$ (Section 6). The "?" in the European call column is therefore entirely a dividend effect. The "?" for the European put is an interest-rate effect that survives with zero dividends.

### 2.5 Volatility
Volatility measures uncertainty about future stock price movements (formally defined in Chapter 15). For a stockholder, good and bad extremes tend to offset each other. An option holder has **limited downside** (the premium) and keeps the favorable tail, so both $c$ and $p$ rise with $\sigma$. The mathematical reason is convexity: spreading out $S_T$ around the same mean raises the expected value of a convex payoff (Jensen's inequality).

Parity adds a strong check: since $c - p = S_0 - Ke^{-rT}$ contains no $\sigma$, a volatility change must move $c$ and $p$ **by the same amount**. From the table, moving $\sigma$ from 30% to 40% adds about 1.895 to each.

### 2.6 Risk-Free Interest Rate
Two effects occur when $r$ rises:
1. The expected return that investors require from the stock tends to increase.
2. The present value of any future cash flow to the option holder falls.

The combined effect raises calls and lowers puts. Intuition: a call *defers payment* of $K$ (good when $r$ is high), while a put *defers receipt* of $K$ (bad when $r$ is high).

> **Ceteris paribus warning (Hull, pp. 250–251).** The table holds $S_0$ fixed. In practice, stock prices tend to **fall** when interest rates rise. The combined effect of a rate rise and the accompanying stock price fall can be to *decrease* a call and *increase* a put.

### 2.7 Future Dividends
A dividend lowers the stock price on the ex-dividend date. Exchange-traded options are generally not adjusted for ordinary cash dividends, so a dividend with an ex-date **during the option's life** hurts calls and helps puts.

---

## 3. Section 11.2 — Assumptions and Notation

### 3.1 Market Assumptions
For at least some participants, such as large investment banks:
1. There are no transaction costs.
2. All trading profits (net of trading losses) are subject to the same tax rate.
3. Borrowing and lending are possible at the risk-free interest rate.

These participants are assumed to act on arbitrage opportunities as they arise, so such opportunities disappear quickly and we may assume there are none.

**Implicit assumption:** short sales are possible with full use of the proceeds and no borrow fee. Section 9.4 shows what breaks when this fails.

### 3.2 Notation
| Symbol | Meaning |
|---|---|
| $S_0$ | Current stock price |
| $K$ | Strike price |
| $T$ | Time to expiration |
| $S_T$ | Stock price on the expiration date |
| $r$ | Continuously compounded risk-free rate for an investment maturing at $T$ |
| $C$ / $P$ | Value of an **American** call / put on one share |
| $c$ / $p$ | Value of a **European** call / put on one share |
| $D$ | Present value of dividends during the option's life (Section 11.7) |

**Memory aid:** capital letters are American, because the American option is worth at least as much: $C \ge c$ and $P \ge p$.

### 3.3 Nominal vs. Real Rate, and Negative Rates
- $r$ is the **nominal** rate. With a 3% nominal rate and 2% inflation, the real rate is about 1%, but the option formulas use 3%.
- The chapter assumes $r > 0$. The justification is that nobody would buy a bond with a zero or negative yield if uninvested cash could be held at no cost (footnote 3).
- In practice, rates have been negative in currencies such as the euro, Swiss franc and Japanese yen. Question 11.21 works through the consequences.

---

## 4. Section 11.3 — Upper and Lower Bounds for Option Prices

### 4.1 Upper Bounds

**Calls — equation (11.1):**
$$c \le S_0 \qquad \text{and} \qquad C \le S_0$$

*Proof.* Suppose $C > S_0$. Buy the stock and sell the call, for an inflow of $C - S_0 > 0$.
- If the call is exercised at any time, deliver the share and receive $K > 0$.
- If it is never exercised, keep a share worth at least 0.

There is no outflow in any state, so this is an arbitrage. The European case is identical. $\blacksquare$

**American put — equation (11.2):**
$$P \le K$$

*Proof.* Suppose $P > K$. Sell the put and hold the cash. If exercised at any time $\tau$, pay $K$ and receive a share worth $S_\tau \ge 0$. Since the cash is at least $P > K$, a profit remains. If never exercised, keep everything. $\blacksquare$

**European put — equation (11.3):**
$$p \le Ke^{-rT}$$

*Proof.* Suppose $p > Ke^{-rT}$. Write the put and invest $p$ at $r$. At $T$ the investment is worth $pe^{rT} > K$, and the most the option can cost is $K$. $\blacksquare$

**Why the two put bounds differ:** the American holder can demand $K$ *today*; the European holder must wait until $T$, so the maximum payoff is discounted.

### 4.2 Lower Bound for European Calls (No Dividends)

$$\boxed{\,c \ge \max(S_0 - Ke^{-rT},\, 0)\,} \tag{11.4}$$

**Numerical example.** $S_0 = 20$, $K = 18$, $r = 10\%$, $T = 1$:
$$S_0 - Ke^{-rT} = 20 - 18e^{-0.1} = 3.71$$
Suppose the call trades at $\$3.00 < \$3.71$.

| Step | Action | Cash flow |
|---|---|---|
| $t = 0$ | Short the stock | $+20.00$ |
| $t = 0$ | Buy the call | $-3.00$ |
| $t = 0$ | Invest $17.00$ at 10% for 1 year | $-17.00$ |
| $T$ | Investment matures: $17e^{0.1}$ | $+18.79$ |
| $T$, if $S_T > 18$ | Exercise the call for 18, close the short | $-18.00$, profit **0.79** |
| $T$, if $S_T < 18$ | Buy stock at $S_T$, close the short | $-S_T$, profit **$18.79 - S_T > 0.79$** |

If $S_T = 17$, the profit is $18.79 - 17.00 = \$1.79$. The minimum profit is $\$0.79$, which is the $\$0.71$ mispricing compounded for a year.

**Formal proof.**
- **Portfolio A:** one European call + a zero-coupon bond paying $K$ at $T$.
- **Portfolio B:** one share.

| At time $T$ | $S_T > K$ | $S_T \le K$ |
|---|---|---|
| Call | $S_T - K$ | $0$ |
| Bond | $K$ | $K$ |
| **Portfolio A** | $S_T$ | $K$ |
| **Portfolio B** | $S_T$ | $S_T$ |

Portfolio A is worth $\max(S_T, K) \ge S_T$. By dominance, $c + Ke^{-rT} \ge S_0$. An option can never be worth less than zero, so $c \ge 0$ as well. $\blacksquare$

**Example 11.1.** $S_0 = 51$, $K = 50$, $T = 0.5$, $r = 12\%$:
$$51 - 50e^{-0.12 \times 0.5} = \mathbf{\$3.91}$$

### 4.3 Lower Bound for European Puts (No Dividends)

$$\boxed{\,p \ge \max(Ke^{-rT} - S_0,\, 0)\,} \tag{11.5}$$

**Numerical example.** $S_0 = 37$, $K = 40$, $r = 5\%$, $T = 0.5$:
$$40e^{-0.05 \times 0.5} - 37 = 2.01$$
Suppose the put trades at $\$1.00 < \$2.01$.

| Step | Action | Cash flow |
|---|---|---|
| $t = 0$ | Borrow $\$38$ for 6 months | $+38.00$ |
| $t = 0$ | Buy the put and the stock | $-1.00 - 37.00$ |
| $T$ | Repay the loan: $38e^{0.025}$ | $-38.96$ |
| $T$, if $S_T < 40$ | Exercise the put, sell stock for 40 | $+40.00$, profit **1.04** |
| $T$, if $S_T > 40$ | Discard the put, sell stock at $S_T$ | $+S_T$, profit **$S_T - 38.96 > 1.04$** |

If $S_T = 42$, the profit is $42.00 - 38.96 = \$3.04$.

**Formal proof.**
- **Portfolio C:** one European put + one share.
- **Portfolio D:** a zero-coupon bond paying $K$ at $T$.

| At time $T$ | $S_T > K$ | $S_T \le K$ |
|---|---|---|
| Put | $0$ | $K - S_T$ |
| Share | $S_T$ | $S_T$ |
| **Portfolio C** | $S_T$ | $K$ |
| **Portfolio D** | $K$ | $K$ |

Portfolio C is worth $\max(S_T, K) \ge K$. By dominance, $p + S_0 \ge Ke^{-rT}$, and $p \ge 0$. $\blacksquare$

**Example 11.2.** $S_0 = 38$, $K = 40$, $T = 0.25$, $r = 10\%$:
$$40e^{-0.1 \times 0.25} - 38 = \mathbf{\$1.01}$$

### 4.4 A Useful Reading of the Bounds
Write the forward price as $F_0 = S_0e^{rT}$. Then
$$c \ge e^{-rT}\max(F_0 - K, 0), \qquad p \ge e^{-rT}\max(K - F_0, 0)$$
The lower bound is the option's value **if the forward price were realized for certain**. The excess over the bound is pure optionality. This is why the $\sigma = 0$ column in Section 2.2 sits exactly on the bound.

> **Common trap:** the lower bound for a European call uses $Ke^{-rT}$, *not* $K$. A European put bound also uses $Ke^{-rT}$, which makes it **weaker** than intrinsic value $K - S_0$. A European put trading below intrinsic value is not an arbitrage.

---

## 5. Section 11.4 — Put–Call Parity

### 5.1 The Result and Its Proof

$$\boxed{\,c + Ke^{-rT} = p + S_0\,} \tag{11.6}$$

It holds for **European** options with the **same strike and maturity** on a non-dividend-paying stock.

**Table 11.2 — the two portfolios at time $T$:**

| | | $S_T > K$ | $S_T < K$ |
|---|---|---|---|
| **Portfolio A** | Call option | $S_T - K$ | $0$ |
| | Zero-coupon bond | $K$ | $K$ |
| | **Total** | $S_T$ | $K$ |
| **Portfolio C** | Put option | $0$ | $K - S_T$ |
| | Share | $S_T$ | $S_T$ |
| | **Total** | $S_T$ | $K$ |

*Proof.* Both portfolios are worth $\max(S_T, K)$ at $T$. European options cannot be exercised before $T$, and the stock pays nothing in between, so there are no interim cash flows. Equal payoffs in all states imply equal values today. $\blacksquare$

**Four synthetic positions** come from rearranging parity:

| Want | Build it with |
|---|---|
| Synthetic call | $c = p + S_0 - Ke^{-rT}$: long put, long stock, borrow $PV(K)$ |
| Synthetic put | $p = c - S_0 + Ke^{-rT}$: long call, short stock, lend $PV(K)$ |
| Synthetic stock | $S_0 = c - p + Ke^{-rT}$: long call, short put, lend $PV(K)$ |
| Synthetic bond | $Ke^{-rT} = p + S_0 - c$: long put, long stock, short call |

Also, $c - p = S_0 - Ke^{-rT}$ is the value of a **forward contract** with delivery price $K$ (Chapter 5). A long call plus a short put *is* a forward.

### 5.2 Arbitrage When Parity Fails (Table 11.3)
Data: $S_0 = 31$, $K = 30$, $r = 10\%$, $T = 0.25$, $c = 3$. Then
$$c + Ke^{-rT} = 3 + 30e^{-0.025} = 32.26$$
so the fair put price is $32.26 - 31 = \$1.26$.

**Case 1: $p = \$2.25$.** Portfolio C costs $2.25 + 31 = 33.25 > 32.26$. Portfolio C is overpriced: **buy A, short C**.

**Case 2: $p = \$1.00$.** Portfolio C costs $1 + 31 = 32.00 < 32.26$. Portfolio A is overpriced: **short A, buy C**.

| | **Case 1: put at $\$2.25$** | **Case 2: put at $\$1.00$** |
|---|---|---|
| **Now** | Buy call: $-3.00$ | Short call: $+3.00$ |
| | Short put: $+2.25$ | Buy put: $-1.00$ |
| | Short stock: $+31.00$ | Buy stock: $-31.00$ |
| | Invest $\$30.25$ for 3 months | Borrow $\$29.00$ for 3 months |
| **In 3 months** | Receive $30.25e^{0.025} = 31.02$ | Repay $29e^{0.025} = 29.73$ |
| **If $S_T > 30$** | Exercise call, buy stock for 30 | Call exercised against you, sell stock for 30 |
| **If $S_T < 30$** | Put exercised against you, buy stock for 30 | Exercise put, sell stock for 30 |
| **Net profit** | $31.02 - 30.00 = \mathbf{\$1.02}$ | $30.00 - 29.73 = \mathbf{\$0.27}$ |

*Check:* in Case 1 the mispricing is $33.25 - 32.26 = 0.99$ today, and $0.99e^{0.025} \approx 1.02$. In Case 2 it is $0.26$ today, and $0.26e^{0.025} \approx 0.27$.

**Desk terminology:** Case 2 (long stock, long put, short call) is a **conversion**. Case 1 (short stock, short put, long call) is a **reverse conversion** or **reversal**.

### 5.3 American Options: Parity Becomes a Band

$$\boxed{\,S_0 - K \le C - P \le S_0 - Ke^{-rT}\,} \tag{11.7}$$

**Proof of the upper bound, $C - P \le S_0 - Ke^{-rT}$.** With no dividends $C = c$ (Section 6). An American put is worth at least its European counterpart, so $P \ge p$. Therefore
$$C - P \le c - p = S_0 - Ke^{-rT}$$

**Proof of the lower bound, $S_0 - K \le C - P$.** Compare:
- **Portfolio I:** one European call + cash $K$ invested at $r$.
- **Portfolio J:** one American put + one share.

*If the put is not exercised early,* then at $T$:
$$\text{J} = \max(S_T, K), \qquad \text{I} = \max(S_T - K, 0) + Ke^{rT} = \max(S_T, K) + K(e^{rT} - 1) \ge \text{J}$$

*If the put is exercised early at time $\tau < T$,* the share is delivered for $K$, so $\text{J} = K$ at $\tau$. Portfolio I is then worth at least $Ke^{r\tau} \ge K$.

Portfolio I is worth at least as much as J **whatever the put holder does**, so $c + K \ge P + S_0$. Since $C = c$, this gives $C - P \ge S_0 - K$. $\blacksquare$

**Example 11.3.** American call $C = 1.50$, $K = 20$, $T = 5$ months, $S_0 = 19$, $r = 10\%$:
$$19 - 20 \le C - P \le 19 - 20e^{-0.1 \times 5/12} \implies -1 \le C - P \le -0.18$$
So $0.18 \le P - C \le 1.00$, and with $C = 1.50$:
$$\mathbf{\$1.68 \le P \le \$2.50}$$

**Width of the band:** $K(1 - e^{-rT})$, the interest on the strike over the option's life. The band collapses to exact parity as $r \to 0$ or $T \to 0$, which confirms that early exercise of the put is purely about interest on $K$.

### 5.4 Business Snapshot 11.1 — Put–Call Parity and Capital Structure
Black, Scholes and Merton showed in the early 1970s that options characterize a company's capital structure. Financial institutions now use this analysis widely to assess credit risk.

**Setup:** a company has assets worth $A_0$ today, financed by equity and zero-coupon bonds that require a payment of $K$ in five years. It pays no dividends.

| In five years | $A_T > K$ | $A_T \le K$ |
|---|---|---|
| Equity holders | Repay the debt, keep $A_T - K$ | Declare bankruptcy, get $0$ |
| Bond holders | Get $K$ | Own the company, get $A_T$ |

- **Equity** $= \max(A_T - K, 0)$: a five-year European **call** on the assets with strike $K$. Value today: $c$.
- **Debt** $= \min(A_T, K) = K - \max(K - A_T, 0)$: a risk-free bond **minus a put** on the assets. Value today: $PV(K) - p$.

Assets must equal the claims that finance them:
$$A_0 = c + [PV(K) - p] \implies c + PV(K) = p + A_0$$
This is exactly put–call parity on the firm's assets.

**Interpretation:** bond holders have effectively *sold the equity holders a put*. Limited liability is that put. The credit spread on corporate debt is the premium for it. Section 9.5 turns this into numbers.

---

## 6. Section 11.5 — Calls on a Non-Dividend-Paying Stock

### 6.1 Theorem: Never Exercise Early

**Theorem.** If the stock pays no dividends before $T$ and $r > 0$, it is never optimal to exercise an American call before expiration. Hence $C = c$.

*Proof.* At any time with $T > 0$ remaining and $S_0 > K$:
$$C \;\ge\; c \;\ge\; S_0 - Ke^{-rT} \;>\; S_0 - K$$
1. $C \ge c$: the American holder has every opportunity the European holder has.
2. $c \ge S_0 - Ke^{-rT}$: equation (11.4).
3. $Ke^{-rT} < K$ because $r > 0$ and $T > 0$.

If exercise were optimal, $C$ would equal intrinsic value $S_0 - K$. It is strictly greater, so exercise is never optimal. Since the early-exercise right is never used, it has no value and $C = c$. $\blacksquare$

### 6.2 Hull's Example and the "But the Stock Is Overpriced" Objection
Take $S_0 = 70$, $K = 40$, one month to expiration. The option is deep in the money, with intrinsic value $\$30$.

- **If you want to hold the stock for more than a month:** keep the option and exercise at the end of the month. You pay the $\$40$ later and earn a month's interest on it, sacrifice no dividend income, and retain the chance (however remote) that the stock falls below $\$40$. At an illustrative 5% rate the interest alone is worth $40(1 - e^{-0.05/12}) \approx \$0.17$ per share.
- **If you think the stock is overpriced:** **sell the option**, do not exercise it. Another investor who wants the stock will pay more than $\$30$. Such investors must exist, or the price would not be $\$70$.
- **Alternative (footnote 4):** keep the option and short the stock, which locks in a better profit than $\$30$.

### 6.3 Economic Decomposition: What Exercise Throws Away
From parity, $c = p + S_0 - Ke^{-rT}$. Add and subtract $K$:
$$\underbrace{c - (S_0 - K)}_{\text{value lost by exercising}} \;=\; \underbrace{p}_{\text{insurance value}} \;+\; \underbrace{K(1 - e^{-rT})}_{\text{interest on the strike}}$$

1. **Insurance:** holding the call instead of the stock protects against $S_T < K$. Exercise destroys that protection. This reason survives even when $r = 0$.
2. **Time value of money:** paying $K$ later is better than paying it now.

Both terms are non-negative, so exercise never wins. With a dividend, a third term $-D$ appears (Section 8.2), and that is the only thing that can tip the balance.

### 6.4 Bounds and Shape (Figures 11.3 and 11.4)
With no dividends, for both $c$ and $C$:
$$\max(S_0 - Ke^{-rT}, 0) \le c = C \le S_0$$

```
Call price
  |            /  upper bound: S0       .'
  |          /                        .'
  |        /                        .'   <- actual call price
  |      /                       . '  /     (convex, above the
  |    /                     . '    /        lower bound, tends to
  |  /                  . '       /          it as S0 grows)
  |/          . . ' '           /
  +-----------------------------+---------------------- S0
                             K e^{-rT}
                 lower bound: max(S0 - K e^{-rT}, 0)
```

- The curve is increasing and convex in $S_0$. It starts at 0 and approaches $S_0 - Ke^{-rT}$ for large $S_0$.
- It shifts **up and left** when $r$, $T$ or $\sigma$ increases (the arrows in Figure 11.4).
- The kink of the lower bound is at $Ke^{-rT}$, **not** at $K$.

**Shape in the strike.** As a function of $K$, the call price is decreasing, has slope between $-e^{-rT}$ and 0, and is convex. Questions 11.25–11.26 prove convexity, and Section 9.1 develops it.

---

## 7. Section 11.6 — Puts on a Non-Dividend-Paying Stock

### 7.1 Why Early Exercise Can Be Optimal
**Hull's extreme case:** $K = 10$ and $S_0 \approx 0$. Exercising now gives $\$10$. Waiting can never give more than $\$10$, because the stock price cannot be negative, and $\$10$ now beats $\$10$ later when $r > 0$. So exercise immediately.

More generally, **at any time during its life, the put should be exercised if it is sufficiently deep in the money**.

### 7.2 The Trade-Off: Interest vs. Insurance
Using parity for the European put, $p = c + Ke^{-rT} - S_0$, compare exercising with holding to expiry:
$$(K - S_0) - p \;=\; \underbrace{K(1 - e^{-rT})}_{\text{interest gained on } K} \;-\; \underbrace{c}_{\text{insurance given up}}$$

- Exercise beats *holding to maturity* when the interest on $K$ exceeds the value of the same-strike call.
- As $S_0 \to 0$, $c \to 0$ while the interest term stays fixed, so exercise must eventually win.
- This is a **necessary** condition for optimal exercise, not a sufficient one. The American holder can also wait and exercise at an intermediate date, which is worth more than committing to hold to $T$.

**Early exercise becomes more attractive as:** $S_0$ decreases, $r$ increases, $\sigma$ decreases.

### 7.3 Call vs. Put: The Asymmetry
| | American call (no dividends) | American put (no dividends) |
|---|---|---|
| Exercise means | **Pay** $K$ now | **Receive** $K$ now |
| Interest effect of exercising | Bad | **Good** |
| Insurance effect of exercising | Bad | Bad |
| Verdict | Both bad, so never exercise | Trade-off, so exercise if deep enough in the money |

### 7.4 Bounds (Figure 11.5)
$$\max(Ke^{-rT} - S_0, 0) \le p \le Ke^{-rT} \qquad\qquad \max(K - S_0, 0) \le P \le K$$

The American lower bound is stronger, because the American put can always be exercised immediately for $K - S_0$.

### 7.5 Price Curves (Figures 11.6 and 11.7): Points A, B and E

```
Put price
 K |\
   | \
   |  \                 American put: lies ON the line K - S0
Ke^-rT  \               for S0 <= A, then peels away smoothly
 E |*.   \
   |   '. \
   |     '.\ A   <- critical price S*: P = K - S0, slope = -1
   |       '\.
   |         \'.  B  <- European put CROSSES K - S0 here (B > A)
   |          \ '*.
   |           \   ' . .
   +------------\--------- ' ' ' ----------- S0
                 K
```

- **Point A (Figure 11.6):** the American put curve *merges into* the intrinsic value line $K - S_0$. Below A, exercise immediately. A is the critical price $S^*$.
- **Point B (Figure 11.7):** the European put price *equals* intrinsic value. Below B, $p < K - S_0$.
- **Point E (Figure 11.7):** at $S_0 = 0$ the European put is worth $Ke^{-rT}$.
- **B must be to the right of A**, because the European curve lies below the American curve.
- The American put curve shifts **up** when $r$ decreases, $\sigma$ increases or $T$ increases.

**Base-case numbers** ($K = 50$, $r = 5\%$, $\sigma = 30\%$, $T = 1$; American values from a 1,500-step binomial tree):

| $S_0$ | European $p$ | American $P$ | Intrinsic $K - S_0$ | Action |
|---|---|---|---|---|
| 25 | 22.620 | 25.000 | 25 | Exercise now |
| 30 | 17.865 | 20.000 | 20 | Exercise now |
| 34 | 14.353 | 16.000 | 16 | Exercise now |
| 36 | 12.737 | 14.048 | 14 | Hold |
| 40 | 9.838 | 10.662 | 10 | Hold |
| 45 | 6.892 | 7.353 | 5 | Hold |
| 50 | 4.677 | 4.935 | 0 | Hold |
| 60 | 2.002 | 2.083 | 0 | Hold |

Numerically, **A $\approx 34.56$** and **B $\approx 40.47$**.

### 7.6 Consequences
- An American put is worth more than its European counterpart when $r > 0$. Here $4.935 - 4.677 = 0.258$ at the money.
- A European put must *sometimes* be worth less than its intrinsic value, since the American put is sometimes exactly at intrinsic value and the European is worth less.

---

## 8. Section 11.7 — Effect of Dividends

Assume the dividends during the option's life are known. Let $D$ be their **present value**, with each dividend treated as occurring on its **ex-dividend date**.

### 8.1 Lower Bounds with Dividends

$$c \ge \max(S_0 - D - Ke^{-rT},\, 0) \tag{11.8}$$
$$p \ge \max(D + Ke^{-rT} - S_0,\, 0) \tag{11.9}$$

*Proof of (11.8).* Portfolio A: one European call + cash $D + Ke^{-rT}$. Portfolio B: one share. At $T$, reinvesting everything at $r$:
$$\text{A} = \max(S_T - K, 0) + K + De^{rT} = \max(S_T, K) + De^{rT}, \qquad \text{B} = S_T + De^{rT}$$
So A $\ge$ B in every state, and $c + D + Ke^{-rT} \ge S_0$. $\blacksquare$

*Proof of (11.9).* Portfolio C: one European put + one share. Portfolio D: cash $D + Ke^{-rT}$. At $T$:
$$\text{C} = \max(S_T, K) + De^{rT} \;\ge\; K + De^{rT} = \text{D}$$
So $p + S_0 \ge D + Ke^{-rT}$. $\blacksquare$

**Rule of thumb:** for European options, replace $S_0$ by $S_0 - D$ everywhere. The European holder never receives the dividends, so the relevant asset is the stock *stripped* of them.

### 8.2 Early Exercise of American Calls
**Result:** exercise can be optimal only **immediately before an ex-dividend date**, never at other times.

*Why not at other times.* Suppose you are considering exercise at $t$, and the next ex-dividend date is $t_1 > t$. Compare with waiting until just before $t_1$. No dividend is missed by waiting, the strike is paid later, and the insurance is retained. Waiting dominates. After the final dividend, the option is a call on a non-dividend-paying stock, so Section 6 applies.

**Condition at ex-date $t_i$** (next ex-date $t_{i+1}$, or $t_{i+1} = T$ for the last dividend). Exercising just before $t_i$ yields $S - K$. If the option is not exercised, the stock drops to $S - D_i$ and the option is worth at least $S - D_i - Ke^{-r(t_{i+1} - t_i)}$. So exercise **cannot** be optimal if
$$S - D_i - Ke^{-r(t_{i+1} - t_i)} \ge S - K \iff \boxed{\,D_i \le K\left[1 - e^{-r(t_{i+1} - t_i)}\right]\,}$$

Early exercise is therefore possible only when the dividend **exceeds the interest on the strike** until the next ex-date:
$$D_i > K\left[1 - e^{-r(t_{i+1} - t_i)}\right] \approx Kr(t_{i+1} - t_i)$$

> **Necessary, not sufficient.** A dividend larger than the interest means exercise is optimal only if the stock price is *also* high enough that the insurance given up is small. Section 9.3 gives the exact condition. Hull returns to this in Section 15.12.

**Practical pattern:** the *final* ex-dividend date is the most likely time for exercise, because the interval $T - t_n$ is often short, making the interest hurdle small.

### 8.3 American Puts and Dividends
Dividends *discourage* early exercise of puts: waiting for the stock to go ex-dividend raises the payoff. Exercising at $t$ shortly before ex-date $t_i$, rather than just after it, forgoes about $D_i$ and gains interest of only $K[e^{r(t_i - t)} - 1]$. A put should therefore not be exercised in a window just before an ex-date in which that interest is less than the dividend.

### 8.4 Put–Call Parity with Dividends
$$\boxed{\,c + D + Ke^{-rT} = p + S_0\,} \tag{11.10}$$

*Proof.* From Section 8.1, portfolios A and C are both worth $\max(S_T, K) + De^{rT}$ at $T$. $\blacksquare$

**American version:**
$$S_0 - D - K \le C - P \le S_0 - Ke^{-rT} \tag{11.11}$$

Dividends **lower the left side** but leave the right side unchanged. The full proof is in Question 11.18. The upper bound cannot be tightened to $S_0 - D - Ke^{-rT}$, because the American call holder can exercise before the ex-date and capture the dividend.

---

## 9. Advanced Quantitative Extensions & Practitioner Theory

*This section goes beyond Hull's chapter. Numerical results use BSM, a binomial tree or a numerical boundary solver, as noted.*

### 9.1 Model-Free No-Arbitrage Conditions Across Strikes & Maturities

A single option must respect its bounds. A whole **surface** of option prices must also be internally consistent. These are the tests a trading desk runs before fitting a volatility surface.

#### (a) Vertical monotonicity and the slope bound
For European calls with $K_1 < K_2$ and the same $T$:
$$0 \;\le\; c(K_1) - c(K_2) \;\le\; (K_2 - K_1)e^{-rT}$$
*Proof.* A bull call spread (long $K_1$, short $K_2$) pays between $0$ and $K_2 - K_1$. Discount those limits. $\blacksquare$

In derivative form, $-e^{-rT} \le \dfrac{\partial c}{\partial K} \le 0$. For puts, $0 \le \dfrac{\partial p}{\partial K} \le e^{-rT}$. For American options the cap is $K_2 - K_1$ without discounting, because the short leg may be exercised immediately.

#### (b) Strike convexity: a butterfly cannot have negative cost
For $K_1 < K_2 < K_3$ with $K_2 = \lambda K_1 + (1 - \lambda)K_3$:
$$c(K_2) \le \lambda c(K_1) + (1 - \lambda)c(K_3)$$
*Proof.* The function $K \mapsto \max(S_T - K, 0)$ is convex for every $S_T$, so the portfolio long $\lambda$ of $K_1$, long $(1 - \lambda)$ of $K_3$ and short one $K_2$ has a non-negative payoff. By dominance its cost is non-negative. $\blacksquare$

With equal spacing $h$ this is the butterfly:
$$c(K - h) - 2c(K) + c(K + h) \ge 0 \quad \text{for all } K, h \iff \frac{\partial^2 c}{\partial K^2} \ge 0$$
(the second form applies where $c$ is twice differentiable).

*American version.* Convexity in $K$ also holds. If the short $K_2$ option is exercised against you at time $\tau$, exercise both long options at $\tau$. Convexity of the payoff guarantees you are covered.

*Base-case check, strikes 40/50/60:* the call butterfly costs $13.231 - 2(7.116) + 3.452 = 2.452$. The put butterfly costs $1.280 - 2(4.677) + 10.526 = 2.452$. They are equal, as parity requires.

#### (c) Calendar conditions
- **American options:** $C$ and $P$ are non-decreasing in $T$, always.
- **European calls, no dividends, $r \ge 0$:** $c(K, T_2) \ge c(K, T_1)$. At $T_1$ the longer option is worth at least $S_{T_1} - Ke^{-r(T_2 - T_1)} \ge S_{T_1} - K$.
- **European puts:** same-strike monotonicity **fails** (Section 2.4). The correct comparison grows the strike at the risk-free rate:
$$p\left(Ke^{r(T_2 - T_1)},\, T_2\right) \ge p(K, T_1)$$
*Proof.* At $T_1$ the long-dated put is worth at least $Ke^{r(T_2 - T_1)}e^{-r(T_2 - T_1)} - S_{T_1} = K - S_{T_1}$, and at least 0. It covers the short put. $\blacksquare$

**Practitioner form:** with no dividends (or purely proportional ones), at fixed *forward moneyness* $K/F_0(T)$ the total implied variance $\sigma_{\text{imp}}^2 T$ must be non-decreasing in $T$.

#### (d) Breeden–Litzenberger: option prices reveal the risk-neutral density
Write the call as a discounted risk-neutral expectation with density $f$:
$$c(K) = e^{-rT}\int_K^\infty (s - K)f(s)\,ds$$
Differentiate twice with respect to $K$ (Leibniz rule):
$$\frac{\partial c}{\partial K} = -e^{-rT}\,\mathbb{Q}(S_T > K), \qquad \boxed{\,f(K) = e^{rT}\frac{\partial^2 c}{\partial K^2}\,}$$

**This closes the loop:** "butterflies cannot have negative cost" and "probabilities cannot be negative" are the *same statement*. A butterfly of width $h$, scaled by $1/h^2$, is an approximate Arrow–Debreu security paying 1 around $S_T = K$.

*Numerical check (base case, $h = 1$):*

| $K$ | Butterfly cost | $e^{rT} \times$ butterfly$/h^2$ | Exact lognormal density |
|---|---|---|---|
| 40 | 0.02367 | 0.02488 | 0.02490 |
| 50 | 0.02529 | 0.02658 | 0.02659 |
| 60 | 0.01770 | 0.01861 | 0.01861 |

*Practical warning:* second differences amplify noise. Real quotes with bid–ask spreads must be smoothed, usually through an arbitrage-free implied volatility curve, before differentiating.

---

### 9.2 The Exact Early-Exercise Boundary $S^*(t)$ & Smooth Pasting

#### (a) The free-boundary problem
For an American put there is a critical price $S^*(t)$ at each time. Exercise if $S \le S^*(t)$; hold if $S > S^*(t)$. Under BSM dynamics with dividend yield $q$, in the holding region:
$$\frac{\partial P}{\partial t} + (r - q)S\frac{\partial P}{\partial S} + \tfrac{1}{2}\sigma^2 S^2\frac{\partial^2 P}{\partial S^2} - rP = 0$$
The boundary is unknown and must be found with the price, using two conditions:

| Condition | Statement | Meaning |
|---|---|---|
| **Value matching** | $P(S^*(t), t) = K - S^*(t)$ | The price is continuous at exercise |
| **Smooth pasting** | $\dfrac{\partial P}{\partial S}(S^*(t), t) = -1$ | The slope is also continuous |

#### (b) Why the slope must be exactly $-1$
**Kink argument.** Consider the slope just to the right of $S^*$:
- *Slope less than $-1$:* then $P$ would drop below $K - S$ just above $S^*$, violating $P \ge K - S$. Impossible.
- *Slope greater than $-1$:* the value has a convex kink at $S^*$. Near a kink, diffusion moves the stock by order $\sqrt{dt}$, so waiting a moment gains an amount of order $\sqrt{dt}$ while the interest lost is only of order $dt$. Waiting is better, so $S^*$ was not optimal; it should be lower.

Only $-1$ remains.

**First-order-condition argument.** Let $P(S; b)$ be the value if the holder uses boundary $b$. Value matching says $P(b; b) = K - b$ for every $b$. Differentiate with respect to $b$:
$$\frac{\partial P}{\partial S}\bigg|_{S=b} + \frac{\partial P}{\partial b}\bigg|_{S=b} = -1$$
At the *optimal* boundary $\partial P/\partial b = 0$, which leaves $\partial P/\partial S = -1$.

**Contrast with Figure 11.7:** the European curve *crosses* the intrinsic line at point B at an angle. The American curve *glides* into it at A.

#### (c) A closed-form illustration: the perpetual put
With $T = \infty$, $q = 0$ and $\gamma = 2r/\sigma^2$, exercising at level $b$ gives
$$P(S; b) = (K - b)\left(\frac{b}{S}\right)^{\gamma}, \quad S \ge b$$
Maximizing over $b$:
$$S^*_\infty = \frac{\gamma}{1 + \gamma}K$$
The slope at $b$ is $-\gamma(K - b)/b$, which equals $-1$ exactly when $b = \gamma K/(1 + \gamma)$. Smooth pasting and optimality coincide. For the base case, $\gamma = 0.10/0.09 = 1.111$ and $S^*_\infty = \mathbf{26.32}$, a floor for the finite-maturity boundary.

#### (d) Behavior near expiration
In the exercise region $P = K - S$. Substituting this into the left side of the pricing equation gives $qS - rK$. Exercise is consistent with optimality only if this is non-positive, meaning interest earned on $K$ is at least the dividends forgone: $S \le rK/q$. Combined with $S \le K$:
$$\lim_{t \to T} S^*(t) = \min\left(K,\, \frac{r}{q}K\right)$$
- $q = 0$, $r > 0$: $S^*(t) \to K$.
- $q > r > 0$: $S^*(t) \to rK/q < K$. For $r = 3\%$, $q = 6\%$, $K = 50$, the limit is $25$.
- $r = 0$, $q \ge 0$: there is no interest to gain, and the put is never exercised early.

For the American *call* with yield $q > 0$, the mirror image is $S^*_c(t) \to \max(K, rK/q)$.

**Computed boundary (base case, $q = 0$), from numerically solving the integral equation below:**

| Time to expiry $\tau$ (years) | 0.0025 | 0.01 | 0.05 | 0.10 | 0.25 | 0.50 | 1.00 | $\infty$ |
|---|---|---|---|---|---|---|---|---|
| $S^*$ | 48.17 | 46.65 | 43.81 | 42.10 | 39.39 | 37.04 | 34.56 | 26.32 |

The boundary rises toward $K$ as expiry approaches, and rises *very steeply* at the end. For $q < r$ and small $\tau$, a standard asymptotic form is
$$S^* \approx K\left[1 - \sigma\sqrt{\tau \ln\left(\frac{\sigma^2}{8\pi (r - q)^2\tau}\right)}\,\right]$$
It gives 48.11 at $\tau = 0.0025$ and 46.66 at $\tau = 0.01$, close to the table, but is unreliable beyond a few weeks (it gives 41.0 at $\tau = 1$).

#### (e) Early-exercise premium representation ($q = 0$)
$$P = p + \int_0^T rK e^{-ru}\, N\big(-d_2(S_0, S^*_u, u)\big)\,du, \qquad d_2(S, B, u) = \frac{\ln(S/B) + (r - \sigma^2/2)u}{\sigma\sqrt{u}}$$
where $S^*_u$ is the critical price at calendar time $u$. **Interpretation:** the premium is the present value of interest on $K$, earned only at times when the stock is in the exercise region. Setting $S_0$ on the boundary turns this into the integral equation used for the table. At $S_0 = 50$ the integral gives $0.258$, matching the binomial value of $P - p$ in Section 7.6.

---

### 9.3 Exact Discrete-Dividend Early-Exercise Condition for American Calls

#### (a) The exact comparison at the final ex-date
Let $t_i$ be the **last** ex-dividend date, $\tau = T - t_i$, and $S = S_{t_i^-}$ the cum-dividend price an instant before.
- **Exercise:** $S - K$.
- **Hold:** the stock opens at $S - D_i$ and the option becomes a European call on a stock with no further dividends. By parity it is worth
$$c(S - D_i) = S - D_i - Ke^{-r\tau} + p(S - D_i)$$

Subtracting:
$$\text{Exercise} - \text{Hold} = \underbrace{D_i}_{\text{dividend captured}} - \underbrace{K(1 - e^{-r\tau})}_{\text{interest lost}} - \underbrace{p(S - D_i)}_{\text{insurance lost}}$$
$$\boxed{\,\text{Exercise} \iff D_i > K(1 - e^{-r\tau}) + p(S - D_i)\,}$$

#### (b) Two consequences
1. **Sufficient condition for never exercising at $t_i$:** since $p \ge 0$,
$$D_i \le K\left(1 - e^{-r(T - t_i)}\right) \implies \text{never exercise at } t_i$$
2. **Existence of a critical price:** $p(S - D_i)$ decreases toward 0 as $S \to \infty$. So if $D_i > K(1 - e^{-r\tau})$, there is a finite $S^*$ above which exercise is optimal, defined by
$$p(S^* - D_i) = D_i - K(1 - e^{-r\tau})$$

> **Use the right interval.** The form with $T - t_i$ is valid only for the **final** dividend. For an earlier dividend replace $T$ by the next ex-date $t_{i+1}$, as in Section 8.2. The interest hurdle is then smaller. Using $T$ for an early dividend overstates the hurdle and can wrongly rule out exercise.

#### (c) Worked numbers
$K = 100$, $r = 5\%$, $\sigma = 25\%$, $\tau = 0.25$. The interest hurdle is $100(1 - e^{-0.0125}) = \$1.242$.

| Dividend $D_i$ | Insurance budget $D_i - 1.242$ | Critical cum-dividend price $S^*$ |
|---|---|---|
| 1.00 | Negative | Never exercise |
| 1.50 | 0.258 | 123.46 |
| 2.00 | 0.758 | 116.62 |
| 3.00 | 1.758 | 111.17 |
| 5.00 | 3.758 | 106.45 |

For $D_i = 3$:

| Cum-dividend $S$ | Exercise: $S - 100$ | Hold: $c(S - 3)$ | Insurance $p(S - 3)$ | Decision |
|---|---|---|---|---|
| 105 | 5.00 | 6.79 | 3.547 | Hold |
| 115 | 15.00 | 14.32 | 1.080 | **Exercise** |
| 120 | 20.00 | 18.78 | 0.542 | **Exercise** |
| 130 | 30.00 | 28.36 | 0.115 | **Exercise** |

#### (d) The Roll–Geske–Whaley idea
With **one** known dividend, the American call has a closed form. The holder has a compound claim: at $t_i$, receive $S - K$ if $S > S^*$, otherwise keep a European call. Valuing this requires a *bivariate* normal distribution, because the outcome depends on the stock price at both $t_i$ and $T$. **Black's approximation** (Hull Section 15.12) is a simpler alternative: take the greater of the European calls maturing at $T$ and just before the final ex-date. That is a lower estimate, since it makes the holder commit to a date in advance.

*Practitioner angle:* some holders fail to exercise when they should. On the day before an ex-date, **dividend plays** aim to profit from short calls that are left unexercised. The same forgone value is a direct loss to the inattentive holder.

---

### 9.4 Short-Sale Constraints, Borrow Fees & the Breakdown of Put–Call Parity

#### (a) Which side of parity is fragile?
| Violation | Arbitrage trade | Needs a stock borrow? |
|---|---|:---:|
| $c - p > S_0 - Ke^{-rT}$ | Conversion: long stock, long put, short call | No |
| $c - p < S_0 - Ke^{-rT}$ | Reversal: **short stock**, short put, long call | **Yes** |

The upper side is enforced by anyone who can buy stock. The lower side relies on short selling. So when stock is hard to borrow, parity can appear to fail **in one direction only**: puts look expensive relative to calls.

#### (b) The no-arbitrage band with a borrow fee
Suppose short sellers pay a continuous fee $q_{\text{repo}}$ on the value of borrowed stock, and long holders cannot earn it by lending. Then
$$S_0e^{-q_{\text{repo}}T} - Ke^{-rT} \;\le\; c - p \;\le\; S_0 - Ke^{-rT}$$
If long holders *can* lend at the full fee, owning stock earns $q_{\text{repo}}$ just like a dividend yield, and the band collapses to its lower edge:
$$c + Ke^{-rT} = p + S_0e^{-q_{\text{repo}}T}$$

**Inverting for the market-implied borrow fee:**
$$q_{\text{implied}} = -\frac{1}{T}\ln\left(\frac{c - p + Ke^{-rT}}{S_0}\right)$$

*Example:* $S_0 = K = 100$, $T = 0.5$, $r = 4\%$, $\sigma = 60\%$, $q_{\text{repo}} = 20\%$.

| | $c$ | $p$ | $c - p$ |
|---|---|---|---|
| Easy to borrow ($q = 0$) | 17.642 | 15.661 | $+1.980$ |
| Hard to borrow ($q = 20\%$) | 12.342 | 19.878 | $-7.536$ |

A naive trader sees a $\$9.52$ "arbitrage". It equals $100(1 - e^{-0.10})$, precisely the cost of borrowing the stock for six months. Inverting the formula recovers $q_{\text{implied}} = 20\%$.

*Well-known illustration:* after the March 2000 Palm carve-out from 3Com, Palm shares were very hard to borrow and Palm options showed large apparent parity violations. The options market was signalling a lower price than the stock market, but the trade could not readily be put on.

#### (c) Early exercise of American calls with zero dividends
Section 6's theorem relies on owning the stock bringing no benefit before $T$. A lending fee breaks that. Per unit of time, a holder who exercises:
- gains the fee $q_{\text{repo}}S$ (by lending the stock, or by closing a short hedge that was paying the fee),
- loses interest $rK$ and the insurance value.

A necessary condition for exercise is therefore $q_{\text{repo}}S > rK$. With the parameters above:

| $S$ | European call | American call | Intrinsic | American holder |
|---|---|---|---|---|
| 100 | 12.342 | 13.344 | 0 | Hold |
| 150 | 43.856 | 50.331 | 50 | Hold |
| 200 | 84.792 | 100.000 | 100 | **Exercise** |
| 250 | 128.759 | 150.000 | 150 | **Exercise** |

**Lesson:** "never exercise a call early without dividends" really means "without any **carry benefit** to holding the stock". Dividends, lending fees and scarce voting rights are all carry benefits.

#### (d) Desk checklist before calling a parity violation an arbitrage
1. Are the options European? If American, use the band (11.7) or (11.11).
2. Are all dividends in the window included, on their ex-dates?
3. What is the borrow fee, and can the loan be **recalled**? A recall forces an early close-out.
4. Are quotes synchronous, and executable at bid and ask?
5. Is there pin risk at expiry ($S_T \approx K$), when assignment is uncertain?

---

### 9.5 Merton's Structural Model of Corporate Debt & Equity

*In this subsection only, $D$ denotes the **face value of debt**, not dividends. Hull's Snapshot 11.1 calls it $K$, and writes $A$ for the asset value written $V$ here.*

#### (a) Setup and decomposition
Firm value follows geometric Brownian motion with volatility $\sigma_V$. The firm has one zero-coupon bond with face value $D$ maturing at $T$, and pays no dividends. Then
$$E_T = \max(V_T - D, 0), \qquad B_T = \min(V_T, D) = D - \max(D - V_T, 0)$$
$$E_0 = c(V_0, D), \qquad B_0 = De^{-rT} - p(V_0, D), \qquad E_0 + B_0 = V_0$$

Explicitly, with $d_1 = \dfrac{\ln(V_0/D) + (r + \sigma_V^2/2)T}{\sigma_V\sqrt{T}}$ and $d_2 = d_1 - \sigma_V\sqrt{T}$:
$$E_0 = V_0N(d_1) - De^{-rT}N(d_2), \qquad B_0 = V_0N(-d_1) + De^{-rT}N(d_2)$$

#### (b) Deriving the credit spread
Define the yield $y$ on the debt by $B_0 = De^{-yT}$. The spread is $s = y - r$:
$$s = -\frac{1}{T}\ln\left(\frac{B_0}{De^{-rT}}\right)$$
Substituting for $B_0$:
$$\boxed{\,s = -\frac{1}{T}\ln\left[N(d_2) + \frac{V_0}{De^{-rT}}N(-d_1)\right]\,}$$
Equivalently, $s = -\frac{1}{T}\ln\left[1 - \dfrac{p}{De^{-rT}}\right]$: **the spread is the put premium, annualized.** It depends only on $T$, $\sigma_V$ and the quasi-leverage ratio $L = De^{-rT}/V_0$.

#### (c) Default probability, recovery and expected loss
- Risk-neutral default probability: $\mathbb{Q}(V_T < D) = N(-d_2)$
- Expected recovery rate given default: $R = \dfrac{V_0e^{rT}N(-d_1)}{D\,N(-d_2)}$
- The put is the discounted expected loss: $p = De^{-rT} \cdot N(-d_2) \cdot (1 - R)$

#### (d) Worked example
$V_0 = 100$, $D = 80$, $T = 5$, $r = 5\%$, so $De^{-rT} = 62.304$ and $L = 0.623$.

| Asset volatility $\sigma_V$ | 15% | **25%** | 35% |
|---|---|---|---|
| $d_1$ | 1.578 | **1.126** | 0.996 |
| $d_2$ | 1.243 | **0.567** | 0.213 |
| Equity $E_0$ | 38.63 | **42.47** | 47.62 |
| Put $p$ | 0.94 | **4.77** | 9.93 |
| Debt $B_0$ | 61.37 | **57.53** | 52.38 |
| Yield $y$ | 5.30% | **6.59%** | 8.47% |
| Credit spread | 30 bp | **159 bp** | 347 bp |
| Default probability $N(-d_2)$ | 10.7% | **28.5%** | 41.6% |
| Recovery $R$ | 85.9% | **73.2%** | 61.7% |

*Checks for $\sigma_V = 25\%$:* parity, $42.47 + 62.30 = 4.77 + 100 = 104.77$. Expected loss, $62.304 \times 0.2854 \times (1 - 0.7317) = 4.77$.

#### (e) What the model teaches
- **Asset substitution (agency problem):** raising $\sigma_V$ from 25% to 35% leaves $V_0$ unchanged but moves $\$5.15$ from bond holders to equity holders. Debt covenants exist to restrict this.
- **Debt overhang:** when the firm is near default, part of the value of a new positive-NPV project goes to bond holders, so equity holders may refuse to fund it.
- **Calibration:** $V_0$ and $\sigma_V$ are not observed. Practitioners solve two equations in two unknowns, $E_0 = c(V_0, D)$ and $\sigma_E E_0 = N(d_1)\sigma_V V_0$. In the central case, equity volatility is $51.2\%$ against asset volatility of $25\%$, which is the leverage effect.
- **Limitations:** default can occur only at $T$, there is one class of debt, and continuous paths imply that spreads vanish at very short maturities when $V_0 > D$, which markets contradict. First-passage and jump models address these.

---

## 10. Complete Worked Solutions to All Practice Questions (11.1–11.26)

*All numerical answers were checked in Python using unrounded values. Rates are continuously compounded unless stated otherwise.*

---

### Question 11.1
**Problem:** Lower bound for a 4-month call on a non-dividend-paying stock: $S_0 = 28$, $K = 25$, $r = 8\%$.

**Solution:**
$$S_0 - Ke^{-rT} = 28 - 25e^{-0.08 \times 4/12} = 28 - 24.342 = \mathbf{\$3.66}$$
The bound applies to both European and American calls. It exceeds the intrinsic value of $\$3$ by the interest on the strike.

---

### Question 11.2
**Problem:** Lower bound for a 1-month European put on a non-dividend-paying stock: $S_0 = 12$, $K = 15$, $r = 6\%$.

**Solution:**
$$Ke^{-rT} - S_0 = 15e^{-0.06 \times 1/12} - 12 = 14.925 - 12 = \mathbf{\$2.93}$$
This is *below* intrinsic value of $\$3$. For an American put the lower bound would be $\$3$.

---

### Question 11.3
**Problem:** Give two reasons why early exercise of an American call on a non-dividend-paying stock is not optimal. The first should involve the time value of money. The second should apply even if interest rates are zero.

**Solution:**
1. **Time value of money:** delaying exercise delays payment of the strike. The holder earns interest on $K$ for longer, and gives up nothing because the stock pays no dividends.
2. **Insurance value:** the call protects its holder if the stock falls below $K$ by expiration. After exercise the holder owns the stock and bears that loss. This holds even with $r = 0$.

The amounts are $K(1 - e^{-rT})$ and $p$ respectively (Section 6.3).

---

### Question 11.4
**Problem:** "The early exercise of an American put is a trade-off between the time value of money and the insurance value of a put." Explain.

**Solution:**
- **For exercising (time value of money):** the holder receives $K$ now and can invest it.
- **Against exercising (insurance value):** a put held with the stock guarantees a minimum price of $K$ *and* keeps the upside if the stock rises above $K$. Exercising gives that up.

Exercise is optimal when the first effect outweighs the second. That happens when the stock price is low enough that a recovery above $K$ is unlikely, so the insurance is worth little. Against the alternative of holding to maturity, exercise wins when $K(1 - e^{-rT}) > c$.

---

### Question 11.5
**Problem:** Why is an American call on a dividend-paying stock always worth at least its intrinsic value? Is the same true of a European call?

**Solution:**
**American call: yes.** It can be exercised at any time for $S_0 - K$. If it traded below that, an arbitrageur would buy it, exercise immediately and sell the stock for a riskless profit.

**European call: no.** It cannot be exercised before $T$, and the holder does not receive dividends paid in the meantime. The lower bound is only $S_0 - D - Ke^{-rT}$, which is less than $S_0 - K$ when $D > K(1 - e^{-rT})$.

*Example:* $S_0 = 60$, $K = 40$, $D = 5$ (present value), $r = 5\%$, $T = 0.5$, and volatility of 25% applied to $S_0 - D$. The BSM value is $c = \$16.07$, well below the intrinsic value of $\$20$.

(With no dividends and $r > 0$, a European call *is* always worth more than intrinsic value.)

---

### Question 11.6
**Problem:** Non-dividend-paying stock at $\$19$. A 3-month European call with $K = 20$ costs $\$1$. $r = 4\%$. Price the 3-month European put with $K = 20$.

**Solution:** By put–call parity:
$$p = c + Ke^{-rT} - S_0 = 1 + 20e^{-0.04 \times 0.25} - 19 = 1 + 19.801 - 19 = \mathbf{\$1.80}$$

---

### Question 11.7
**Problem:** Why can't the arguments leading to put–call parity for European options give a similar result for American options?

**Solution:**
The European argument needs the two portfolios to be worth the same **at one known date**, $T$, with nothing happening before. American options may be exercised at any time, so this fails:
- If the put in "put + stock" is exercised at $\tau < T$, that portfolio becomes $K$ in cash at $\tau$.
- The "call + bond" portfolio is then worth the call plus $Ke^{-r(T - \tau)}$, which is generally not $K$.

An arbitrageur who has *sold* an American option also does not control when it is exercised, so the offsetting positions may not stay matched. What survives is a pair of inequalities, equation (11.7).

---

### Question 11.8
**Problem:** Lower bound for a 6-month call on a non-dividend-paying stock: $S_0 = 80$, $K = 75$, $r = 10\%$.

**Solution:**
$$80 - 75e^{-0.1 \times 0.5} = 80 - 71.342 = \mathbf{\$8.66}$$

---

### Question 11.9
**Problem:** Lower bound for a 2-month European put on a non-dividend-paying stock: $S_0 = 58$, $K = 65$, $r = 5\%$.

**Solution:**
$$65e^{-0.05 \times 2/12} - 58 = 64.461 - 58 = \mathbf{\$6.46}$$

---

### Question 11.10
**Problem:** A 4-month European call on a dividend-paying stock sells for $\$5$. $S_0 = 64$, $K = 60$, a dividend of $\$0.80$ is expected in 1 month, and $r = 12\%$. What opportunities are there for an arbitrageur?

**Solution:**

**Step 1: check the bound.**
$$D = 0.80e^{-0.12 \times 1/12} = 0.792, \qquad Ke^{-rT} = 60e^{-0.12 \times 4/12} = 57.647$$
$$S_0 - D - Ke^{-rT} = 64 - 0.792 - 57.647 = \$5.56 > \$5$$
The call is **too cheap** by $\$0.56$.

**Step 2: the trade today.**
- Buy the call ($-5$) and short the stock ($+64$), for a net inflow of $\$59$.
- Invest $\$0.792$ for 1 month. It grows to $\$0.80$ and pays the dividend owed on the short position.
- Invest the remaining $\$58.208$ for 4 months. It grows to $58.208e^{0.04} = \$60.58$.

**Step 3: at expiration.**

| | $S_T > 60$ | $S_T \le 60$ |
|---|---|---|
| Investment | $+60.58$ | $+60.58$ |
| Close the short | Exercise the call: $-60$ | Buy in the market: $-S_T$ |
| **Profit** | $\mathbf{\$0.58}$ | $60.58 - S_T \ge \mathbf{\$0.58}$ |

The arbitrageur locks in **at least $\$0.56$ in present value terms** ($\$0.58$ at expiration), and more if the stock ends below $\$60$.

---

### Question 11.11
**Problem:** A 1-month European put on a non-dividend-paying stock sells for $\$2.50$. $S_0 = 47$, $K = 50$, $r = 6\%$. What opportunities are there for an arbitrageur?

**Solution:**

**Step 1: check the bound.**
$$50e^{-0.06 \times 1/12} - 47 = 49.751 - 47 = \$2.75 > \$2.50$$
The put is **too cheap** by $\$0.25$.

**Step 2: the trade.** Borrow $\$49.50$ for 1 month. Buy the put ($\$2.50$) and the stock ($\$47$).

**Step 3: at expiration.** Repay $49.50e^{0.005} = \$49.75$.
- If $S_T < 50$: exercise the put and sell the stock for $\$50$. Profit $= 50 - 49.75 = \mathbf{\$0.25}$.
- If $S_T \ge 50$: sell the stock at $S_T$. Profit $= S_T - 49.75 \ge \mathbf{\$0.25}$.

---

### Question 11.12
**Problem:** Give an intuitive explanation of why early exercise of an American put becomes more attractive as the risk-free rate increases and volatility decreases.

**Solution:**
Early exercise trades **interest on the strike** against **insurance**.
- **Higher $r$:** receiving $K$ now rather than later is worth more. The benefit of exercising rises.
- **Lower $\sigma$:** a large recovery in the stock is less likely, so the insurance is worth less. The cost of exercising falls.

Both changes push toward exercise and raise the critical price $S^*$.

---

### Question 11.13
**Problem:** A 6-month European call with $K = 30$ costs $\$2$. $S_0 = 29$. Dividends of $\$0.50$ are expected in 2 months and in 5 months. $r = 10\%$. Price the 6-month European put with $K = 30$.

**Solution:**
$$D = 0.5e^{-0.1 \times 2/12} + 0.5e^{-0.1 \times 5/12} = 0.4917 + 0.4796 = 0.9713$$
$$p = c + D + Ke^{-rT} - S_0 = 2 + 0.9713 + 30e^{-0.05} - 29 = 2 + 0.9713 + 28.5369 - 29 = \mathbf{\$2.51}$$

---

### Question 11.14
**Problem:** Explain the arbitrage opportunities in Problem 11.13 if the European put price is $\$3$.

**Solution:**
The put is overpriced by $3 - 2.508 = \$0.492$. So $p + S_0$ is too high relative to $c + D + Ke^{-rT}$: **sell the put, short the stock, buy the call**.

**Today:** $+3 + 29 - 2 = +\$30$.
- Set aside $\$0.9713$, invested to fund the two $\$0.50$ dividends owed on the short stock.
- Invest the remaining $\$29.0287$ for 6 months. It grows to $29.0287e^{0.05} = \$30.517$.

**In 6 months**, one share is bought for $\$30$ whatever happens:
- If $S_T > 30$: exercise the call and pay $\$30$.
- If $S_T < 30$: the put is exercised against you and you pay $\$30$.

Use the share to close the short. **Profit $= 30.517 - 30 = \$0.52$** at expiration, or $\mathbf{\$0.49}$ in present value terms.

---

### Question 11.15
**Problem:** An American call on a non-dividend-paying stock costs $\$4$. $S_0 = 31$, $K = 30$, 3 months to expiration, $r = 8\%$. Derive bounds for the American put with the same strike and expiration.

**Solution:** From equation (11.7):
$$31 - 30 \le 4 - P \le 31 - 30e^{-0.08 \times 0.25}$$
$$1.00 \le 4 - P \le 1.594$$
$$\mathbf{\$2.41 \le P \le \$3.00}$$

---

### Question 11.16
**Problem:** Explain carefully the arbitrage opportunities in Problem 11.15 if the American put price is greater than the calculated upper bound.

**Solution:**
Suppose $P > \$3.00$. **Sell the American put, short the stock, buy the American call.** The inflow is
$$P + 31 - 4 = P + 27 > \$30$$
Invest it at 8%.

**If the put is exercised against you at time $\tau$ (before or at expiration):** pay $\$30$ for the share and use it to close the short. Your invested cash is $(P + 27)e^{r\tau} > \$30$, so a profit remains, and you still own the call, which is worth at least zero.

**If the put is not exercised by expiration:**
- If $S_T > 30$: exercise the call, pay $\$30$ and close the short.
- If $S_T \le 30$: buy the share in the market for at most $\$30$ (or take delivery if the put is exercised at expiration) and close the short.

In every case you pay **at most $\$30$** and hold **more than $\$30$**.

*Example, $P = \$3.20$:* the inflow is $\$30.20$. Immediate exercise leaves $\$0.20$ plus a free call. If everything runs to expiration, the profit is at least $30.20e^{0.02} - 30 = \$0.81$.

**Why this is safe although you are short an American option:** you do not control the exercise date, but the cash covers $K$ *in full from day one*, so the timing does not matter. This is why the bound has $K$ rather than $Ke^{-rT}$.

---

### Question 11.17
**Problem:** Prove equation (11.7): $S_0 - K \le C - P \le S_0 - Ke^{-rT}$. (Hint for the first part: compare (a) a European call plus cash $K$ with (b) an American put plus one share.)

**Solution:**

**Part 1: $S_0 - K \le C - P$.** Invest the cash in (a) at $r$.

*Put not exercised early.* At $T$:
- (b) is worth $\max(S_T, K)$.
- (a) is worth $\max(S_T - K, 0) + Ke^{rT} = \max(S_T, K) - K + Ke^{rT}$.

Since $e^{rT} > 1$, (a) is worth more than (b).

*Put exercised early at $\tau$.* Portfolio (b) becomes worth $K$. Portfolio (a) is worth at least $Ke^{r\tau} \ge K$, since the call cannot have negative value.

So (a) is worth at least as much as (b) in all circumstances, which gives $c + K \ge P + S_0$. With no dividends $c = C$, so
$$C - P \ge S_0 - K$$

**Part 2: $C - P \le S_0 - Ke^{-rT}$.** European parity gives $c - p = S_0 - Ke^{-rT}$. With no dividends $C = c$, and always $P \ge p$. Hence
$$C - P \le c - p = S_0 - Ke^{-rT} \qquad \blacksquare$$

---

### Question 11.18
**Problem:** Prove equation (11.11): $S_0 - D - K \le C - P \le S_0 - Ke^{-rT}$. (Hint for the first part: compare (a) a European call plus cash $D + K$ with (b) an American put plus one share.)

**Solution:**

**Part 1: $S_0 - D - K \le C - P$.** Invest the cash in (a) at $r$.

*Put not exercised early.* At $T$, with dividends reinvested at $r$:
- (b) is worth $\max(S_T, K) + De^{rT}$.
- (a) is worth $\max(S_T - K, 0) + (D + K)e^{rT} = \max(S_T, K) + De^{rT} + K(e^{rT} - 1)$.

So (a) is worth more than (b).

*Put exercised early at $\tau$.* The share is delivered, so (b) is worth $K$ plus the accumulated value of dividends received up to $\tau$, which is **at most** $K + De^{r\tau}$. Portfolio (a) is worth **at least** $(D + K)e^{r\tau} \ge K + De^{r\tau}$.

So (a) is always worth at least as much as (b): $c + D + K \ge P + S_0$. Since $C \ge c$:
$$C - P \ge S_0 - D - K$$

**Part 2: $C - P \le S_0 - Ke^{-rT}$.** We can no longer use $C = c$, because the call may be exercised early. Compare:
- (c) an American call plus cash $Ke^{-rT}$ invested at $r$;
- (d) a European put plus one share, including any dividends received.

*Call exercised at $\tau < T$.* (c) is worth $S_\tau - K + Ke^{-r(T - \tau)} \le S_\tau$. (d) is worth at least $S_\tau$.

*Call held to $T$.* (c) is worth $\max(S_T, K)$. (d) is worth $\max(S_T, K)$ plus accumulated dividends.

So (d) is worth at least as much as (c) whatever the call holder does. Therefore $C + Ke^{-rT} \le p + S_0 \le P + S_0$, and
$$C - P \le S_0 - Ke^{-rT} \qquad \blacksquare$$

---

### Question 11.19
**Problem:** A 5-year employee call option on a non-dividend-paying stock can be exercised any time after the first year but **cannot be sold**. What is the likely impact on the early-exercise decision?

**Solution:**
The restriction makes early exercise **more likely**.

The proof in Section 6 shows that exercising is worse than *holding or selling*. An employee who needs cash, wants to diversify, or thinks the stock is overpriced cannot sell the option. The only way to turn it into cash is to exercise and sell the stock.

With an exchange-traded option, that investor would sell the option and capture its remaining time value. The employee has to forfeit that time value. For a risk-averse, undiversified employee who also usually cannot hedge by shorting the employer's stock, this can still be the best choice. Leaving the company may also force early exercise.

*Implication:* valuing employee stock options requires assumptions about exercise behavior, and typically gives a lower value than a comparable traded option (Hull Chapter 16).

---

### Question 11.20
**Problem:** Use DerivaGem to verify that Figures 11.1 and 11.2 are correct.

**Solution:**
**In DerivaGem:** choose Equity as the underlying type and Black–Scholes European as the option type. Enter $S_0 = 50$, $K = 50$, $r = 5\%$, $\sigma = 30\%$, $T = 1$ and no dividends. The prices should be **7.116** (call) and **4.677** (put). Then use the graph feature, with option price on the vertical axis and each variable in turn on the horizontal axis.

**Independent check:** DerivaGem was not run for this guide. The same points were computed from the BSM formula in Python. The full set is tabulated in Section 2.2, and the code is in Section 11. It reproduces Hull's 7.116 and 4.677, and these shapes:

| Panel | Variable | Call | Put |
|---|---|---|---|
| 11.1(a, b) | $S_0$ | Rises, convex | Falls, convex |
| 11.1(c, d) | $K$ | Falls, convex | Rises, convex |
| 11.1(e, f) | $T$ | Rises (2.014 to 9.315 for $T$ from 0.1 to 1.6) | Rises (1.765 to 5.471) |
| 11.2(a, b) | $\sigma$ | Rises from 2.439 at $\sigma = 0$ | Rises from 0 at $\sigma = 0$ |
| 11.2(c, d) | $r$ | Rises (5.962 to 7.856 for $r$ from 0 to 8%) | Falls (5.962 to 4.011) |

---

### Question 11.21
**Problem:** What is the impact of negative interest rates on (a) put–call parity for European options, (b) the result that American calls on non-dividend-paying stocks should never be exercised early, and (c) the result that American puts on non-dividend-paying stocks should sometimes be exercised early? Assume holding cash at zero interest is not possible.

**Solution:**

**(a) No impact.** The parity proof compares payoffs at $T$ and never uses the sign of $r$. The equation $c + Ke^{-rT} = p + S_0$ still holds, with $Ke^{-rT} > K$.

**(b) The result no longer holds.** The proof needed $Ke^{-rT} < K$. When $r < 0$, $Ke^{-rT} > K$, so the lower bound $S_0 - Ke^{-rT}$ is **below** intrinsic value. Paying the strike *early* is now an advantage, because cash held to pay it later shrinks. If the call is deep enough in the money that the insurance is worth little, early exercise is optimal.
*Example:* $S_0 = 100$, $K = 50$, $r = -2\%$, $\sigma = 20\%$, $T = 1$. The European call is worth $48.99$, and the American call is worth $50$ and is exercised immediately.

**(c) The result no longer holds: American puts should never be exercised early.** Now
$$P \ge p \ge Ke^{-rT} - S_0 > K - S_0$$
so the put is always worth more alive than exercised. Receiving $K$ early means holding cash that shrinks, and the insurance is lost as well.
*Example:* $S_0 = 20$, $K = 50$, same other inputs. The put is worth $31.01$ against intrinsic value of $30$.

**Summary:** negative rates *swap the roles* of the call and the put.

---

### Question 11.22
**Problem:** Calls were traded on exchanges before puts. During that period, how would you create a European put on a non-dividend-paying stock synthetically?

**Solution:** Rearrange parity:
$$p = c - S_0 + Ke^{-rT}$$
1. **Buy** a European call with the same strike and maturity.
2. **Short** one share.
3. **Invest** $Ke^{-rT}$ at the risk-free rate.

| At time $T$ | $S_T > K$ | $S_T \le K$ |
|---|---|---|
| Long call | $S_T - K$ | $0$ |
| Short stock | $-S_T$ | $-S_T$ |
| Investment | $+K$ | $+K$ |
| **Total** | $\mathbf{0}$ | $\mathbf{K - S_T}$ |

This is exactly $\max(K - S_T, 0)$. With no dividends, an American call also works, since $C = c$.

---

### Question 11.23
**Problem:** 12-month European call and put with $K = 120$ cost $\$20$ and $\$5$. $S_0 = 130$, no dividends. What is the implied risk-free rate?

**Solution:** By parity:
$$20 + 120e^{-r} = 5 + 130 \implies 120e^{-r} = 115$$
$$r = \ln\left(\frac{120}{115}\right) = 0.0426 = \mathbf{4.26\%} \text{ per annum (continuously compounded)}$$

*Practitioner note:* long put + long stock + short call is a synthetic zero-coupon bond costing $\$115$ and paying $\$120$. On index options this trade is called a **box** when built from two strikes, and it is used to extract the financing rate implied by option prices.

---

### Question 11.24
**Problem:** A European call and put both have $K = 20$, expire in 3 months and sell for $\$3$. $r = 10\%$, $S_0 = 19$, and a $\$1$ dividend is expected in 1 month. Identify the arbitrage opportunity.

**Solution:**

**Step 1: check parity.**
$$D = 1 \times e^{-0.1 \times 1/12} = 0.9917, \qquad Ke^{-rT} = 20e^{-0.025} = 19.5062$$
$$c + D + Ke^{-rT} = 3 + 0.9917 + 19.5062 = \$23.50, \qquad p + S_0 = 3 + 19 = \$22.00$$
The put and stock are **cheap** by $\$1.50$ (the fair put price is $\$4.50$).

**Step 2: the trade.** Buy the put ($-3$), buy the stock ($-19$), short the call ($+3$). Net cost $\$19$, all borrowed:
- $\$0.9917$ for 1 month, repaid with the $\$1$ dividend;
- $\$18.0083$ for 3 months, on which $18.0083e^{0.025} = \$18.46$ is due.

**Step 3: at expiration.** The stock is sold for $\$20$ in every case: through the put if $S_T < 20$, or to the call holder if $S_T > 20$.
$$\text{Profit} = 20 - 18.46 = \mathbf{\$1.54} \text{ at expiration} \quad (\$1.50 \text{ in present value terms})$$

---

### Question 11.25
**Problem:** $c_1, c_2, c_3$ are European call prices with strikes $K_1 < K_2 < K_3$, $K_3 - K_2 = K_2 - K_1$ and the same maturity. Show that $c_2 \le 0.5(c_1 + c_3)$.

**Solution:**
Form the portfolio in the hint: long one $K_1$ call, long one $K_3$ call, short two $K_2$ calls. Note that $K_1 + K_3 = 2K_2$.

| Range of $S_T$ | Long $K_1$ | Short $2 \times K_2$ | Long $K_3$ | **Total** |
|---|---|---|---|---|
| $S_T \le K_1$ | $0$ | $0$ | $0$ | $0$ |
| $K_1 < S_T \le K_2$ | $S_T - K_1$ | $0$ | $0$ | $S_T - K_1 > 0$ |
| $K_2 < S_T \le K_3$ | $S_T - K_1$ | $-2(S_T - K_2)$ | $0$ | $K_3 - S_T \ge 0$ |
| $S_T > K_3$ | $S_T - K_1$ | $-2(S_T - K_2)$ | $S_T - K_3$ | $0$ |

*(Row 3: $-S_T - K_1 + 2K_2 = K_3 - S_T$. Row 4: $2K_2 - K_1 - K_3 = 0$.)*

The payoff is never negative, so by no-arbitrage the cost cannot be negative:
$$c_1 + c_3 - 2c_2 \ge 0 \implies \boxed{\,c_2 \le 0.5(c_1 + c_3)\,} \qquad \blacksquare$$

*Check with base-case prices, strikes 40/50/60:* $0.5(13.231 + 3.452) = 8.342 \ge 7.116$. This portfolio is the **butterfly spread** of Chapter 12.

---

### Question 11.26
**Problem:** What is the result corresponding to Problem 11.25 for European put options?

**Solution:**
$$\boxed{\,p_2 \le 0.5(p_1 + p_3)\,}$$

**Proof 1 (parity).** For each strike, $p_i = c_i + K_ie^{-rT} - S_0$. Then
$$p_1 + p_3 - 2p_2 = (c_1 + c_3 - 2c_2) + (K_1 + K_3 - 2K_2)e^{-rT} = c_1 + c_3 - 2c_2 \ge 0$$
because $K_1 + K_3 = 2K_2$. The $S_0$ terms cancel, and so would any dividend terms.

**Proof 2 (direct).** Long one $K_1$ put, long one $K_3$ put and short two $K_2$ puts has the same tent-shaped payoff as in Question 11.25: 0 outside $[K_1, K_3]$, rising to $K_2 - K_1$ at $S_T = K_2$. A non-negative payoff requires a non-negative cost. $\blacksquare$

*Check:* $0.5(1.280 + 10.526) = 5.903 \ge 4.677$. A butterfly costs the **same** whether built from calls or puts.

---

## 11. Python Verification Toolkit

This standalone script (standard library only) reproduces the main numbers in this guide.

```python
from math import log, sqrt, exp, erfc

N = lambda x: 0.5 * erfc(-x / sqrt(2))

def bsm(S, K, r, sigma, T, q=0.0):
    """European call and put (Black-Scholes-Merton)."""
    d1 = (log(S / K) + (r - q + sigma**2 / 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    c = S * exp(-q * T) * N(d1) - K * exp(-r * T) * N(d2)
    return c, c - S * exp(-q * T) + K * exp(-r * T)

def american(S, K, r, sigma, T, q=0.0, kind="put", n=500):
    """American option on a CRR binomial tree."""
    dt = T / n
    u = exp(sigma * sqrt(dt))
    a = (exp((r - q) * dt) - 1 / u) / (u - 1 / u)
    disc, s = exp(-r * dt), (1 if kind == "call" else -1)
    v = [max(s * (S * u**(2 * j - n) - K), 0.0) for j in range(n + 1)]
    for i in range(n - 1, -1, -1):
        v = [max(disc * (a * v[j + 1] + (1 - a) * v[j]),
                 s * (S * u**(2 * j - i) - K)) for j in range(i + 1)]
    return v[0]

def pv_div(divs, r):
    """Present value of dividends given as [(time, amount), ...]."""
    return sum(d * exp(-r * t) for t, d in divs)

def call_lb(S, K, r, T, D=0.0): return max(S - D - K * exp(-r * T), 0.0)
def put_lb(S, K, r, T, D=0.0):  return max(D + K * exp(-r * T) - S, 0.0)
def parity_put(c, S, K, r, T, D=0.0): return c + D + K * exp(-r * T) - S

print("Base case      ", bsm(50, 50, 0.05, 0.30, 1))             # 7.116, 4.677
print("American put   ", american(50, 50, 0.05, 0.30, 1))        # about 4.93
print("Q11.1  call LB ", call_lb(28, 25, 0.08, 4 / 12))          # 3.66
print("Q11.2  put LB  ", put_lb(12, 15, 0.06, 1 / 12))           # 2.93
print("Q11.6  put     ", parity_put(1, 19, 20, 0.04, 0.25))      # 1.80
print("Q11.8  call LB ", call_lb(80, 75, 0.10, 0.5))             # 8.66
print("Q11.9  put LB  ", put_lb(58, 65, 0.05, 2 / 12))           # 6.46
print("Q11.10 call LB ", call_lb(64, 60, 0.12, 4 / 12, pv_div([(1 / 12, 0.8)], 0.12)))  # 5.56
print("Q11.11 put LB  ", put_lb(47, 50, 0.06, 1 / 12))           # 2.75
D13 = pv_div([(2 / 12, 0.5), (5 / 12, 0.5)], 0.10)
print("Q11.13 put     ", parity_put(2, 29, 30, 0.10, 0.5, D13))  # 2.51
print("Q11.15 P bounds", 4 - 31 + 30 * exp(-0.02), 4 - 31 + 30)  # 2.41, 3.00
print("Q11.23 rate    ", log(120 / 115))                         # 0.0426
D24 = pv_div([(1 / 12, 1.0)], 0.10)
print("Q11.24 fair put", parity_put(3, 19, 20, 0.10, 0.25, D24)) # 4.50
E, put = bsm(100, 80, 0.05, 0.25, 5)
print("Merton spread  ", -log((100 - E) / (80 * exp(-0.25))) / 5)  # 0.0159
```

---

## 12. Mastery Checklist & Self-Test Synthesis

Before moving to **Chapter 12 (Trading Strategies Involving Options)**, make sure you can do all of these without notes:

1. **Table 11.1:** Reproduce all 24 signs, and explain why the two "?" entries have *different* causes (dividends for the call, interest on the strike for the put).
2. **Bounds:** Prove each bound with a two-portfolio argument, and turn any violation into an explicit trade with cash flows at $t = 0$ and $T$.
3. **Parity:** Write down $c + D + Ke^{-rT} = p + S_0$, build all four synthetics, and say which side to buy when it fails.
4. **American bounds:** Prove $S_0 - K \le C - P \le S_0 - Ke^{-rT}$, and explain why the undiscounted $K$ appears on the left.
5. **Early exercise, calls:** Decompose the value lost by exercising into $p + K(1 - e^{-rT})$, then add a dividend and derive $D_i > K(1 - e^{-r(t_{i+1} - t_i)})$ as a *necessary* condition.
6. **Early exercise, puts:** Explain interest vs. insurance, locate points A, B and E, and state value matching and smooth pasting.
7. **Surface consistency:** Explain why a negative-cost butterfly, a negative second derivative in strike and a negative probability are the same error.
8. **Real-world frictions:** Explain why hard-to-borrow stocks violate parity in only one direction, and why their calls may be exercised early without dividends.
9. **Capital structure:** Show that equity is a call, risky debt is a risk-free bond minus a put, and the credit spread is the price of that put.

### Most Common Mistakes
| Mistake | Correction |
|---|---|
| Using $K$ instead of $Ke^{-rT}$ in European bounds | Discount the strike; it is paid at $T$ |
| Applying parity as an equality to American options | Use the band (11.7) or (11.11) |
| "A European put below intrinsic value is an arbitrage" | It is normal for deep in-the-money puts when $r > 0$ |
| "Exercise a call early because the stock looks overpriced" | Sell the option instead |
| "A big dividend means exercise the call" | Only if the stock price is also above the critical level |
| Omitting dividends owed on a short stock position | The short seller must pay them; fund $D$ up front |
| Treating a parity violation as free money | Check borrow fee, dividends, exercise style and quote timing first |
