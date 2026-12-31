# Chapter 13: Binomial Trees — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 13 and Appendix (pp. 288–315)

> **Chapter Thesis:** If a stock can move to only two values over a time step, then the stock and a riskless bond *replicate* any derivative on it. The derivative's price is therefore forced by **no-arbitrage**, and nobody's opinion about the probability of an up move matters. The same price can be written as a discounted expectation under an artificial **risk-neutral** probability $p$. Chain many small steps together and you get (i) a numerical engine that handles American exercise and (ii) in the limit, the **Black–Scholes–Merton** formula.

**Conventions used throughout**

- Rates are continuously compounded unless a question says otherwise. Money amounts are per share unless stated.
- Every number was recomputed in Python at full precision and rounded only for display. Hull sometimes carries a rounded $p$ through a calculation, so his figure can differ from the exact one in the last digit. Where this happens it is flagged.
- "Section 13.x" always means a section of Hull's chapter. Any other section number (such as Section 8.3 or 14.5) refers to this guide.
- Figure and equation numbers are those printed in the 11th Global Edition. Material that goes beyond the book is confined to Section 14 or marked *(beyond Hull)*.

---

## Table of Contents

1. [Big-Picture Foundations & Notation](#1-big-picture-foundations--notation)
2. [Section 13.1 — A One-Step Binomial Model and a No-Arbitrage Argument](#2-section-131--a-one-step-binomial-model-and-a-no-arbitrage-argument)
3. [Section 13.2 — Risk-Neutral Valuation](#3-section-132--risk-neutral-valuation)
4. [Section 13.3 — Two-Step Binomial Trees](#4-section-133--two-step-binomial-trees)
5. [Section 13.4 — A Put Example](#5-section-134--a-put-example)
6. [Section 13.5 — American Options](#6-section-135--american-options)
7. [Section 13.6 — Delta](#7-section-136--delta)
8. [Section 13.7 — Matching Volatility with $u$ and $d$](#8-section-137--matching-volatility-with-u-and-d)
9. [Section 13.8 — The Binomial Tree Formulas](#9-section-138--the-binomial-tree-formulas)
10. [Section 13.9 — Increasing the Number of Steps](#10-section-139--increasing-the-number-of-steps)
11. [Section 13.10 — Using DerivaGem](#11-section-1310--using-derivagem)
12. [Section 13.11 — Options on Other Assets](#12-section-1311--options-on-other-assets)
13. [Chapter 13 Appendix — Deriving Black–Scholes–Merton from the Binomial Tree](#13-chapter-13-appendix--deriving-blackscholesmerton-from-the-binomial-tree)
14. [Advanced Quantitative & Practitioner Extensions](#14-advanced-quantitative--practitioner-extensions)
15. [Complete Worked Solutions to All Practice Questions (13.1–13.21)](#15-complete-worked-solutions-to-all-practice-questions-1311321)
16. [Mastery Checklist & Self-Test Synthesis](#16-mastery-checklist--self-test-synthesis)

---

## 1. Big-Picture Foundations & Notation

### 1.1 Why This Chapter Matters
1. It gives the cleanest view of the **no-arbitrage argument** behind all option pricing.
2. It introduces the **binomial tree** as a numerical method, the workhorse for American options (developed further in Chapter 21).
3. It introduces **risk-neutral valuation**, the most used principle in derivatives pricing.

The tree-building recipe is the one in Cox, Ross and Rubinstein (1979), "CRR" below.

### 1.2 Notation

| Symbol | Meaning |
|---|---|
| $S_0,\ K,\ T$ | Current asset price, strike, time to maturity (years) |
| $n,\ \Delta t = T/n$ | Number of steps, step length |
| $u,\ d$ | Gross up and down factors per step ($u>1$, $d<1$) |
| $f,\ f_u,\ f_{ud},\dots$ | Derivative value today, after an up move, after one up and one down, etc. |
| $r,\ q,\ r_f$ | Risk-free rate, dividend yield, foreign risk-free rate |
| $a$ | Risk-neutral **growth factor per step** ($e^{r\Delta t}$ for a non-dividend-paying stock) |
| $p$ | Risk-neutral up probability, $p=(a-d)/(u-d)$ |
| $p^*$ | Real-world up probability (Sections 13.2 and 13.7) |
| $p'$ | Up probability under the stock numeraire. Hull's Appendix calls this $p^*$; we rename it to avoid a clash |
| $\mu$ | Real-world expected return on the stock |
| $\Delta$ | Shares held per option shorted to be riskless |

### 1.3 The Whole Chapter on One Page

```
   replicate with stock + bond            interpret p as a probability
 [ No-arbitrage price ] ==========> [ Risk-neutral expectation, discounted at r ]
            |                                        |
            | repeat node by node                    | choose u, d to match sigma
            v                                        v
 [ Backward induction ] ----------> [ CRR tree: u = exp(+sigma*sqrt(dt)), d = 1/u ]
            |                                        |
            | take max with exercise value           | n -> infinity
            v                                        v
 [ American options ]               [ Black-Scholes-Merton formula ]
```

---

## 2. Section 13.1 — A One-Step Binomial Model and a No-Arbitrage Argument

### 2.1 The Numerical Example (Figure 13.1)
A stock is worth \$20 and in 3 months will be worth either \$22 or \$18. The risk-free rate is 4%. What is a 3-month European call with strike \$21 worth?

```
                    22   call pays 1
                  /
       20  ------<
                  \
                    18   call pays 0
```

**Step 1. Choose $\Delta$ to remove the uncertainty.** Hold $\Delta$ shares and short one call:

$$22\Delta - 1 = 18\Delta \quad\Longrightarrow\quad \Delta = 0.25$$

**Step 2. Check the terminal value.** Up: $22(0.25)-1 = 4.5$. Down: $18(0.25) = 4.5$. The portfolio is worth 4.5 in both states.

**Step 3. Discount at the risk-free rate.** A riskless portfolio must earn $r$:

$$4.5\,e^{-0.04\times 3/12} = 4.4552$$

**Step 4. Back out the option price.** The portfolio costs $20(0.25)-f = 5-f$ today, so

$$5 - f = 4.4552 \quad\Longrightarrow\quad f = \mathbf{0.5448}\ (\approx 0.545)$$

### 2.2 The General Derivation (Figure 13.2)
Let the stock go from $S_0$ to $S_0u$ or $S_0d$, with derivative payoffs $f_u$ and $f_d$. Nothing below assumes a call: any derivative on the stock works.

**Hedge ratio.** Equate the two terminal values of the portfolio (long $\Delta$ shares, short one derivative):

$$S_0u\,\Delta - f_u = S_0d\,\Delta - f_d \quad\Longrightarrow\quad \boxed{\Delta = \frac{f_u - f_d}{S_0u - S_0d}} \tag{13.1}$$

$\Delta$ is the slope of the derivative's value against the stock price across the two nodes.

**Pricing.** Setup cost equals discounted riskless value:

$$S_0\Delta - f = (S_0u\,\Delta - f_u)e^{-rT} \quad\Longrightarrow\quad f = S_0\Delta\,(1-ue^{-rT}) + f_u e^{-rT}$$

Substitute $S_0\Delta = (f_u-f_d)/(u-d)$:

$$
\begin{aligned}
f &= \frac{(f_u-f_d)(1-ue^{-rT}) + f_u e^{-rT}(u-d)}{u-d} \\
  &= \frac{f_u\left(1-ue^{-rT}+ue^{-rT}-de^{-rT}\right) - f_d\left(1-ue^{-rT}\right)}{u-d} \\
  &= \frac{f_u\left(1-de^{-rT}\right) + f_d\left(ue^{-rT}-1\right)}{u-d} \\
  &= e^{-rT}\left[\frac{e^{rT}-d}{u-d}\,f_u + \frac{u-e^{rT}}{u-d}\,f_d\right]
\end{aligned}
$$

The two weights add to 1, which gives

$$\boxed{f = e^{-rT}\left[p f_u + (1-p)f_d\right]} \tag{13.2}$$

$$\boxed{p = \frac{e^{rT}-d}{u-d}} \tag{13.3}$$

**Check.** With $u=1.1$, $d=0.9$, $r=0.04$, $T=0.25$:

$$p = \frac{e^{0.01}-0.9}{0.2} = 0.5503,\qquad f = e^{-0.01}(0.5503\times 1 + 0.4497\times 0) = 0.5448$$

### 2.3 The Same Result by Replication
Rearranging the hedge gives a **synthetic option**: hold $\Delta$ shares plus $B$ in the bank, where

$$B = f - S_0\Delta = e^{-rT}\,\frac{u f_d - d f_u}{u-d}$$

Here $B = 0.5448 - 5 = -4.4552$. A call is a **leveraged stock position**: buy 0.25 shares for \$5.00, borrow \$4.4552, and pay \$0.5448 of your own money. This fact explains the 55.96% discount rate in Section 3.4.

### 2.4 Arbitrage When the Option Is Mispriced
The trades below use Hull's scaling of 400 options against 100 shares. The fair value of 400 calls is \$217.91.

**Case A: the call trades at \$0.60 (too expensive). Sell the option and buy the synthetic.**

| Action today | Cash flow today | At $S_T=22$ | At $S_T=18$ |
|---|---:|---:|---:|
| Sell 400 calls at 0.60 | $+240.00$ | $-400.00$ | $0.00$ |
| Buy 100 shares at 20 | $-2{,}000.00$ | $+2{,}200.00$ | $+1{,}800.00$ |
| Borrow at 4% | $+1{,}760.00$ | $-1{,}777.69$ | $-1{,}777.69$ |
| **Net** | **0.00** | **+22.31** | **+22.31** |

**Case B: the call trades at \$0.50 (too cheap). Buy the option and short the synthetic.**

| Action today | Cash flow today | At $S_T=22$ | At $S_T=18$ |
|---|---:|---:|---:|
| Buy 400 calls at 0.50 | $-200.00$ | $+400.00$ | $0.00$ |
| Short 100 shares at 20 | $+2{,}000.00$ | $-2{,}200.00$ | $-1{,}800.00$ |
| Lend at 4% | $-1{,}800.00$ | $+1{,}818.09$ | $+1{,}818.09$ |
| **Net** | **0.00** | **+18.09** | **+18.09** |

Each profit is the mispricing carried forward at the risk-free rate, for example $400(0.60-0.5448)e^{0.01} = 22.31$. In Hull's words: above 0.545 the hedged portfolio costs less than 4.455 and earns more than the risk-free rate; below 0.545, shorting the portfolio is a way to borrow below the risk-free rate.

### 2.5 The Irrelevance of the Stock's Expected Return
The real-world probability never entered the derivation. The option is worth 0.5448 whether the chance of an up move is 50% or 90%.

- **Hull's explanation:** we are not valuing the option in absolute terms. We are valuing it *relative to the stock*, and the stock price of \$20 already reflects the up and down probabilities.
- **The replication explanation:** the synthetic option matches the payoff in *every* state. How likely each state is cannot affect the cost of a portfolio that matches in all of them.
- **What the claim does not say:** if investors suddenly became more optimistic, $S_0$ would rise and the call with it. The claim is that *given* $S_0$, the probabilities add no further information.

> **Common error:** plugging a forecast probability into equation (13.2). That produces an expected payoff discounted at the wrong rate, and the resulting quote can be arbitraged.

---

## 3. Section 13.2 — Risk-Neutral Valuation

### 3.1 The Principle
> **Risk-neutral valuation:** when valuing a derivative in terms of its underlying, we may assume that investors are risk-neutral. The resulting price is correct in *all* worlds, including ours.

A risk-neutral world has two simplifying features:

1. The expected return on every investment is the risk-free rate.
2. The discount rate for every expected payoff is the risk-free rate.

### 3.2 Proof That $p$ Is the Risk-Neutral Probability
Suppose the up probability is $p$ from (13.3). Then

$$E(S_T) = pS_0u + (1-p)S_0d = pS_0(u-d) + S_0d = S_0\left(e^{rT}-d\right) + S_0d = S_0e^{rT} \tag{13.4}$$

So $p$ is exactly the probability at which the stock earns the risk-free rate.

### 3.3 Proof That Both Worlds Give the Same Price
**From no-arbitrage to risk-neutral.** Equation (13.2) was derived without any assumption about risk preferences. Its right-hand side *is* the expected payoff under $p$ discounted at $r$. The no-arbitrage price therefore equals the price a risk-neutral investor would compute.

**From the real world to the same number.** Let the real-world up probability be $p^*$, so that the stock's gross expected return is $R_S = p^*u + (1-p^*)d$. The option equals $\Delta$ shares plus $B$ in cash, so its real-world expected payoff is

$$E^{*}[f_T] = \Delta S_0R_S + Be^{rT}$$

The appropriate gross discount factor for that specific mix of stock and cash is the value-weighted average of the two gross returns:

$$R_{\text{opt}} = \frac{\Delta S_0R_S + Be^{rT}}{\Delta S_0 + B}$$

Discounting gives

$$\frac{E^{*}[f_T]}{R_{\text{opt}}} = \Delta S_0 + B = f$$

$R_S$ cancels completely. Changing the world changes the expected payoff and the required discount rate by offsetting amounts. $\blacksquare$

The practical difference is that the real-world route needs $p^*$ and $R_{\text{opt}}$, neither of which we know in advance. The risk-neutral route needs only $r$.

### 3.4 Footnote 1 in Full: The Real-World Discount Rate
Suppose the stock's real-world expected return is 10%.

**Step 1. Real-world probability.**

$$22p^* + 18(1-p^*) = 20e^{0.10\times 3/12} \quad\Longrightarrow\quad p^* = \frac{20e^{0.025}-18}{4} = \mathbf{0.6266}$$

**Step 2. Real-world expected payoff.** $0.6266\times 1 + 0.3734\times 0 = 0.6266$.

**Step 3. The tempting mistake.** Discounting at the stock's 10% gives $0.6266e^{-0.025} = 0.6111$, which is above the no-arbitrage value of 0.5448. A call is riskier than the stock, so 10% is too low.

**Step 4. The discount rate that is consistent with the correct price.**

$$0.5448 = 0.6266\,e^{-\mu_{\text{option}}\times 0.25} \quad\Longrightarrow\quad \mu_{\text{option}} = 4\ln\frac{0.62658}{0.54478} = \mathbf{55.96\%}$$

**Step 5. Confirm it independently, without knowing the option price's discount rate.** The replicating portfolio has \$5.00 in stock and $-\$4.4552$ in cash:

$$R_{\text{opt}} = \frac{5e^{0.025} - 4.4552e^{0.01}}{0.5448} = 1.1502,\qquad 4\ln(1.1502) = 55.96\%$$

| | Real world | Risk-neutral world |
|---|---:|---:|
| Up probability | 0.6266 | 0.5503 |
| Expected stock return | 10% | 4% |
| Expected option payoff | 0.6266 | 0.5503 |
| Discount rate for the option | 55.96% | 4% |
| **Option value** | **0.5448** | **0.5448** |

The put version of this calculation, with its startling $-70.4\%$, is Question 13.21. The general formula is in Section 14.5.

---

## 4. Section 13.3 — Two-Step Binomial Trees

### 4.1 Worked Example (Figures 13.3–13.5)
$S_0=20$, two 3-month steps of $\pm10\%$, $r=4\%$, 6-month European call with $K=21$. As before, $p=0.5503$ at every node, because $u$, $d$ and $\Delta t$ are the same at every node.

```
                                 D: 24.2   f = 3.2000
                               /
                 B: 22   f = 1.7433
               /               \
A: 20  f = 0.9497                E: 19.8   f = 0
               \               /
                 C: 18   f = 0
                               \
                                 F: 16.2   f = 0
```

**Backward induction** means starting at the end, where the option equals its payoff, and applying (13.2) one step at a time:

- **D, E, F (payoffs):** $\max(24.2-21,0)=3.2$, then $0$, $0$.
- **C:** both successors are worth 0, so $f_C=0$.
- **B:** $e^{-0.01}(0.5503\times3.2 + 0.4497\times0) = 1.7433$.
- **A:** $e^{-0.01}(0.5503\times1.7433 + 0.4497\times0) = \mathbf{0.9497}$.

### 4.2 The Two-Step Formula (Figure 13.6)
With step length $\Delta t$ the one-step equations are

$$f = e^{-r\Delta t}\left[pf_u+(1-p)f_d\right] \tag{13.5}$$

$$p = \frac{e^{r\Delta t}-d}{u-d} \tag{13.6}$$

Apply (13.5) at each of the three non-terminal nodes:

$$f_u = e^{-r\Delta t}\left[pf_{uu}+(1-p)f_{ud}\right] \tag{13.7}$$

$$f_d = e^{-r\Delta t}\left[pf_{ud}+(1-p)f_{dd}\right] \tag{13.8}$$

$$f = e^{-r\Delta t}\left[pf_u+(1-p)f_d\right] \tag{13.9}$$

Substitute (13.7) and (13.8) into (13.9):

$$
\begin{aligned}
f &= e^{-2r\Delta t}\left\{p\left[pf_{uu}+(1-p)f_{ud}\right] + (1-p)\left[pf_{ud}+(1-p)f_{dd}\right]\right\} \\
  &= e^{-2r\Delta t}\left[p^2f_{uu} + 2p(1-p)f_{ud} + (1-p)^2f_{dd}\right]
\end{aligned} \tag{13.10}
$$

The coefficients are the binomial probabilities of finishing at each node. The factor 2 appears because two paths (up–down and down–up) reach the middle node. That node is shared only because $ud=du$: the tree **recombines**.

**Check:** $e^{-0.02}(0.5503)^2(3.2) = 0.9802\times0.3028\times3.2 = 0.9497$. ✓

### 4.3 The $n$-Step Generalization
By induction on the number of steps, using Pascal's rule $\binom{m}{j-1}+\binom{m}{j}=\binom{m+1}{j}$:

$$f = e^{-rn\Delta t}\sum_{j=0}^{n}\binom{n}{j}p^j(1-p)^{n-j}f_{u^jd^{\,n-j}}$$

This shortcut is valid **only for European, path-independent payoffs**. American options need the node-by-node version.

A recombining tree has $n+1$ terminal nodes and $(n+1)(n+2)/2$ nodes in total, while implicitly representing $2^n$ paths. A tree that did not recombine would need $2^n$ terminal nodes.

---

## 5. Section 13.4 — A Put Example

A 2-year European put with $K=52$ on a stock at \$50. Two 1-year steps of $\pm20\%$, $r=5\%$ (Figure 13.7).

$$p = \frac{e^{0.05}-0.8}{1.2-0.8} = 0.6282$$

```
                                 72   f = 0
                               /
                 B: 60   f = 1.4148
               /               \
A: 50  f = 4.1927                48   f = 4
               \               /
                 C: 40   f = 9.4639
                               \
                                 32   f = 20
```

| Node | Calculation | Value |
|---|---|---:|
| $f_{uu}$ | $\max(52-72,0)$ | 0 |
| $f_{ud}$ | $\max(52-48,0)$ | 4 |
| $f_{dd}$ | $\max(52-32,0)$ | 20 |
| B | $e^{-0.05}(0.6282\times0+0.3718\times4)$ | 1.4148 |
| C | $e^{-0.05}(0.6282\times4+0.3718\times20)$ | 9.4639 |
| A | $e^{-0.05}(0.6282\times1.4148+0.3718\times9.4639)$ | **4.1927** |

**Direct check with (13.10).** The terminal probabilities are $0.3946$, $0.4671$ and $0.1383$, so $e^{-0.10}(0.4671\times4+0.1383\times20)=4.1927$. ✓

> **Rounding note:** Hull prints 4.1923, 1.4147 and 9.4636 because he carries $p=0.6282$ rounded to four decimals. With full precision ($p=0.628178$) the values are 4.1927, 1.4148 and 9.4639. The method is identical.

**A warning sign at node C.** The European put is worth 9.4639 there, yet its intrinsic value is $52-40=12$. A European put can trade below intrinsic value because its holder must wait to collect the strike. That gap is what the American feature captures.

---

## 6. Section 13.5 — American Options

### 6.1 The Algorithm
Work backward as before, but at every node before maturity compare holding with exercising. With $j$ up moves after $i$ steps:

$$\boxed{f_{i,j} = \max\left(\text{intrinsic}_{i,j},\ e^{-r\Delta t}\left[pf_{i+1,j+1}+(1-p)f_{i+1,j}\right]\right)}$$

For a put, the intrinsic value is $K-S_0u^jd^{\,i-j}$; for a call it is $S_0u^jd^{\,i-j}-K$. The second term is the **continuation value**. The values $f_{i+1,\cdot}$ must already include any early exercise at later nodes.

### 6.2 The Put Example Made American (Figure 13.8)

| Node | Stock | Continuation value | Exercise value | Decision | Node value |
|---|---:|---:|---:|---|---:|
| B | 60 | 1.4148 | $-8$ | Hold | 1.4148 |
| C | 40 | 9.4639 | **12** | **Exercise** | 12.0000 |
| A | 50 | 5.0896 | 2 | Hold | **5.0896** |

At A: $e^{-0.05}(0.6282\times1.4148+0.3718\times12)=5.0896$. (Hull prints 5.0894, again from rounded $p$.)

### 6.3 The Early-Exercise Premium

$$\text{Premium} = 5.0896 - 4.1927 = \mathbf{0.8970}$$

It can be traced to its source. The only node that changed is C, which gained $12-9.4639=2.5361$. Bringing that back one step:

$$e^{-0.05}\times0.3718\times2.5361 = 0.8970\ \checkmark$$

### 6.4 Why Exercise at C Is Optimal
At C, both successor nodes (48 and 32) are in the money. The put will certainly be exercised at maturity, so holding on has no insurance value. The holder is simply waiting a year to receive \$52.

- **Exercise now:** receive $52-40=12$.
- **Wait:** the position is worth $52e^{-0.05}-40 = 49.4639-40 = 9.4639$.
- **Cost of waiting:** one year's interest on the strike, $52(1-e^{-0.05})=2.5361$, exactly the gain found above.

**General rule.** Early exercise of a put trades *interest earned on $K$* against *remaining optionality* (and any dividends still to be received on the stock). For an American **call on a non-dividend-paying stock** early exercise is never optimal: exercising gives up both the interest on $K$ and the optionality. The tree shows this directly, since the continuation value is at least $S-Ke^{-r\Delta t}>S-K$ when $r>0$.

> **Common error:** pricing the European option and then taking a single $\max$ at the root. The test must be applied at *every* node. Here the root test alone would give $\max(4.1927, 2)=4.1927$ and miss the entire premium.

---

## 7. Section 13.6 — Delta

### 7.1 Definition
Delta is the change in the option price divided by the change in the stock price. It equals the number of shares to hold per option shorted to form a riskless portfolio. It is positive for calls and negative for puts. At node $(i,j)$:

$$\Delta_{i,j} = \frac{f_{i+1,j+1}-f_{i+1,j}}{S_0u^{j+1}d^{\,i-j}-S_0u^{j}d^{\,i+1-j}}$$

### 7.2 Delta Across Hull's Trees

| Tree | Step 1 | Step 2 after up | Step 2 after down |
|---|---:|---:|---:|
| One-step call (Fig. 13.1) | $\frac{1-0}{22-18}=0.25$ | – | – |
| Two-step call (Fig. 13.4) | $\frac{1.7433-0}{22-18}=0.4358$ | $\frac{3.2-0}{24.2-19.8}=0.7273$ | $\frac{0-0}{19.8-16.2}=0$ |
| European put (Fig. 13.7) | $\frac{1.4148-9.4639}{60-40}=-0.4025$ | $\frac{0-4}{72-48}=-0.1667$ | $\frac{4-20}{48-32}=-1.0000$ |

(Hull prints $-0.4024$ for the first put delta, from the rounded node values.)

Delta changes as the stock moves and as time passes, so a riskless hedge must be **rebalanced**.

### 7.3 Self-Financing Replication, Step by Step
Replicate the two-step call from Figure 13.4 with stock and cash, starting with exactly the option price, \$0.9497.

**Time 0.** Buy $0.4358$ shares for \$8.7164. Cash position: $0.9497-8.7164=-7.7667$ (borrowing).

**Time 1.** The debt has grown to $7.7667e^{0.01}=7.8448$.

- **If the stock is 22:** the portfolio is worth $0.4358(22)-7.8448=1.7433$, exactly $f_u$. Delta must rise to $0.7273$, so buy another $0.2915$ shares for \$6.4119, all borrowed. The debt becomes \$14.2567. No outside money is added.
- **If the stock is 18:** the portfolio is worth $0.4358(18)-7.8448=0$, exactly $f_d$. Sell all the shares, repay the debt, and stop.

**Time 2 (from the 22 node).** The debt has grown to $14.2567e^{0.01}=14.4000$.

| Terminal stock price | Shares: $0.7273\,S$ | Debt | Portfolio | Option payoff |
|---:|---:|---:|---:|---:|
| 24.2 | 17.6000 | $-14.4000$ | **3.2000** | 3.2 |
| 19.8 | 14.4000 | $-14.4000$ | **0.0000** | 0 |

Every rebalancing trade was funded from inside the portfolio. That is what **self-financing** means, and it is why the initial cost must be the option price.

The strategy **buys after a rise and sells after a fall**. That systematic buy-high, sell-low cost is what the option premium pays for.

### 7.4 Why the Hedge Is Exact in a Tree
Within one step there are only two possible outcomes, and a straight line passes through any two points. A position linear in $S$ (shares plus cash) therefore matches the option at *both* outcomes with no residual. There is no "gamma leakage" inside a step: curvature shows up only as a change in delta between steps.

In real markets the stock can land anywhere. Over a short interval, a delta-hedged *short* option position has approximate P&L

$$-\tfrac12\Gamma(\delta S)^2 - \Theta\,\delta t + (\text{financing})$$

which is zero only if the realized move is about one standard deviation, $|\delta S|\approx\sigma S\sqrt{\delta t}$. The tree makes the hedge exact by *assuming* the stock moves by precisely that much each time.

---

## 8. Section 13.7 — Matching Volatility with $u$ and $d$

### 8.1 The Two Conditions
A step needs three parameters: $u$, $d$ and $p$.

**Mean.** The expected return must be $r$:

$$pu+(1-p)d = e^{r\Delta t}\quad\Longrightarrow\quad p=\frac{e^{r\Delta t}-d}{u-d} \tag{13.11}$$

**Variance.** Volatility $\sigma$ is defined so that the standard deviation of the return over a short time $\Delta t$ is $\sigma\sqrt{\Delta t}$. The return is $u-1$ or $d-1$. Subtracting the constant 1 does not change a variance, so matching requires

$$pu^2+(1-p)d^2-\left[pu+(1-p)d\right]^2 = \sigma^2\Delta t \tag{13.12}$$

**Combining them.** Note that $u^2=(u+d)u-ud$ and $d^2=(u+d)d-ud$. Therefore

$$pu^2+(1-p)d^2 = (u+d)\left[pu+(1-p)d\right]-ud = (u+d)e^{r\Delta t}-ud$$

and (13.12) becomes

$$e^{r\Delta t}(u+d)-ud-e^{2r\Delta t}=\sigma^2\Delta t \tag{13.13}$$

There are two equations and three unknowns, so one more choice is free. CRR choose $ud=1$, which keeps the tree centered on $S_0$:

$$\boxed{u=e^{\sigma\sqrt{\Delta t}},\qquad d=e^{-\sigma\sqrt{\Delta t}}=\frac1u}$$

### 8.2 Taylor-Series Verification
Write $h=\sqrt{\Delta t}$. Then

$$u = 1+\sigma h+\tfrac12\sigma^2h^2+\tfrac16\sigma^3h^3+\tfrac1{24}\sigma^4h^4+\cdots$$

$$d = 1-\sigma h+\tfrac12\sigma^2h^2-\tfrac16\sigma^3h^3+\tfrac1{24}\sigma^4h^4-\cdots$$

**Order by order in the sum.** The odd powers cancel, including the $h^3=\Delta t^{3/2}$ terms:

$$u+d = 2+\sigma^2\Delta t+\tfrac1{12}\sigma^4\Delta t^2+O(\Delta t^3),\qquad ud=1$$

**Left side of (13.13).** Use $e^{r\Delta t}=1+r\Delta t+\tfrac12r^2\Delta t^2+\cdots$ and $e^{2r\Delta t}=1+2r\Delta t+2r^2\Delta t^2+\cdots$:

| Order | $e^{r\Delta t}(u+d)$ | $-ud$ | $-e^{2r\Delta t}$ | Total |
|---|---|---|---|---|
| $1$ | $2$ | $-1$ | $-1$ | $0$ |
| $\Delta t^{1/2}$ | $0$ | $0$ | $0$ | $0$ |
| $\Delta t$ | $2r+\sigma^2$ | $0$ | $-2r$ | $\sigma^2$ ✓ |
| $\Delta t^{3/2}$ | $0$ | $0$ | $0$ | $0$ ✓ |
| $\Delta t^2$ | $r^2+r\sigma^2+\tfrac1{12}\sigma^4$ | $0$ | $-2r^2$ | $\tfrac1{12}\sigma^4+r\sigma^2-r^2$ |

Therefore

$$\text{Var}_{\text{CRR}} = \sigma^2\Delta t+\left(\tfrac1{12}\sigma^4+r\sigma^2-r^2\right)\Delta t^2+O(\Delta t^3)$$

The match is exact through order $\Delta t^{3/2}$, and the first error is of order $\Delta t^2$. That is the precise meaning of Hull's phrase "when terms in $\Delta t^2$ and higher powers of $\Delta t$ are ignored."

**Numerical check** ($\sigma=30\%$, $r=5\%$, $\Delta t=0.4$): the target variance is $0.036000$ and the actual CRR variance is $0.036429$. The correction term predicts $0.036428$. ✓

### 8.3 The Expansion of $p$
Expanding numerator and denominator of (13.11) in $h$:

$$p = \frac{\sigma h+\left(r-\tfrac12\sigma^2\right)h^2+\tfrac16\sigma^3h^3+\cdots}{2\sigma h\left(1+\tfrac16\sigma^2h^2+\cdots\right)} = \boxed{\frac12+\frac{r-\tfrac12\sigma^2}{2\sigma}\sqrt{\Delta t}+O(\Delta t^{3/2})}$$

The $O(\Delta t)$ term vanishes because $\tfrac1{12}\sigma^2-\tfrac1{12}\sigma^2=0$. The next coefficient is

$$\frac{12r^2-4r\sigma^2+\sigma^4}{48\sigma}\,\Delta t^{3/2}$$

For $\Delta t=0.4$: exact $p=0.505625$; two-term formula $0.505270$; three-term formula $0.505624$. ✓

**Interpretation.** Volatility sets the *spacing* of the nodes, at order $\sqrt{\Delta t}$. Drift enters only through a small tilt of the probabilities away from ½. The tilt is what survives in the limit and becomes the $(r-\tfrac12\sigma^2)T$ in $d_2$ (see the Appendix derivation below).

### 8.4 Matching Volatility in the Real World Instead (Figure 13.9)
Replace $r$ by the real-world expected return $\mu$:

$$p^* = \frac{e^{\mu\Delta t}-d}{u-d} \tag{13.14}$$

The variance condition becomes $e^{\mu\Delta t}(u+d)-ud-e^{2\mu\Delta t}=\sigma^2\Delta t$. In the table above, $r$ (now $\mu$) cancelled out of the $\Delta t$ row, so the solution is again $u=e^{\sigma\sqrt{\Delta t}}$, $d=e^{-\sigma\sqrt{\Delta t}}$.

> **Girsanov's theorem (discrete preview):** moving between the real world (the **P-measure**, probability $p^*$) and the risk-neutral world (the **Q-measure**, probability $p$) changes expected growth rates but **not volatilities**. Same nodes, different probabilities.

This is why a volatility estimated from real-world data can be used in a risk-neutral pricing model.

### 8.5 When $\Delta t$ Is Too Large
A valid probability needs $d<e^{r\Delta t}<u$. With CRR factors and $r>0$ the binding side is $e^{r\Delta t}<e^{\sigma\sqrt{\Delta t}}$:

$$0<p<1\iff |r|\sqrt{\Delta t}<\sigma\iff \Delta t<\frac{\sigma^2}{r^2}$$

(With a dividend yield, replace $r$ by $r-q$.)

**Example of failure.** Take $\sigma=5\%$, $r=10\%$, $\Delta t=1$. Then $u=1.0513$, $d=0.9512$, $e^{r\Delta t}=1.1052>u$ and $p=1.5388$. The stock is dominated by cash in both states, so the *tree itself* contains an arbitrage. Negative weights also destroy numerical stability. The cure is $\Delta t<0.05^2/0.10^2=0.25$, or a tree that puts the drift into $u$ and $d$ (Section 14.3).

### 8.6 Alternative Matching Choices *(beyond Hull)*
- **Exact matching with $ud=1$.** Equation (13.13) becomes $u+\frac1u=2A$, where $A=\tfrac12\left[e^{-r\Delta t}(1+\sigma^2\Delta t)+e^{r\Delta t}\right]$. The solution is $u=A+\sqrt{A^2-1}$. For $\sigma=30\%$, $r=5\%$, $\Delta t=1$: $u=1.3441$, $d=0.7440$, $p=0.5120$. CRR gives $1.3499$, $0.7408$, $0.5097$. The difference disappears as $\Delta t\to0$.
- **Fix $p=\tfrac12$** and put the drift in $u$ and $d$ (Jarrow–Rudd).
- **Match the third moment too** (Tian).

---

## 9. Section 13.8 — The Binomial Tree Formulas

### 9.1 The Complete Recipe

$$u=e^{\sigma\sqrt{\Delta t}} \tag{13.15}$$

$$d=e^{-\sigma\sqrt{\Delta t}} \tag{13.16}$$

$$p=\frac{a-d}{u-d} \tag{13.17}$$

$$a=e^{r\Delta t} \tag{13.18}$$

**Forward pass (stock prices).** At step $i$ with $j$ up moves, for $0\le j\le i\le n$:

$$S_{i,j}=S_0u^jd^{\,i-j}=S_0e^{(2j-i)\sigma\sqrt{\Delta t}}$$

**Terminal condition.** $f_{n,j}=\text{payoff}(S_{n,j})$.

**Backward pass (option values).** For $i=n-1,\dots,0$:

$$f_{i,j}=e^{-r\Delta t}\left[pf_{i+1,j+1}+(1-p)f_{i+1,j}\right]\quad\text{(European)}$$

with a $\max$ against intrinsic value at each node if the option is American.

```
 step:     0            1            2

                                   (2,2)  S0*u^2
                      /
                 (1,1)  S0*u
               /      \
          (0,0)  S0        (2,1)  S0*u*d = S0
               \      /
                 (1,0)  S0*d
                      \
                                   (2,0)  S0*d^2
```

### 9.2 Hull's Put with $\sigma=30\%$ (Figure 13.10)
$S_0=50$, $K=52$, $r=5\%$, $T=2$, two steps, American put.

$$u=e^{0.3}=1.3499,\quad d=0.7408,\quad a=e^{0.05}=1.0513,\quad p=\frac{1.0513-0.7408}{1.3499-0.7408}=0.5097$$

| Node | Stock | Continuation | Exercise | Decision | Value |
|---|---:|---:|---:|---|---:|
| $(2,2)$ | 91.11 | – | $-39.11$ | Expires worthless | 0.00 |
| $(2,1)$ | 50.00 | – | 2.00 | Exercise at maturity | 2.00 |
| $(2,0)$ | 27.44 | – | 24.56 | Exercise at maturity | 24.56 |
| $(1,1)$ | 67.49 | 0.93 | $-15.49$ | Hold | 0.93 |
| $(1,0)$ | 37.04 | 12.42 | **14.96** | **Exercise early** | 14.96 |
| $(0,0)$ | 50.00 | 7.43 | 2.00 | Hold | **7.43** |

The value is 7.43 rather than 5.09 because $u=1.35$, $d=0.74$ represents a more volatile stock than $u=1.2$, $d=0.8$. More volatility makes the put more valuable.

---

## 10. Section 13.9 — Increasing the Number of Steps

### 10.1 Practice and the Five-Step Example
One or two steps give only a rough price. Practitioners typically use 30 or more. With 30 steps there are 31 terminal prices and $2^{30}=1{,}073{,}741{,}824$ paths, about 1 billion.

For the Figure 13.10 option with five steps, $\Delta t=2/5=0.4$:

$$u=e^{0.3\sqrt{0.4}}=1.2089,\quad d=0.8272,\quad a=e^{0.05\times0.4}=1.0202,\quad p=\frac{1.0202-0.8272}{1.2089-0.8272}=0.5056$$

### 10.2 Convergence Table
The chapter itself prints only the 2-, 5- and 500-step American values and the 500-step European value. The fuller table below was computed for this guide ($S_0=50$, $K=52$, $r=5\%$, $\sigma=30\%$, $T=2$, puts).

| Steps $n$ | American put | European put | European error vs. BSM |
|---:|---:|---:|---:|
| 2 | 7.4284 | 6.2457 | $-0.5144$ |
| 5 | 7.6709 | 7.0851 | $+0.3250$ |
| 30 | 7.5054 | 6.7892 | $+0.0291$ |
| 50 | 7.4969 | 6.7872 | $+0.0271$ |
| 100 | 7.4862 | 6.7781 | $+0.0179$ |
| 500 | 7.4710 | 6.7569 | $-0.0033$ |
| 2,000 | 7.4719 | 6.7596 | $-0.0006$ |
| **BSM limit** | – | **6.7601** | 0 |

The European price converges to Black–Scholes–Merton, as proved in the Appendix. There is no closed form for the American put, so a fine tree serves as the benchmark (7.4722 with 10,000 steps).

### 10.3 The Odd–Even Sawtooth
Convergence is not smooth. For small $n$ the price jumps above and below the limit as $n$ alternates:

| $n$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| European put | 8.4503 | 6.2457 | 7.3250 | 6.5736 | 7.0851 | 6.6760 | 6.9821 | 6.7222 |
| Error | $+1.6901$ | $-0.5144$ | $+0.5649$ | $-0.1866$ | $+0.3250$ | $-0.0841$ | $+0.2219$ | $-0.0379$ |

**Cause.** The payoff has a kink at $K$, and what matters is where $K$ falls between two adjacent terminal nodes.

- In a CRR tree, $S_{n,j}=S_0e^{(2j-n)\sigma\sqrt{\Delta t}}$. With **even** $n$ there is a terminal node exactly at $S_0$. With **odd** $n$, $S_0$ lies midway (in log terms) between two nodes.
- Going from $n$ to $n+1$ shifts the terminal grid by half a node spacing, so the kink's relative position jumps.
- The effect is cleanest for an at-the-money option ($K=S_0$): even $n$ puts a node exactly on the strike, odd $n$ puts the strike midway between nodes.

| At-the-money put ($S_0=K=50$, other inputs unchanged) | $n=10$ | $n=11$ | $n=50$ | $n=51$ | $n=100$ | $n=101$ |
|---|---:|---:|---:|---:|---:|---:|
| Error vs. BSM | $-0.2020$ | $+0.1630$ | $-0.0409$ | $+0.0349$ | $-0.0205$ | $+0.0176$ |

The envelope shrinks like $1/n$, but the sign keeps flipping. When $K\neq S_0$, as in the first table, the strike also drifts slowly relative to the grid as $n$ grows, producing slower waves on top of the odd–even flip.

> **Practical consequence:** going from 50 to 51 steps can change the error by more than going from 50 to 100. Never judge convergence from two neighbouring values of $n$. Remedies are in Section 14.3.

---

## 11. Section 13.10 — Using DerivaGem

DerivaGem is the Excel software that accompanies the book. To reproduce Figure 13.10:

1. Open the worksheet **Equity_FX_Indx_Fut_Opts_Calc**.
2. Set **Underlying Type** to *Equity* and **Option Type** to *Binomial American*.
3. Enter stock price 50, volatility 30%, risk-free rate 5%, time to expiration 2, exercise price 52, and tree steps 2.
4. Select **Put** and click **Calculate**. The price box shows **7.428**.
5. Click **Display Tree** to see the tree. Nodes where the option is exercised are shown in red.

| Change | DerivaGem value quoted by Hull | Python replication |
|---|---:|---:|
| American, 2 steps | 7.428 | 7.4284 |
| American, 5 steps | 7.671 | 7.6709 |
| American, 500 steps | 7.47 | 7.4710 |
| *Binomial European*, 500 steps | 6.76 | 6.7569 |
| *Black–Scholes European* | 6.76 | 6.7601 |

**Limits.** Trees can be *displayed* for up to 10 steps and *calculated* for up to 500.

**How to read a displayed tree.** The upper number at each node is the asset price and the lower is the option price. The panel also lists the strike, the discount factor per step, $\Delta t$ in years and days, the growth factor $a$, $p$, $u$ and $d$. Changing the Underlying Type changes how $a$ is computed, which is the topic of the next section.

**Settings that commonly go wrong:** leaving Option Type on European when an American price is wanted, forgetting to change the number of tree steps, and entering time in months instead of years.

---

## 12. Section 13.11 — Options on Other Assets

### 12.1 One Tree, Four Growth Factors
The node formula $f=e^{-r\Delta t}[pf_u+(1-p)f_d]$ never changes, and neither do $u$ and $d$. Only the **risk-neutral growth factor** $a$ in $p=(a-d)/(u-d)$ changes.

| Underlying | $a$ | Reason |
|---|---|---|
| Non-dividend-paying stock | $e^{r\Delta t}$ | All return comes from price growth |
| Stock or index with yield $q$ | $e^{(r-q)\Delta t}$ | Total return is $r$; dividends supply $q$, so price growth supplies $r-q$ |
| Foreign currency | $e^{(r-r_f)\Delta t}$ | The currency is an asset yielding $r_f$ |
| Futures contract | $1$ | Entering costs nothing, so expected gain must be zero |

**Derivation for a yield $q$.** Require $pS_0u+(1-p)S_0d=S_0e^{(r-q)\Delta t}$ and solve for $p$.

**Derivation for futures.** Require $pF_0u+(1-p)F_0d=F_0$, giving $p=(1-d)/(u-d)$. As a cross-check by hedging: hold $\Delta$ futures and short one option. The futures cost nothing, so the initial value is $-f$. Setting terminal values equal gives $\Delta=(f_u-f_d)/(F_0u-F_0d)$ and

$$-f=e^{-r\Delta t}\left[\Delta(F_0u-F_0)-f_u\right]\quad\Longrightarrow\quad f=e^{-r\Delta t}\left[\frac{1-d}{u-d}f_u+\frac{u-1}{u-d}f_d\right]$$

> **Common error:** for futures options the *drift* is zero but the *discount rate* is still $r$. Setting $a=1$ does not mean dropping $e^{-r\Delta t}$.

### 12.2 Example 13.1: European Index Call (Figure 13.11)
Index 810, $K=800$, $\sigma=20\%$, $q=2\%$, $r=5\%$, 6 months, two steps.

$$\Delta t=0.25,\ u=e^{0.20\sqrt{0.25}}=1.1052,\ d=0.9048,\ a=e^{(0.05-0.02)\times0.25}=1.0075,\ p=0.5126$$

The discount factor per step is $e^{-0.0125}=0.9876$.

```
                                 989.34   189.34
                               /
                 895.19   100.66
               /               \
810.00   53.39                   810.00   10.00
               \               /
                 732.92     5.06
                               \
                                 663.17    0.00
```

| Node | Calculation | Value |
|---|---|---:|
| Up | $0.9876(0.5126\times189.34+0.4874\times10)$ | 100.66 |
| Down | $0.9876(0.5126\times10+0.4874\times0)$ | 5.06 |
| Root | $0.9876(0.5126\times100.66+0.4874\times5.06)$ | **53.39** |

For comparison, the continuous-time (Black–Scholes–Merton with yield $q$) value is 56.28. Two steps are not enough for a precise price.

### 12.3 Example 13.2: American Currency Call (Figure 13.12)
Spot 0.6100, $K=0.6000$, $\sigma=12\%$, $r=5\%$, $r_f=7\%$, 3 months, three steps.

$$\Delta t=0.08333,\ u=1.0352,\ d=0.9660,\ a=e^{(0.05-0.07)\times0.08333}=0.9983,\ p=0.4673$$

The discount factor per step is $0.9958$.

| Node | Spot | Continuation | Exercise | Value |
|---|---:|---:|---:|---:|
| $(3,3)$ | 0.6768 | – | 0.0768 | 0.0768 |
| $(3,2)$ | 0.6315 | – | 0.0315 | 0.0315 |
| $(3,1)$ | 0.5892 | – | $-0.0108$ | 0 |
| $(3,0)$ | 0.5498 | – | $-0.0502$ | 0 |
| $(2,2)$ | 0.6538 | 0.0525 | **0.0538** | **0.0538 (exercise)** |
| $(2,1)$ | 0.6100 | 0.0147 | 0.0100 | 0.0147 |
| $(2,0)$ | 0.5692 | 0 | $-0.0308$ | 0 |
| $(1,1)$ | 0.6315 | 0.0328 | 0.0315 | 0.0328 |
| $(1,0)$ | 0.5892 | 0.0068 | $-0.0108$ | 0.0068 |
| $(0,0)$ | 0.6100 | 0.0189 | 0.0100 | **0.0189 (≈ 0.019)** |

**Why early exercise of a call makes sense here.** Because $r_f>r$, the foreign currency yields more than the domestic cash needed to buy it. Once deep in the money it pays to own the currency now. The European version is worth 0.0186, so the American feature adds about 0.0003.

### 12.4 Example 13.3: American Futures Put (Figure 13.13)
Futures price 31, $K=30$, $\sigma=30\%$, $r=5\%$, 9 months, three steps.

$$\Delta t=0.25,\ u=e^{0.3\sqrt{0.25}}=1.1618,\ d=0.8607,\ a=1,\ p=\frac{1-0.8607}{1.1618-0.8607}=0.4626$$

| Node | Futures | Continuation | Exercise | Value |
|---|---:|---:|---:|---:|
| $(3,3)$ | 48.62 | – | $-18.62$ | 0 |
| $(3,2)$ | 36.02 | – | $-6.02$ | 0 |
| $(3,1)$ | 26.68 | – | 3.32 | 3.32 |
| $(3,0)$ | 19.77 | – | 10.23 | 10.23 |
| $(2,2)$ | 41.85 | 0 | $-11.85$ | 0 |
| $(2,1)$ | 31.00 | 1.76 | $-1.00$ | 1.76 |
| $(2,0)$ | 22.97 | 6.95 | **7.03** | **7.03 (exercise)** |
| $(1,1)$ | 36.02 | 0.93 | $-6.02$ | 0.93 |
| $(1,0)$ | 26.68 | 4.54 | 3.32 | 4.54 |
| $(0,0)$ | 31.00 | 2.84 | $-1.00$ | **2.84** |

The European version is worth 2.81.

**Why exercise a futures option early?** Both possible outcomes from $(2,0)$ are in the money, so there is no optionality left. The futures price has zero drift, so waiting only postpones a cash gain of 7.0346: $0.98758\times7.0346=6.9472$, which is less than 7.0346. The same logic applies to deep in-the-money futures **calls**, so American futures options of either type can be exercised early.

---

## 13. Chapter 13 Appendix — Deriving Black–Scholes–Merton from the Binomial Tree

**Claim.** For a European call on a non-dividend-paying stock, as $n\to\infty$ with $\Delta t=T/n$ and CRR parameters,

$$c\to S_0N(d_1)-Ke^{-rT}N(d_2),\qquad d_{1,2}=\frac{\ln(S_0/K)+(r\pm\tfrac12\sigma^2)T}{\sigma\sqrt T}$$

### Appendix Step 1: The Exact $n$-Step Price

$$c=e^{-rT}\sum_{j=0}^n\frac{n!}{(n-j)!\,j!}\,p^j(1-p)^{n-j}\max\left(S_0u^jd^{\,n-j}-K,\,0\right) \tag{13A.1}$$

### Appendix Step 2: Which Terms Survive?
A term is nonzero when $S_0u^jd^{\,n-j}>K$. Take logs, with $\ln u=\sigma\sqrt{T/n}=-\ln d$:

$$\ln(S_0/K)>-j\sigma\sqrt{T/n}+(n-j)\sigma\sqrt{T/n}=n\sigma\sqrt{T/n}-2j\sigma\sqrt{T/n}$$

$$\Longrightarrow\quad j>\alpha,\qquad \alpha=\frac n2-\frac{\ln(S_0/K)}{2\sigma\sqrt{T/n}}$$

### Appendix Step 3: Split the Sum

$$U_1=\sum_{j>\alpha}\binom nj p^j(1-p)^{n-j}u^jd^{\,n-j} \tag{13A.2}$$

$$U_2=\sum_{j>\alpha}\binom nj p^j(1-p)^{n-j} \tag{13A.3}$$

$$c=e^{-rT}(S_0U_1-KU_2) \tag{13A.4}$$

$U_2$ is the risk-neutral probability that the option finishes in the money.

### Appendix Step 4: The Limit of $U_2$
$U_2=\Pr(J>\alpha)$ where $J\sim\text{Binomial}(n,p)$ has mean $np$ and standard deviation $\sqrt{np(1-p)}$.

**Why the normal approximation is legitimate.** Here $p$ depends on $n$, so the textbook De Moivre–Laplace theorem for fixed $p$ is not quite enough. The Berry–Esseen theorem closes the gap. The error of the normal approximation, uniformly in the cutoff, is at most

$$\frac{C}{\sqrt n}\cdot\frac{p^2+(1-p)^2}{\sqrt{p(1-p)}}$$

for a universal constant $C$. Since $p\to\tfrac12$, the second factor tends to 1 and the bound goes to 0. Hence

$$U_2-N\left(\frac{np-\alpha}{\sqrt{np(1-p)}}\right)\to0 \tag{13A.5}$$

**Substitute $\alpha$.**

$$np-\alpha=n\left(p-\tfrac12\right)+\frac{\ln(S_0/K)\sqrt n}{2\sigma\sqrt T}$$

Divide by $\sqrt n\sqrt{p(1-p)}$:

$$U_2-N\left(\frac{\ln(S_0/K)}{2\sigma\sqrt T\sqrt{p(1-p)}}+\frac{\sqrt n\left(p-\tfrac12\right)}{\sqrt{p(1-p)}}\right)\to0 \tag{13A.6}$$

**Two limits.** From the expansion of $p$ in Section 8.3 with $\Delta t=T/n$:

$$p(1-p)\to\tfrac14,\qquad \sqrt n\left(p-\tfrac12\right)\to\frac{(r-\tfrac12\sigma^2)\sqrt T}{2\sigma}$$

Since $\sqrt{p(1-p)}\to\tfrac12$, the argument tends to

$$\frac{\ln(S_0/K)}{\sigma\sqrt T}+\frac{(r-\tfrac12\sigma^2)\sqrt T}{\sigma}=\frac{\ln(S_0/K)+(r-\tfrac12\sigma^2)T}{\sigma\sqrt T}=d_2$$

$N$ is continuous, so

$$U_2\to N(d_2) \tag{13A.7}$$

### Appendix Step 5: The Limit of $U_1$ — Tilting the Probability
Absorb the stock factors into the probabilities:

$$U_1=\sum_{j>\alpha}\binom nj(pu)^j\left[(1-p)d\right]^{n-j} \tag{13A.8}$$

Define the tilted probability (Hull's $p^*$ in the Appendix)

$$p'=\frac{pu}{pu+(1-p)d}=\frac{pu}{e^{r\Delta t}},\qquad 1-p'=\frac{(1-p)d}{e^{r\Delta t}} \tag{13A.9}$$

The denominator is $e^{r\Delta t}$ because $p$ is risk-neutral. Factor it out of each of the $n$ steps:

$$U_1=\left(e^{rT/n}\right)^n\sum_{j>\alpha}\binom nj(p')^j(1-p')^{n-j}=e^{rT}\Pr\left(J'>\alpha\right),\qquad J'\sim\text{Binomial}(n,p')$$

This has the same form as $U_2$, with $p'$ replacing $p$. We need the expansion of $p'$. Multiply $p=\tfrac12+\frac{r-\sigma^2/2}{2\sigma}h+O(h^3)$ by $ue^{-r\Delta t}=1+\sigma h+O(h^2)$:

$$p'=\frac12+\left(\frac{r-\tfrac12\sigma^2}{2\sigma}+\frac\sigma2\right)h+O(h^2)=\frac12+\frac{r+\tfrac12\sigma^2}{2\sigma}\sqrt{\Delta t}+O(\Delta t)$$

The $O(\Delta t)$ remainder contributes $\sqrt n\cdot O(1/n)\to0$, so

$$p'(1-p')\to\tfrac14,\qquad \sqrt n\left(p'-\tfrac12\right)\to\frac{(r+\tfrac12\sigma^2)\sqrt T}{2\sigma}$$

and by the argument of Step 4

$$U_1\to e^{rT}N\left(\frac{\ln(S_0/K)+(r+\tfrac12\sigma^2)T}{\sigma\sqrt T}\right)=e^{rT}N(d_1) \tag{13A.10}$$

### Appendix Step 6: Combine

$$c=e^{-rT}(S_0U_1-KU_2)\to e^{-rT}\left[S_0e^{rT}N(d_1)-KN(d_2)\right]=\boxed{S_0N(d_1)-Ke^{-rT}N(d_2)}\qquad\blacksquare$$

Also $d_1-d_2=\sigma^2T/(\sigma\sqrt T)=\sigma\sqrt T$, so $d_2=d_1-\sigma\sqrt T$. Put–call parity then gives $p_{\text{put}}=Ke^{-rT}N(-d_2)-S_0N(-d_1)$.

### Watching the Limits Numerically
Call with $S_0=50$, $K=52$, $r=5\%$, $\sigma=30\%$, $T=2$:

| $n$ | $p$ | $p'$ | $\sqrt n(p-\tfrac12)$ | $\sqrt n(p'-\tfrac12)$ | $U_2$ | $e^{-rT}U_1$ | Call price |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.50385 | 0.57046 | 0.01218 | 0.22282 | 0.3865 | 0.5576 | 9.6955 |
| 100 | 0.50118 | 0.52238 | 0.01182 | 0.22381 | 0.4696 | 0.6365 | 9.7265 |
| 1,000 | 0.50037 | 0.50708 | 0.01179 | 0.22391 | 0.4716 | 0.6380 | 9.7104 |
| 10,000 | 0.50012 | 0.50224 | 0.01179 | 0.22392 | 0.4735 | 0.6398 | 9.7088 |
| **Limit** | 0.5 | 0.5 | **0.01179** | **0.22392** | $N(d_2)=$ **0.4725** | $N(d_1)=$ **0.6389** | **9.7086** |

Both probabilities converge to ½, but they do so with *different* $1/\sqrt n$ coefficients. That difference is the whole gap between $d_1$ and $d_2$. Notice also that the individual probabilities $U_2$ and $e^{-rT}U_1$ converge more slowly and unevenly than the price, because each is a digital payoff with a jump at $K$, while the call has only a kink.

### Interpreting $N(d_1)$ and $N(d_2)$
- $N(d_2)$ is the risk-neutral probability of exercise.
- $N(d_1)$ is the probability of exercise under the tilted probabilities $p'$. It is also the call's delta. The next section shows that $p'$ is the *stock-numeraire* measure.

---

## 14. Advanced Quantitative & Practitioner Extensions

*(This section goes beyond Hull's Chapter 13.)*

### 14.1 Change of Measure: $p'$ Is the Stock-Numeraire Measure

**Setup.** A **numeraire** is a positive traded asset used as the unit of account. The risk-neutral measure $\mathbb Q$ uses the bank account $B_t=e^{rt}$. The measure $\mathbb Q^S$ uses the (non-dividend-paying) stock.

**Definition.** On the $n$-step tree, define $\mathbb Q^S$ by the Radon–Nikodym derivative

$$Z_T=\frac{d\mathbb Q^S}{d\mathbb Q}=\frac{S_T/S_0}{B_T/B_0}=\frac{S_T}{S_0e^{rT}}$$

**It is a valid density.** $Z_T>0$, and by (13.4) applied over $n$ steps

$$\mathbb E^{\mathbb Q}[Z_T]=\frac{\mathbb E^{\mathbb Q}[S_T]}{S_0e^{rT}}=\frac{S_0e^{rT}}{S_0e^{rT}}=1$$

**Theorem.** Under $\mathbb Q^S$, moves are independent with up probability $p'=pu/e^{r\Delta t}$, exactly Hull's (13A.9).

*Proof.* Write $Z_T$ as a product of per-step factors:

$$Z_T=\prod_{i=1}^nz_i,\qquad z_i=\begin{cases}u/e^{r\Delta t}&\text{up move}\\ d/e^{r\Delta t}&\text{down move}\end{cases}$$

A particular path $\omega$ with $j$ up moves has

$$\mathbb Q^S(\omega)=Z_T(\omega)\,\mathbb Q(\omega)=\frac{u^jd^{\,n-j}}{e^{rn\Delta t}}\,p^j(1-p)^{n-j}=\left(\frac{pu}{e^{r\Delta t}}\right)^j\left(\frac{(1-p)d}{e^{r\Delta t}}\right)^{n-j}$$

The two bracketed terms sum to

$$p'+(1-p')=\frac{pu+(1-p)d}{e^{r\Delta t}}=\frac{e^{r\Delta t}}{e^{r\Delta t}}=1$$

so they are the up and down probabilities of independent, identical steps. $\blacksquare$

**The pricing formula in each measure.** For any payoff $V_T$,

$$V_0=e^{-rT}\,\mathbb E^{\mathbb Q}[V_T]=S_0\,\mathbb E^{\mathbb Q^S}\left[\frac{V_T}{S_T}\right]$$

Apply this to the two pieces of a call payoff:

$$c=\underbrace{S_0\,\mathbb Q^S(S_T>K)}_{\text{asset-or-nothing: stock numeraire}}-\underbrace{Ke^{-rT}\,\mathbb Q(S_T>K)}_{\text{cash-or-nothing: bank numeraire}}$$

That explains why BSM contains *two* probabilities. Each half of the payoff is priced in the unit that makes it simplest.

**Numerical verification** (Hull's 4% tree, $u=1.1$, $d=0.9$, $p=0.55025$). Per-step factors are $u/e^{0.01}=1.08905$ and $d/e^{0.01}=0.89104$, so $p'=0.55025\times1.08905=0.59925$.

| Terminal node | $\mathbb Q$ probability | $Z_T=S_T/(S_0e^{rT})$ | $\mathbb Q^S$ probability | $\mathbb Q\times Z_T$ |
|---|---:|---:|---:|---:|
| 24.2 | 0.30278 | 1.18604 | 0.35910 | 0.35910 |
| 19.8 | 0.49495 | 0.97040 | 0.48030 | 0.48030 |
| 16.2 | 0.20227 | 0.79396 | 0.16060 | 0.16060 |
| **Sum** | **1.00000** | | **1.00000** | **1.00000** |

The two-step call: $20(0.35910)-21e^{-0.02}(0.30278)=7.1821-6.2324=\mathbf{0.9497}$, the Figure 13.4 value. ✓

**Girsanov in the limit.** To leading order $p'-p=\tfrac12\sigma\sqrt{\Delta t}$. Switching from down to up changes $\ln S$ by $2\sigma\sqrt{\Delta t}$, so the drift of $\ln S$ rises by $\sigma^2$ per year, from $r-\tfrac12\sigma^2$ to $r+\tfrac12\sigma^2$. Volatility is unchanged.

**With a dividend yield $q$,** the numeraire is the stock with dividends reinvested: $p'=pu/e^{(r-q)\Delta t}$ and $Z_T=S_Te^{qT}/(S_0e^{rT})$.

**The real-world link.** By the same logic $d\mathbb Q/d\mathbb P$ equals $p/p^*$ on an up move and $(1-p)/(1-p^*)$ on a down move. In the 10%-return example these are $0.8782$ and $1.2044$. Multiplying by $e^{-r\Delta t}$ gives the **stochastic discount factor**, $0.8694$ up and $1.1924$ down. Money in bad states is worth more, which is how risk aversion enters the price.

### 14.2 Martingales and the Fundamental Theorems of Asset Pricing

**Proposition.** The following are equivalent in a one-step market with a stock and a bank account:

1. There is no arbitrage.
2. $d<e^{r\Delta t}<u$.
3. $p=\dfrac{e^{r\Delta t}-d}{u-d}\in(0,1)$.
4. There is a measure $\mathbb Q$, giving positive probability to both states, under which $S_te^{-rt}$ is a martingale.

*Proof.*

- **(1) ⇒ (2).** If $e^{r\Delta t}\le d$, borrow $S_0$ and buy the stock. The payoff is $S_0(d-e^{r\Delta t})\ge0$ in the down state and strictly positive in the up state: an arbitrage. If $e^{r\Delta t}\ge u$, short the stock and lend the proceeds. The payoff is $S_0(e^{r\Delta t}-u)\ge0$ in the up state and strictly positive in the down state.
- **(2) ⇔ (3).** $p>0\iff e^{r\Delta t}>d$, and $1-p=\dfrac{u-e^{r\Delta t}}{u-d}>0\iff e^{r\Delta t}<u$.
- **(3) ⇔ (4).** The martingale condition is $\mathbb E^{\mathbb Q}[S_{t+\Delta t}e^{-r(t+\Delta t)}\mid\mathcal F_t]=S_te^{-rt}$, that is, $\pi u+(1-\pi)d=e^{r\Delta t}$ for the up probability $\pi$. This linear equation has the unique solution $\pi=p$. It gives both states positive probability exactly when $p\in(0,1)$.
- **(4) ⇒ (1).** A zero-cost portfolio has discounted value with $\mathbb Q$-mean zero. If its payoff is never negative and sometimes positive, the mean would be positive, a contradiction. $\blacksquare$

Applying the result at every node extends it to multi-step trees: self-financing gains discounted at $r$ are sums of martingale increments, so they too have mean zero.

**The two theorems (finite discrete time).**

| Theorem | Statement | In the binomial tree |
|---|---|---|
| **First FTAP** | No arbitrage $\iff$ at least one equivalent martingale measure (EMM) exists | $d<e^{r\Delta t}<u$ |
| **Second FTAP** | An arbitrage-free market is complete $\iff$ the EMM is *unique* | Two assets span two states, so $p$ is unique |

**Why trinomial trees are incomplete.** With three outcomes per step and only stock and cash, replication means solving three equations in two unknowns. On the pricing side there are three probabilities but only two conditions (sum to 1, and the mean). One degree of freedom remains.

*Example.* Take $S_0=20$, outcomes $22,\,20,\,18$, $r=4\%$, 3 months, and the call with $K=21$. The martingale condition is $2(\pi_u-\pi_d)=20(e^{0.01}-1)$, so $\pi_u-\pi_d=0.1005$. Any $\pi_u\in(0.1005,\,0.5503)$ keeps all three probabilities positive. The call is worth $e^{-0.01}\pi_u$, so no-arbitrage only bounds its price:

$$0.0995<c<0.5448$$

The upper end is the binomial value, where the middle state receives zero weight. To get a single price you must either

1. **add a traded asset**, for example another liquid option, whose market price pins down the remaining degree of freedom, or
2. **choose a measure**, as numerical trinomial trees do by matching the *variance* $\sigma^2\Delta t$. That works because the trinomial tree is then only a numerical approximation to a continuous-time model that is itself complete.

### 14.3 Alternative Trees and Convergence Fixes

**(a) Jarrow–Rudd (JR), equal probabilities**

$$p=\tfrac12,\qquad u=e^{(r-q-\frac12\sigma^2)\Delta t+\sigma\sqrt{\Delta t}},\qquad d=e^{(r-q-\frac12\sigma^2)\Delta t-\sigma\sqrt{\Delta t}}$$

The drift sits in the nodes and the probabilities are always valid. One subtlety: with $p$ exactly ½ the martingale condition holds only approximately,

$$\tfrac12(u+d)=e^{(r-q-\frac12\sigma^2)\Delta t}\cosh(\sigma\sqrt{\Delta t})=e^{(r-q)\Delta t}\left[1-\tfrac1{12}\sigma^4\Delta t^2+\cdots\right]$$

For $\sigma=30\%$, $r=5\%$, $\Delta t=0.4$ this is $1.020092$ against $1.020201$. To remove the discrepancy, keep these $u,d$ and use $p=(e^{(r-q)\Delta t}-d)/(u-d)$, the "risk-neutral JR" tree. Also, $ud\neq1$, so the middle nodes drift away from $S_0$.

**(b) Tian (1993), matching three moments.** Require the first three moments of $S_{t+\Delta t}/S_t$ to equal their lognormal values. With $M=e^{(r-q)\Delta t}$ and $V=e^{\sigma^2\Delta t}$:

$$pu+(1-p)d=M,\qquad pu^2+(1-p)d^2=M^2V,\qquad pu^3+(1-p)d^3=M^3V^3$$

$$u,d=\tfrac12MV\left(V+1\pm\sqrt{V^2+2V-3}\right),\qquad p=\frac{M-d}{u-d}$$

For the five-step example ($\Delta t=0.4$): $u=1.2804$, $d=0.8736$, $p=0.3604$, and the three moments equal $1.02020$, $1.07896$, $1.18294$ as required. For comparison, CRR's third moment is $1.17318$.

**(c) Leisen–Reimer (LR, 1996), centering the strike.** The Appendix showed that a tree approximates $N(d_1)$ and $N(d_2)$ by binomial probabilities. LR run this *backward*: choose $p$ and $p'$ so that the binomial tail probabilities are extremely close to $N(d_2)$ and $N(d_1)$. The Peizer–Pratt (method 2) inversion, for **odd** $n$, is

$$h(z)=\frac12+\frac{\text{sign}(z)}2\sqrt{1-\exp\left[-\left(\frac z{n+\frac13+\frac{0.1}{n+1}}\right)^2\left(n+\frac16\right)\right]}$$

$$p=h(d_2),\qquad p'=h(d_1),\qquad u=e^{(r-q)\Delta t}\,\frac{p'}p,\qquad d=\frac{e^{(r-q)\Delta t}-pu}{1-p}$$

The expression for $u$ is just $p'=pu/e^{(r-q)\Delta t}$ from Section 14.1 solved for $u$. Because $d_1$ and $d_2$ contain $K$, the tree adapts to the strike: $K$ falls near the center of the terminal grid, between the two middle nodes, for every odd $n$. The kink's relative position stays put and the sawtooth disappears.

For the example put with $n=5$: $p=0.4854$, $p'=0.5751$, $u=1.2087$, $d=0.8424$. The two middle terminal prices are $43.67$ and $62.66$, straddling $K=52$.

For European options the error falls like $n^{-2}$. The table below confirms it: $n^2\times\text{error}$ is $-0.37$, $-0.38$ and $-0.38$ at $n=25$, $51$ and $101$.

**(d) Black–Scholes smoothing (BBS).** At the penultimate step $n-1$, replace the one-step tree value by the Black–Scholes–Merton value for an option with life $\Delta t$ (for an American option, take the maximum with intrinsic value). This smooths the kink before it can cause oscillation. The remaining error is a smooth $O(1/n)$.

**(e) Richardson extrapolation.** If the error is smooth, $P(n)\approx P+c/n$, then two trees eliminate $c$:

$$P\approx2P(n)-P(n/2)$$

For a method of order $n^{-2}$ with sizes $n_1<n_2$, use $P\approx\dfrac{n_2^2P(n_2)-n_1^2P(n_1)}{n_2^2-n_1^2}$.

> **Do not extrapolate raw CRR prices.** The sawtooth is not of the form $c/n$ with constant $c$, so extrapolation can make matters worse. For the example put with $n=10$, $2P(10)-P(5)$ has an error of $-0.3512$, while $P(10)$ alone has an error of only $-0.0131$. Smooth first (BBS), then extrapolate (the combination is called **BBSR**).

**Comparison: error against the BSM value 6.7601** (European put, $S_0=50$, $K=52$, $r=5\%$, $\sigma=30\%$, $T=2$)

| $n$ | CRR | JR | Tian | BBS | LR (odd $n$) |
|---:|---:|---:|---:|---:|---:|
| 5 | $+0.3250$ | $+0.3593$ | $-0.1724$ | $+0.0773$ | $-0.011998$ |
| 11 | $+0.1285$ | $+0.1521$ | $+0.1210$ | $+0.0401$ | $-0.002829$ |
| 25 | $+0.0374$ | $+0.0561$ | $-0.0555$ | $+0.0188$ | $-0.000588$ |
| 51 | $+0.0012$ | $+0.0179$ | $+0.0268$ | $+0.0095$ | $-0.000146$ |
| 101 | $-0.0160$ | $-0.0002$ | $+0.0099$ | $+0.0049$ | $-0.000038$ |

BBSR errors at $n=20$, $50$ and $100$ are $+0.0009$, $+0.0002$ and $-0.00005$.

**Reading the table**

- CRR, JR and Tian all oscillate. Matching an extra moment does not cure the kink problem. An isolated tiny error, such as JR at 101, is luck.
- BBS is smooth and halves when $n$ doubles.
- LR with 25 steps beats CRR with 500 (error $-0.0033$).

**American options are harder.** The early-exercise boundary introduces its own $O(1/n)$ error, so LR loses its second-order rate. For the American version (benchmark 7.4722), LR errors at $n=25$, $51$, $101$ are $-0.0273$, $-0.0124$, $-0.0053$: smooth, but only first order. BBSR gives $+0.0042$ at $n=50$ and $+0.0012$ at $n=100$.

A simple alternative is the **control variate** technique (Hull, Chapter 21): add the known European error back to the American price. With 50 CRR steps, $7.4969+(6.7601-6.7872)=7.4698$, reducing the error from $+0.0247$ to $-0.0024$.

### 14.4 Greeks Directly from the Tree
With a CRR tree the first three time slices give the main Greeks at no extra cost.

**Delta** (from step 1):

$$\Delta_{0,0}=\frac{f_{1,1}-f_{1,0}}{S_0u-S_0d}$$

**Gamma** (from step 2). Compute two deltas and divide by the distance between the midpoints they refer to:

$$\Gamma=\frac{\dfrac{f_{2,2}-f_{2,1}}{S_0u^2-S_0}-\dfrac{f_{2,1}-f_{2,0}}{S_0-S_0d^2}}{\tfrac12\left(S_0u^2-S_0d^2\right)}$$

**Theta** (from steps 0 and 2):

$$\Theta=\frac{f_{2,1}-f_{0,0}}{2\Delta t}$$

**Subtleties**

- **What $\Delta_{0,0}$ really measures.** As a *hedge ratio inside the model* it is exact at time 0. As an *estimate of the partial derivative* $\partial f/\partial S$, it uses option values at time $\Delta t$, not time 0, so it carries an $O(\Delta t)$ timing error. The gamma estimate likewise refers to time $2\Delta t$.
- **The centered fix.** Start the tree two steps early, at time $-2\Delta t$, with root $S_0$. At time 0 there are then three nodes, $S_0u^2$, $S_0$, $S_0d^2$, and finite differences across them give delta and gamma *at time 0*.
- **Why theta skips to step 2.** Theta is a change in value with the stock price held fixed. In a CRR tree $ud=1$, so node $(2,1)$ has price exactly $S_0$. No node at step 1 does. Hence the time difference is $2\Delta t$.
- **Trees with $ud\ne1$ (JR, Tian, LR).** Node $(2,1)$ is no longer at $S_0$. Correct with a Taylor expansion, with $\delta=S_{2,1}-S_0$: $\Theta\approx\left(f_{2,1}-f_{0,0}-\Delta\,\delta-\tfrac12\Gamma\,\delta^2\right)/(2\Delta t)$.
- **Vega and rho** cannot be read from one tree. Rebuild it with a bumped $\sigma$ or $r$, keeping $n$ fixed so that the oscillation error largely cancels.

**Python verification on Hull's Figure 13.10 option** (standard library only):

```python
from math import exp, sqrt

def crr(S, K, r, sigma, T, n, kind="put", american=False, b=None):
    """CRR tree. b = cost of carry: r (stock), r-q (index), r-rf (FX), 0 (futures)."""
    b = r if b is None else b
    dt = T / n
    u = exp(sigma * sqrt(dt)); d = 1 / u
    p = (exp(b * dt) - d) / (u - d)
    assert 0 < p < 1, "time step too large"
    sign = 1 if kind == "call" else -1
    stock = lambda i, j: S * u ** (2 * j - i)
    payoff = lambda s: max(sign * (s - K), 0.0)
    f = [payoff(stock(n, j)) for j in range(n + 1)]
    early = {n: f} if n <= 2 else {}
    for i in range(n - 1, -1, -1):
        f = [exp(-r * dt) * (p * f[j + 1] + (1 - p) * f[j]) for j in range(i + 1)]
        if american:
            f = [max(v, payoff(stock(i, j))) for j, v in enumerate(f)]
        if i <= 2:
            early[i] = f
    f0, f1, f2 = early[0], early[1], early[2]
    delta = (f1[1] - f1[0]) / (stock(1, 1) - stock(1, 0))
    d_up = (f2[2] - f2[1]) / (stock(2, 2) - stock(2, 1))
    d_dn = (f2[1] - f2[0]) / (stock(2, 1) - stock(2, 0))
    gamma = (d_up - d_dn) / (0.5 * (stock(2, 2) - stock(2, 0)))
    theta = (f2[1] - f0[0]) / (2 * dt)
    return f0[0], delta, gamma, theta

for n in (2, 5, 50, 500):
    for american in (True, False):
        out = crr(50, 52, 0.05, 0.30, 2, n, "put", american)
        print(n, "Amer" if american else "Euro", *(f"{x:.4f}" for x in out))
```

Output, arranged as a table:

| Put | $n$ | Price | $\Delta$ | $\Gamma$ | $\Theta$ (per year) |
|---|---:|---:|---:|---:|---:|
| American | 2 | 7.4284 | $-0.4606$ | 0.0299 | $-2.7142$ |
| American | 5 | 7.6709 | $-0.4240$ | 0.0242 | $-1.2710$ |
| American | 50 | 7.4969 | $-0.4190$ | 0.0228 | $-1.1375$ |
| American | 500 | 7.4710 | $-0.4191$ | 0.0227 | $-1.1365$ |
| European | 2 | 6.2457 | $-0.3773$ | 0.0299 | $-2.1229$ |
| European | 5 | 7.0851 | $-0.3731$ | 0.0190 | $-0.8410$ |
| European | 50 | 6.7872 | $-0.3620$ | 0.0178 | $-0.7563$ |
| European | 500 | 6.7569 | $-0.3613$ | 0.0177 | $-0.7482$ |
| **European, BSM closed form** | – | **6.7601** | $\mathbf{-0.3611}$ | **0.0177** | $\mathbf{-0.7454}$ |

**Worked by hand for $n=2$, American:** $\Delta=(0.9327-14.9591)/(67.4929-37.0409)=-0.4606$; the step-2 deltas are $-0.0487$ and $-1.0000$; $\Gamma=0.9513/31.8326=0.0299$; $\Theta=(2-7.4284)/2=-2.7142$.

**Consistency check with the BSM differential equation** (Chapter 15), $\Theta+rS\Delta+\tfrac12\sigma^2S^2\Gamma=rf$. For the 500-step European put the left side is $0.3379$ and $rf=0.3378$. ✓

### 14.5 The Real-World Expected Return of an Option

**Elasticity (leverage).** $\Omega=\dfrac{\Delta S}f$ is the percentage change in the option price per 1% change in the stock price. It is also the fraction of the replicating portfolio held in stock.

**Discrete-time result (exact in the tree).** Let $R_S$ and $R_{\text{opt}}$ be real-world *gross* expected returns over one step. From Section 3.3 with $f=\Delta S+B$:

$$R_{\text{opt}}=\frac{\Delta S\,R_S+(f-\Delta S)e^{r\Delta t}}f\quad\Longrightarrow\quad\boxed{R_{\text{opt}}-e^{r\Delta t}=\Omega\left(R_S-e^{r\Delta t}\right)}$$

**Continuous-time result.** Let $dS=\mu_SS\,dt+\sigma S\,dz$. By Itô's lemma (Chapter 14) the drift of $f(S,t)$ is

$$\mu_{\text{opt}}f=\frac{\partial f}{\partial t}+\mu_SS\frac{\partial f}{\partial S}+\tfrac12\sigma^2S^2\frac{\partial^2f}{\partial S^2}$$

The Black–Scholes–Merton equation is the same expression with $\mu_S$ and $\mu_{\text{opt}}$ replaced by $r$. Subtract it:

$$(\mu_{\text{opt}}-r)f=(\mu_S-r)S\Delta\quad\Longrightarrow\quad\boxed{\mu_{\text{opt}}-r=\Omega(\mu_S-r)}\qquad\blacksquare$$

Volatility scales the same way, $\sigma_{\text{opt}}=|\Omega|\sigma$. A long call therefore has the same Sharpe ratio as the stock, and a long put has minus that Sharpe ratio. This is the CAPM result $\beta_{\text{opt}}=\Omega\,\beta_S$ in another form.

**Applied to Figure 13.1** ($\mu_S=10\%$, $r=4\%$, quarterly step, $R_S-e^{r\Delta t}=e^{0.025}-e^{0.01}=0.015265$):

| | Call ($K=21$) | Put ($K=21$) |
|---|---:|---:|
| Price $f$ | 0.5448 | 1.3358 |
| $\Delta$ | $+0.25$ | $-0.75$ |
| $\Omega=20\Delta/f$ | $+9.178$ | $-11.229$ |
| $R_{\text{opt}}=e^{0.01}+0.015265\,\Omega$ | 1.1502 | 0.8386 |
| $\mu_{\text{opt}}=4\ln R_{\text{opt}}$ | $\mathbf{+55.96\%}$ | $\mathbf{-70.39\%}$ |

**Signs and sizes (assuming $\mu_S>r$)**

- **Calls.** The synthetic call borrows ($B\le0$), so $\Delta S\ge f$ and $\Omega\ge1$. Hence $\mu_{\text{call}}\ge\mu_S>r$. The premium is largest for out-of-the-money, short-dated calls, where $f$ is small relative to $\Delta S$.
- **Puts.** $\Delta<0$ makes $\Omega<0$, so $\mu_{\text{put}}<r$. When $|\Omega|$ is large the expected return is negative.
- **Why anyone buys an asset with a negative expected return.** A put pays off when the market is down and money is most valuable. It is insurance, and insurance has a negative expected return for the buyer.
- **If $\mu_S<r$** (a negative-beta stock) both conclusions reverse.

**A single real-world discount rate generally does not exist.** $\Omega$ changes from node to node, and the correct rate changes with it. For the European put of Figure 13.7 with $\mu_S=10\%$:

| Node | $\Omega$ | One-step real-world rate |
|---|---:|---:|
| A (50) | $-4.800$ | $-23.25\%$ |
| B (60) | $-7.068$ | $-40.00\%$ |
| C (40) | $-4.227$ | $-19.42\%$ |

Real-world valuation would need a different discount rate at every node. Risk-neutral valuation needs one, $r$. (The two-step call of Figure 13.4 is an exception: it pays in only one terminal node, and its rate is 55.96% at both A and B.)

---

## 15. Complete Worked Solutions to All Practice Questions (13.1–13.21)

*The chapter contains 21 practice questions and no separate "Further Questions" section. All values below were computed at full precision; intermediate figures are rounded for display.*

---

### Question 13.1
**Problem:** $S_0=\$100$. Over each of the next two 6-month periods the price moves up 10% or down 10%. $r=8\%$ (continuous). Value a 1-year European call with $K=\$100$.

**Solution:** $u=1.1$, $d=0.9$, $\Delta t=0.5$.

$$p=\frac{e^{0.08\times0.5}-0.9}{1.1-0.9}=\frac{1.040811-0.9}{0.2}=0.7041$$

| Node | Stock | Call |
|---|---:|---:|
| $uu$ | 121 | 21 |
| $ud$ | 99 | 0 |
| $dd$ | 81 | 0 |
| $u$ | 110 | $e^{-0.04}(0.7041\times21)=14.2054$ |
| $d$ | 90 | 0 |
| Root | 100 | $e^{-0.04}(0.7041\times14.2054)=9.6092$ |

**Direct check:** $e^{-0.08}(0.7041^2\times21)=9.6092$. ✓

**Answer: \$9.61**

---

### Question 13.2
**Problem:** For the situation in 13.1, value a 1-year European put with $K=\$100$ and verify put–call parity.

**Solution:** Payoffs are $0$, $1$ and $19$, with $1-p=0.2959$.

- Up node (110): $e^{-0.04}(0.7041\times0+0.2959\times1)=0.2843$
- Down node (90): $e^{-0.04}(0.7041\times1+0.2959\times19)=6.0789$
- Root: $e^{-0.04}(0.7041\times0.2843+0.2959\times6.0789)=1.9208$

**Put–call parity:**

$$c+Ke^{-rT}=9.6092+100e^{-0.08}=9.6092+92.3116=101.9208$$

$$p+S_0=1.9208+100=101.9208\ \checkmark$$

**Answer: \$1.92**

---

### Question 13.3
**Problem:** Explain why, with a two-step tree, it is not possible to set up a position in the stock and the option that remains riskless for the whole life of the option.

**Solution:** A riskless position needs $\Delta$ shares per option shorted, where $\Delta$ is the ratio of option-price change to stock-price change *over the next step*. That ratio differs between the first step and the second, and in the second step it depends on which way the stock moved.

In Figure 13.4 delta is $0.4358$ initially, then $0.7273$ after an up move or $0$ after a down move. No single fixed holding equals all three. A holding of $0.4358$ is riskless for the first three months only.

What *is* possible is a **dynamically adjusted** position that is riskless over each step in turn. The rebalancing is self-financing (Section 7.3), which is why the option can still be priced exactly.

---

### Question 13.4
**Problem:** $S_0=\$50$; in 2 months it will be \$53 or \$48. $r=10\%$ (continuous). Value a 2-month European call with $K=\$49$ using no-arbitrage arguments.

**Solution:** Payoffs are \$4 (at 53) and \$0 (at 48). Hold $\Delta$ shares and short one call:

$$53\Delta-4=48\Delta\quad\Longrightarrow\quad\Delta=0.8$$

Terminal value in both states: $48\times0.8=38.4$ (and $53\times0.8-4=38.4$). The portfolio is riskless, so

$$50(0.8)-f=38.4e^{-0.10\times2/12}=37.7653\quad\Longrightarrow\quad f=40-37.7653=2.2347$$

**Risk-neutral check:** $p=\dfrac{e^{0.016667}-0.96}{1.06-0.96}=0.5681$, and $e^{-0.016667}(0.5681\times4)=2.2347$. ✓

**Answer: \$2.23**

---

### Question 13.5
**Problem:** $S_0=\$80$; in 4 months it will be \$75 or \$85. $r=5\%$ (continuous). Value a 4-month European put with $K=\$80$ using no-arbitrage arguments.

**Solution:** Payoffs are \$5 (at 75) and \$0 (at 85). The put delta is negative, so think of the riskless portfolio as *long* shares and *long* one put. With $x$ shares:

$$75x+5=85x\quad\Longrightarrow\quad x=0.5\quad(\text{that is, }\Delta=-0.5)$$

Terminal value in both states: $85\times0.5=42.5$. Hence

$$80(0.5)+f=42.5e^{-0.05\times4/12}=41.7975\quad\Longrightarrow\quad f=1.7975$$

**Risk-neutral check:** $p=\dfrac{e^{0.016667}-0.9375}{1.0625-0.9375}=0.6345$, and $e^{-0.016667}(0.3655\times5)=1.7975$. ✓

**Answer: \$1.80**

---

### Question 13.6
**Problem:** $S_0=\$40$; in 3 months it will be \$45 or \$35. $r=8\%$ per annum **with quarterly compounding**. Value a 3-month European put with $K=\$40$. Verify that no-arbitrage and risk-neutral arguments agree.

**Solution:** Quarterly compounding means the growth factor over the 3 months is exactly $1+0.08/4=1.02$. Do not use $e^{0.02}$.

**No-arbitrage.** Payoffs are \$5 (at 35) and \$0 (at 45). Long $x$ shares and long one put:

$$35x+5=45x\quad\Longrightarrow\quad x=0.5,\quad\text{terminal value}=22.5$$

$$40(0.5)+f=\frac{22.5}{1.02}=22.0588\quad\Longrightarrow\quad f=2.0588$$

**Risk-neutral.**

$$45p+35(1-p)=40\times1.02=40.8\quad\Longrightarrow\quad p=0.58$$

$$f=\frac{0.58\times0+0.42\times5}{1.02}=\frac{2.10}{1.02}=2.0588\ \checkmark$$

**Answer: \$2.06**

---

### Question 13.7
**Problem:** $S_0=\$50$. Over each of two 3-month periods the price rises 6% or falls 5%. $r=5\%$ (continuous). Value a 6-month European call with $K=\$51$.

**Solution:** $u=1.06$, $d=0.95$, $\Delta t=0.25$.

$$p=\frac{e^{0.0125}-0.95}{1.06-0.95}=0.5689$$

Terminal prices: $56.18$, $50.35$, $45.125$. Call payoffs: $5.18$, $0$, $0$.

- Up node (53): $e^{-0.0125}(0.5689\times5.18)=2.9103$
- Down node (47.5): $0$
- Root: $e^{-0.0125}(0.5689\times2.9103)=1.6351$

**Answer: \$1.64** (exactly 1.6351, so \$1.635 to three decimals)

---

### Question 13.8
**Problem:** For the situation in 13.7, value a 6-month European put with $K=\$51$. Verify put–call parity. If the put were American, would it ever be optimal to exercise early?

**Solution:** Put payoffs: $0$, $0.65$, $5.875$, with $1-p=0.4311$.

- Up node (53): $e^{-0.0125}(0.4311\times0.65)=0.2767$
- Down node (47.5): $e^{-0.0125}(0.5689\times0.65+0.4311\times5.875)=2.8665$
- Root: $e^{-0.0125}(0.5689\times0.2767+0.4311\times2.8665)=1.3759$

**European put: \$1.38**

**Put–call parity:**

$$c+Ke^{-rT}=1.6351+51e^{-0.025}=1.6351+49.7408=51.3759$$

$$p+S_0=1.3759+50=51.3759\ \checkmark$$

**American version:**

| Node | Stock | Continuation | Exercise | Decision |
|---|---:|---:|---:|---|
| Up | 53.0 | 0.2767 | $-2.0$ | Hold |
| Down | 47.5 | 2.8665 | **3.5** | **Exercise** |
| Root | 50.0 | 1.6456 | 1.0 | Hold |

**Yes.** Early exercise is optimal at the down node after 3 months. The American put is worth $e^{-0.0125}(0.5689\times0.2767+0.4311\times3.5)=\mathbf{\$1.65}$, an early-exercise premium of $1.6456-1.3759=0.2697$.

---

### Question 13.9
**Problem:** $S_0=\$25$; in 2 months it will be \$23 or \$27. $r=10\%$ (continuous). Value a derivative that pays $S_T^2$ in 2 months.

**Solution:** Payoffs are $27^2=729$ and $23^2=529$.

**No-arbitrage:**

$$27\Delta-729=23\Delta-529\quad\Longrightarrow\quad\Delta=\frac{200}4=50$$

The portfolio (long 50 shares, short one derivative) is worth $27(50)-729=621$ in both states, so

$$25(50)-f=621e^{-0.10\times2/12}=610.7357\quad\Longrightarrow\quad f=1{,}250-610.7357=639.2643$$

**Risk-neutral check:** $p=\dfrac{25e^{0.016667}-23}{4}=0.6050$, and $e^{-0.016667}(0.6050\times729+0.3950\times529)=639.26$. ✓

**Answer: \$639.26.** This exceeds $S_0^2=625$, as a convex payoff should. The method works for any payoff, not only calls and puts.

---

### Question 13.10
**Problem:** Calculate $u$, $d$ and $p$ for a tree on a foreign currency: step size 1 month, domestic rate 5%, foreign rate 8%, volatility 12%.

**Solution:** $\Delta t=1/12=0.08333$.

$$u=e^{0.12\sqrt{1/12}}=1.0352,\qquad d=\frac1u=0.9660$$

$$a=e^{(0.05-0.08)/12}=0.9975,\qquad p=\frac{0.9975-0.9660}{1.0352-0.9660}=0.4553$$

**Answer:** $u=1.0352$, $d=0.9660$, $p=0.4553$. The probability is below ½ because the currency's risk-neutral drift, $r-r_f=-3\%$, is negative.

---

### Question 13.11
**Problem:** $S_0=\$78$, $\sigma=30\%$, $r=3\%$, no dividends. Find $u,d,p$ for a 2-month step. Value a 4-month European call with $K=\$80$ on a two-step tree. A trader sells 1,000 options (10 contracts). What stock position hedges the trader at the time of the trade?

**Solution:** $\Delta t=1/6$.

$$u=e^{0.30\sqrt{1/6}}=1.1303,\quad d=0.8847,\quad p=\frac{e^{0.005}-0.8847}{1.1303-0.8847}=0.4898$$

| Node | Stock | Call |
|---|---:|---:|
| $uu$ | 99.65 | 19.6494 |
| $ud$ | 78.00 | 0 |
| $dd$ | 61.05 | 0 |
| $u$ | 88.16 | $e^{-0.005}(0.4898\times19.6494)=9.5769$ |
| $d$ | 69.01 | 0 |
| Root | 78.00 | $e^{-0.005}(0.4898\times9.5769)=4.6677$ |

**Hedge:**

$$\Delta=\frac{9.5769-0}{88.1626-69.0088}=0.5000$$

**Answer:** $u=1.1303$, $d=0.8847$, $p=0.4898$; option value **\$4.67**. The trader is short 1,000 calls and should **buy 500 shares**. The hedge must be rebalanced after 2 months.

---

### Question 13.12
**Problem:** Index at 1,500, $\sigma=18\%$, $r=4\%$, $q=2.5\%$. Find $u,d,p$ for a 6-month step. Value a 12-month American put with $K=1{,}480$ on a two-step tree.

**Solution:** $\Delta t=0.5$.

$$u=e^{0.18\sqrt{0.5}}=1.1357,\quad d=0.8805,\quad a=e^{(0.04-0.025)\times0.5}=1.0075,\quad p=\frac{1.0075-0.8805}{1.1357-0.8805}=0.4977$$

The discount factor per step is $e^{-0.02}=0.9802$.

| Node | Index | Continuation | Exercise | Value |
|---|---:|---:|---:|---:|
| $uu$ | 1,934.84 | – | $-454.84$ | 0 |
| $ud$ | 1,500.00 | – | $-20.00$ | 0 |
| $dd$ | 1,162.89 | – | 317.11 | 317.11 |
| $u$ | 1,703.60 | 0 | $-223.60$ | 0 |
| $d$ | 1,320.73 | 156.13 | **159.27** | **159.27 (exercise)** |
| Root | 1,500.00 | 78.41 | $-20.00$ | **78.41** |

Root: $0.9802\times0.5023\times159.27=78.41$.

**Answer:** $u=1.1357$, $d=0.8805$, $p=0.4977$; option value **78.41**. (The European put would be worth 76.87.)

---

### Question 13.13
**Problem:** Commodity futures price \$90, $\sigma=28\%$, $r=3\%$. Use a three-step tree to value (a) a 9-month American call and (b) a 9-month American put, both with $K=\$93$.

**Solution:** $\Delta t=0.25$ and, for futures, $a=1$.

$$u=e^{0.28\sqrt{0.25}}=1.1503,\quad d=0.8694,\quad p=\frac{1-0.8694}{1.1503-0.8694}=0.4651$$

The discount factor per step is $e^{-0.0075}=0.9925$.

| Node | Futures | (a) Call: continue | Call: exercise | **Call value** | (b) Put: continue | Put: exercise | **Put value** |
|---|---:|---:|---:|---:|---:|---:|---:|
| $(3,3)$ | 136.98 | – | 43.98 | 43.98 | – | $-43.98$ | 0 |
| $(3,2)$ | 103.52 | – | 10.52 | 10.52 | – | $-10.52$ | 0 |
| $(3,1)$ | 78.24 | – | $-14.76$ | 0 | – | 14.76 | 14.76 |
| $(3,0)$ | 59.13 | – | $-33.87$ | 0 | – | 33.87 | 33.87 |
| $(2,2)$ | 119.08 | 25.89 | **26.08** | **26.08 (ex.)** | 0 | $-26.08$ | 0 |
| $(2,1)$ | 90.00 | 4.86 | $-3.00$ | 4.86 | 7.84 | 3.00 | 7.84 |
| $(2,0)$ | 68.02 | 0 | $-24.98$ | 0 | 24.79 | **24.98** | **24.98 (ex.)** |
| $(1,1)$ | 103.52 | 14.62 | 10.52 | 14.62 | 4.16 | $-10.52$ | 4.16 |
| $(1,0)$ | 78.24 | 2.24 | $-14.76$ | 2.24 | 16.88 | 14.76 | 16.88 |
| $(0,0)$ | 90.00 | 7.94 | $-3.00$ | **7.94** | 10.88 | 3.00 | **10.88** |

**Answer:** (a) **\$7.94**; (b) **\$10.88**. Both are exercised early after 6 months if the contract is deep in the money. The European values are 7.90 and 10.83, and their difference satisfies futures put–call parity: $10.8298-7.8965=2.9333=(93-90)e^{-0.0225}$. ✓

---

### Question 13.14
**Problem:** Biotech stock at \$140, $\sigma=25\%$, $r=4\%$, 3-month step. Find (a) the percentage up movement, (b) the percentage down movement, (c) the risk-neutral up probability, (d) the risk-neutral down probability. Then value a 6-month European call and put with $K=\$150$ on a two-step tree.

**Solution:** $\Delta t=0.25$.

- **(a)** $u=e^{0.25\sqrt{0.25}}=e^{0.125}=1.1331$: an up movement of **13.31%**
- **(b)** $d=1/u=0.8825$: a down movement of **11.75%**
- **(c)** $p=\dfrac{e^{0.01}-0.8825}{1.1331-0.8825}=\mathbf{0.5089}$
- **(d)** $1-p=\mathbf{0.4911}$

| Node | Stock | Call | Put |
|---|---:|---:|---:|
| $uu$ | 179.76 | 29.7636 | 0 |
| $ud$ | 140.00 | 0 | 10.0000 |
| $dd$ | 109.03 | 0 | 40.9679 |
| $u$ | 158.64 | 14.9956 | 4.8623 |
| $d$ | 123.55 | 0 | 24.9579 |
| Root | 140.00 | **7.5551** | **14.5849** |

**Parity check:** $7.5551+150e^{-0.02}=7.5551+147.0298=154.5849$ and $14.5849+140=154.5849$. ✓

**Answer: call \$7.56, put \$14.58**

---

### Question 13.15
**Problem:** In 13.14, a trader sells 10,000 European calls. How many shares are needed to hedge in the first and second 3-month periods? For the second, consider both the up and down cases.

**Solution:** Compute delta at each node and multiply by 10,000.

| Period | Stock | Delta | Shares to hold | Trade at start of period |
|---|---:|---|---:|---|
| First | 140.00 | $\frac{14.9956-0}{158.6408-123.5496}=0.4273$ | **4,273** | Buy 4,273 |
| Second, after up | 158.64 | $\frac{29.7636-0}{179.7636-140}=0.7485$ | **7,485** | Buy 3,212 more |
| Second, after down | 123.55 | $\frac{0-0}{140-109.0321}=0$ | **0** | Sell all 4,273 |

After a down move the call cannot finish in the money on this tree, so no hedge is needed.

---

### Question 13.16
**Problem:** $S_0=\$50$; in 6 months it will be \$60 or \$42. $r=12\%$ (continuous). Value a 6-month European call with $K=\$48$. Verify that no-arbitrage and risk-neutral arguments agree.

**Solution:** Payoffs are \$12 and \$0.

**No-arbitrage:**

$$60\Delta-12=42\Delta\quad\Longrightarrow\quad\Delta=0.6667,\quad\text{terminal value}=42\times0.6667=28$$

$$50(0.6667)-f=28e^{-0.12\times0.5}=26.3694\quad\Longrightarrow\quad f=33.3333-26.3694=6.9639$$

**Risk-neutral:**

$$60p+42(1-p)=50e^{0.06}=53.0918\quad\Longrightarrow\quad p=0.6162$$

$$f=e^{-0.06}(0.6162\times12)=6.9639\ \checkmark$$

**Answer: \$6.96**

---

### Question 13.17
**Problem:** $S_0=\$40$. Over each of two 3-month periods the price moves up 10% or down 10%. $r=12\%$ (continuous). Value a 6-month put with $K=\$42$ that is (a) European, (b) American.

**Solution:** $u=1.1$, $d=0.9$, $\Delta t=0.25$.

$$p=\frac{e^{0.03}-0.9}{0.2}=0.6523,\qquad1-p=0.3477$$

Terminal prices: $48.4$, $39.6$, $32.4$. Put payoffs: $0$, $2.4$, $9.6$.

| Node | Stock | European value | Exercise | American value |
|---|---:|---:|---:|---:|
| $u$ | 44 | $e^{-0.03}(0.3477\times2.4)=0.8099$ | $-2$ | 0.8099 |
| $d$ | 36 | $e^{-0.03}(0.6523\times2.4+0.3477\times9.6)=4.7587$ | **6** | **6.0000 (exercise)** |
| Root | 40 | **2.1185** | 2 | $e^{-0.03}(0.6523\times0.8099+0.3477\times6)=\mathbf{2.5374}$ |

At the root, continuation (2.5374) exceeds exercise (2), so the American put is held.

**Answer:** (a) **\$2.12**; (b) **\$2.54**

---

### Question 13.18
**Problem:** Using trial and error, estimate how high the strike in 13.17 must be for immediate exercise to be optimal.

**Solution:** Immediate exercise is optimal when $K-40$ is at least the continuation value at the root.

| $K$ | Continuation value | Exercise value $K-40$ | Exercise now? |
|---:|---:|---:|---|
| 42.0 | 2.5374 | 2.0 | No |
| 43.0 | 3.0884 | 3.0 | No |
| 43.1 | 3.1435 | 3.1 | No |
| **43.2** | **3.1986** | **3.2** | **Yes** |
| 43.3 | 3.2537 | 3.3 | Yes |
| 44.0 | 3.6395 | 4.0 | Yes |

**Exact threshold (as a check on the trial and error).** For $K$ near 43, the down node is exercised early (value $K-36$), and from the up node only the 39.6 outcome pays. The continuation value is then

$$e^{-0.03}(1-p)(K-36)+e^{-0.06}p(1-p)(K-39.6)=0.33745(K-36)+0.21360(K-39.6)$$

Set this equal to $K-40$:

$$0.44895K=19.3930\quad\Longrightarrow\quad K=43.197$$

**Answer: about \$43.20**

---

### Question 13.19
**Problem:** European call, non-dividend-paying stock: $S_0=\$40$, $K=\$40$, $r=4\%$, $\sigma=30\%$, $T=6$ months. (a) Find $u,d,p$ for a two-step tree. (b) Value the option. (c) Verify with DerivaGem. (d) Use 5, 50, 100 and 500 steps.

**Solution:** $\Delta t=0.25$.

**(a)**

$$u=e^{0.3\sqrt{0.25}}=1.1618,\quad d=0.8607,\quad p=\frac{e^{0.01}-0.8607}{1.1618-0.8607}=0.4959$$

**(b)** Terminal prices $53.9944$, $40$, $29.6327$; payoffs $13.9944$, $0$, $0$.

- Up node (46.47): $e^{-0.01}(0.4959\times13.9944)=6.8714$
- Down node (34.43): $0$
- Root: $e^{-0.01}(0.4959\times6.8714)=\mathbf{3.3739}$

**(c)** In DerivaGem choose Equity, *Binomial European*, 2 steps, Call. The software implements the same equations (13.15)–(13.18), so it should display 3.374. *(DerivaGem itself was not run for this guide; the figure was confirmed with an independent Python tree.)*

**(d)** Values from the Python tree, which uses the same algorithm:

| Steps | Value | Error vs. BSM |
|---:|---:|---:|
| 2 | 3.3739 | $-0.3823$ |
| 5 | 3.9229 | $+0.1667$ |
| 50 | 3.7394 | $-0.0168$ |
| 100 | 3.7478 | $-0.0084$ |
| 500 | 3.7545 | $-0.0017$ |
| **BSM** | **3.7562** | 0 |

This is the at-the-money case of Section 10.3: even step counts are too low and odd step counts too high, with the even-$n$ error halving when $n$ doubles.

---

### Question 13.20
**Problem:** Repeat 13.19 for an American put on a futures contract: $F_0=K=\$50$, $r=10\%$, $T=6$ months, $\sigma=40\%$.

**Solution:** $\Delta t=0.25$, $a=1$.

**(a)**

$$u=e^{0.4\sqrt{0.25}}=e^{0.2}=1.2214,\quad d=0.8187,\quad p=\frac{1-0.8187}{1.2214-0.8187}=0.4502$$

**(b)** The discount factor per step is $e^{-0.025}=0.9753$.

| Node | Futures | Continuation | Exercise | Value |
|---|---:|---:|---:|---:|
| $uu$ | 74.59 | – | $-24.59$ | 0 |
| $ud$ | 50.00 | – | 0 | 0 |
| $dd$ | 33.52 | – | 16.48 | 16.4840 |
| $u$ | 61.07 | 0 | $-11.07$ | 0 |
| $d$ | 40.94 | 8.8397 | **9.0635** | **9.0635 (exercise)** |
| Root | 50.00 | 4.8604 | 0 | **4.8604** |

**(c)** In DerivaGem choose Futures as the underlying type, *Binomial American*, 2 steps, Put. It should display 4.860. *(As in 13.19, confirmed in Python rather than by running DerivaGem.)*

**(d)**

| Steps | American put | European put (for reference) |
|---:|---:|---:|
| 2 | 4.8604 | 4.7404 |
| 5 | 5.6858 | 5.6176 |
| 50 | 5.3869 | 5.3222 |
| 100 | 5.3981 | 5.3355 |
| 500 | 5.4072 | 5.3462 |
| Closed form (Black's model) | – | 5.3489 |

**Answer:** two-step value **\$4.86**, converging to about **\$5.41**.

---

### Question 13.21
**Problem:** Footnote 1 shows that the real-world discount rate for the call in Figure 13.1 is 55.96%. Show that for a put the rate is $-70.4\%$. Explain why the two rates are so different.

**Solution:** The option is a 3-month European put with $K=21$ on the \$20 stock that moves to \$22 or \$18. Payoffs: \$0 up, \$3 down.

**Step 1. Correct value (risk-neutral).** With $1-p=0.4497$:

$$f=e^{-0.01}(0.4497\times3)=1.3358$$

(Parity: $0.5448+21e^{-0.01}=21.3358=1.3358+20$ ✓)

**Step 2. Real-world expected payoff.** With $1-p^*=0.3734$:

$$E^*[\text{payoff}]=0.3734\times3=1.1203$$

**Step 3. Implied discount rate.**

$$1.3358=1.1203\,e^{-\mu\times0.25}\quad\Longrightarrow\quad\mu=4\ln\frac{1.1203}{1.3358}=-0.7039=\mathbf{-70.4\%}\ \checkmark$$

**Why so different?** The holder pays 1.3358 for an expected payoff of only 1.1203, so the expected return is negative.

- **The call has positive systematic risk.** It behaves like a leveraged long position in a stock that earns more than the risk-free rate. Its elasticity is $\Omega=0.25\times20/0.5448=+9.18$, so investors require a very high return.
- **The put has negative systematic risk.** It pays off when the stock falls. Its elasticity is $\Omega=-0.75\times20/1.3358=-11.23$. It offsets risk held elsewhere in a portfolio, so investors accept an expected return below the risk-free rate, here a deeply negative one. It is priced like insurance.
- **The same formula gives both numbers.** $R_{\text{opt}}=e^{0.01}+\Omega(e^{0.025}-e^{0.01})$ equals $1.1502$ for the call and $0.8386$ for the put. Annualized with continuous compounding, these are $+55.96\%$ and $-70.4\%$.
- **The rates look extreme partly because of annualization.** Over the actual 3 months the expected returns are $+15.0\%$ for the call and $-16.1\%$ for the put.

The question illustrates why risk-neutral valuation is so useful: it avoids having to find these rates at all.

---

## 16. Mastery Checklist & Self-Test Synthesis

### 16.1 Formula Sheet

| Quantity | Formula |
|---|---|
| Hedge ratio | $\Delta=(f_u-f_d)/(S_0u-S_0d)$ |
| One-step price | $f=e^{-r\Delta t}[pf_u+(1-p)f_d]$ |
| Risk-neutral probability | $p=(a-d)/(u-d)$ |
| Growth factor $a$ | $e^{r\Delta t}$ stock; $e^{(r-q)\Delta t}$ index; $e^{(r-r_f)\Delta t}$ currency; $1$ futures |
| CRR factors | $u=e^{\sigma\sqrt{\Delta t}}$, $d=1/u$ |
| Two-step price | $e^{-2r\Delta t}[p^2f_{uu}+2p(1-p)f_{ud}+(1-p)^2f_{dd}]$ |
| American node | $\max(\text{intrinsic},\ \text{continuation})$ |
| Validity condition | $d<a<u$ |
| Tilted probability | $p'=pu/a$ |
| Option expected return | $\mu_{\text{opt}}-r=\Omega(\mu_S-r)$, with $\Omega=\Delta S/f$ |

### 16.2 Common Mistakes
1. Using a real-world probability, or discounting a real-world expected payoff at $r$ or $\mu_S$.
2. Using $T$ instead of $\Delta t$ in $u$, $d$, $a$ or the per-step discount factor.
3. Testing for early exercise only at the root, or only at maturity.
4. Changing the *discount rate* for index, currency or futures options. Only $a$ changes; discounting stays at $r$.
5. Mixing compounding conventions (Question 13.6 uses quarterly compounding).
6. Applying the closed binomial sum to American options.
7. Judging convergence from a single pair of consecutive step counts.

### 16.3 Self-Test
Before moving to **Chapter 14 (Wiener Processes and Itô's Lemma)**, make sure you can do all of these without notes:

1. **No-arbitrage:** derive (13.1)–(13.3) from a hedged portfolio, and write down the arbitrage trades for an option priced too high and too low.
2. **Risk-neutral valuation:** explain to a skeptic why the stock's expected return is irrelevant, and reproduce the 55.96% and $-70.4\%$ calculations.
3. **American options:** price a two-step American put by hand, identify the exercise node, and explain the premium in terms of interest on the strike.
4. **Delta hedging:** carry out a self-financing replication over two steps and show that it ends exactly at the payoff.
5. **Volatility matching:** show by Taylor expansion that CRR matches the variance with an error of order $\Delta t^2$, and state when $p$ leaves $(0,1)$.
6. **Other assets:** state $a$ for each underlying and explain why it equals 1 for futures.
7. **The limit:** outline how $U_2\to N(d_2)$ and $U_1\to e^{rT}N(d_1)$, and explain why the tilted probability $p'$ is the stock-numeraire measure.
8. **Numerics:** explain the odd–even sawtooth and name three remedies.
