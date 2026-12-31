# Chapter 20: Volatility Smiles and Volatility Surfaces — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 20 (pp. 451–469)

> **Chapter Thesis:** Traders use the Black–Scholes–Merton (BSM) formula but not the BSM assumption of one constant volatility. They let volatility depend on strike and maturity. That **volatility surface** is a coded statement of the market's **risk-neutral distribution** of the future asset price: fat tails produce a smile, a fat left tail and thin right tail produce a downward skew, and a two-humped distribution produces a frown. The surface makes vanilla prices consistent with the market. It does not, by itself, tell you how to hedge or how to price exotics.

---

## Table of Contents

1. [Big Picture: From Price to Volatility to Distribution](#1-big-picture-from-price-to-volatility-to-distribution)
2. [Section 20.1 — Implied Volatilities of Calls and Puts](#2-section-201--implied-volatilities-of-calls-and-puts)
3. [Section 20.2 — Volatility Smile for Foreign Currency Options](#3-section-202--volatility-smile-for-foreign-currency-options)
4. [Section 20.3 — Volatility Smile for Equity Options](#4-section-203--volatility-smile-for-equity-options)
5. [Section 20.4 — Alternative Ways of Characterizing the Smile](#5-section-204--alternative-ways-of-characterizing-the-smile)
6. [Section 20.5 — Term Structure and Volatility Surfaces](#6-section-205--term-structure-and-volatility-surfaces)
7. [Section 20.6 — Minimum Variance Delta](#7-section-206--minimum-variance-delta)
8. [Section 20.7 — The Role of the Model](#8-section-207--the-role-of-the-model)
9. [Section 20.8 — When a Single Large Jump Is Anticipated](#9-section-208--when-a-single-large-jump-is-anticipated)
10. [Appendix — Implied Risk-Neutral Distributions](#10-appendix--implied-risk-neutral-distributions)
11. [Advanced Quantitative Extensions & Practitioner Topics](#11-advanced-quantitative-extensions--practitioner-topics)
12. [Complete Worked Solutions to All Practice Questions (20.1–20.23)](#12-complete-worked-solutions-to-all-practice-questions-2012023)
13. [Python Toolkit](#13-python-toolkit)
14. [Formula Sheet, Pitfalls & Mastery Checklist](#14-formula-sheet-pitfalls--mastery-checklist)

**Conventions.** Rates and yields are continuously compounded. $N(\cdot)$ and $n(\cdot)$ are the standard normal CDF and density. $F_0=S_0e^{(r-q)T}$ is the forward price, $\sigma_{\text{imp}}(K,T)$ the implied volatility, $\mathcal V$ the BSM vega, and $g(\cdot)$ the risk-neutral density of $S_T$. One "volatility point" is 0.01. Numbers labelled *illustrative* use inputs that are not from Hull.

---

## 1. Big Picture: From Price to Volatility to Distribution

Three objects carry **the same information** for one maturity $T$:

```
 Option prices c(K)  <--- BSM formula --->  Implied volatilities s(K)
        \                                        /
         \  second derivative in K              /  Section 11.1
          \                                    /
           --->  Risk-neutral density g(K) <---
```

| Market | Smile shape | Implied distribution vs. lognormal | Main cause |
|---|---|---|---|
| Foreign currency | U-shaped smile | **Both** tails heavier, more peaked | Jumps; nonconstant volatility |
| Equity (since 1987) | Downward skew | **Left** heavier, **right** thinner | Volatility rises when prices fall |
| Binary event pending | Frown | Bimodal, thin tails | One anticipated jump |
| BSM world | Flat line | Lognormal | – |

**The decoding rule.** Always reason with the **out-of-the-money** option on each side:

$$\text{heavier tail}\;\Rightarrow\;\text{OTM option worth more}\;\Rightarrow\;\text{higher implied volatility at that strike}$$

- **High strikes** read the **right** tail (OTM calls).
- **Low strikes** read the **left** tail (OTM puts).

---

## 2. Section 20.1 — Implied Volatilities of Calls and Puts

### 2.1 The Result

> A European call and a European put with the same strike and maturity have the **same implied volatility**.

So there is one smile, not a call smile and a put smile.

### 2.2 The Proof

Put–call parity is a no-arbitrage result. It assumes nothing about the distribution of $S_T$:

$$p+S_0e^{-qT}=c+Ke^{-rT}\tag{20.1}$$

It holds for BSM prices at **any** volatility, and it holds for market prices:

$$p_{\text{BS}}+S_0e^{-qT}=c_{\text{BS}}+Ke^{-rT},\qquad p_{\text{mkt}}+S_0e^{-qT}=c_{\text{mkt}}+Ke^{-rT}$$

Subtract:

$$\boxed{p_{\text{BS}}-p_{\text{mkt}}=c_{\text{BS}}-c_{\text{mkt}}}\tag{20.2}$$

The dollar pricing errors are equal. If a volatility of 22% makes the left side zero, it makes the right side zero too. Implied volatility is unique because vega is positive, so 22% is *the* implied volatility of both options. ∎

### 2.3 Hull's Example 20.1

Currency worth $\$0.60$, $r=5\%$, $r_f=10\%$, $K=0.59$, $T=1$, $c=0.0236$.

$$p=0.0236+0.59e^{-0.05}-0.60e^{-0.10}=\mathbf{0.0419}$$

Inverting BSM separately for each option gives $\sigma_{\text{imp}}=\mathbf{14.5\%}$ in both cases (14.511% at full precision).

### 2.4 When the Result Bends

| Situation | What happens |
|---|---|
| American options | Holds only approximately, because parity becomes an inequality |
| Wrong $q$ or $r$ used | Calls and puts *appear* to have different volatilities |
| Stock hard to borrow | The arbitrage is costly; puts look expensive relative to calls |
| Bid–ask spreads, stale quotes | Small apparent gaps that cannot be traded |

> **Practitioner use.** If call and put volatilities differ at the same strike, first suspect the **forward price**. Desks back out $F_0$ from parity near the money, then compute implied volatilities from that forward.

---

## 3. Section 20.2 — Volatility Smile for Foreign Currency Options

### 3.1 The Shape

```
Implied                                    Density
volatility                                          _
   \                  /                           / : \      ___ implied: more peaked,
    \                /                           / .:. \          heavier in both tails
     \_            _/                          _/ .   . \_   ... lognormal
       \__      __/                        ___/ .       . \___
          \____/                         K1                   K2
           1.0        K/S0
```

Volatility is lowest at the money and rises as the option moves in **or** out of the money.

### 3.2 Why the Smile and the Heavy Tails Are Consistent

| Option | Pays only if | Implied vs. lognormal probability | Price | Implied volatility |
|---|---|---|---|---|
| Deep OTM call, $K_2\gg S_0$ | $S_T>K_2$ | Higher | Higher | Higher |
| Deep OTM put, $K_1\ll S_0$ | $S_T<K_1$ | Higher | Higher | Higher |

**Footnote 1 (kurtosis).** Two distributions with the *same* standard deviation cannot differ only in the tails. The implied distribution is also more **peaked**: small and large moves are more likely, **intermediate** moves are less likely.

### 3.3 Empirical Evidence: Table 20.1

Daily moves in 10 exchange rates against the U.S. dollar, 2005–2015:

| Move larger than | Real world (%) | Lognormal model (%) | Ratio |
|---|---:|---:|---:|
| 1 SD | 23.32 | 31.73 | 0.7 |
| 2 SD | 4.67 | 4.55 | 1.0 |
| 3 SD | 1.30 | 0.27 | 4.8 |
| 4 SD | 0.49 | 0.01 | 77 |
| 5 SD | 0.24 | 0.00 | about 4,000 |
| 6 SD | 0.13 | 0.00 | about 660,000 |

(The model column is $2N(-k)$. Ratios use its unrounded value, for example $0.0063\%$ at 4 SD.)

Read the *whole* column. The first row shows the peak: fewer 1-SD moves than normal, because more days are quiet. The last four rows show the tails.

> **Why compare with a *normal* distribution?** Over one day, a lognormal price has percentage changes that are almost exactly normal.

Question 20.19 repeats this test on Federal Reserve data and gets almost the same table.

### 3.4 Business Snapshot 20.1 — Making Money from Foreign Currency Options

In the mid-1980s most traders priced FX options with a flat volatility. A few knew about the heavy tails. They **bought deep-OTM calls and puts on many currencies and waited**. The options were cheap, and more of them finished in the money than the lognormal model predicts. By the late 1980s the market priced in a smile and the opportunity vanished.

Three lessons:

1. The edge came from the **distribution**, not from forecasting direction.
2. **Diversification** across currencies was essential, because each option usually expires worthless.
3. A smile is what remains after such an edge has been traded away. Buying wings today is not free money: the smile already charges for the tails.

### 3.5 Why Exchange Rates Are Not Lognormal

Lognormality requires (1) constant volatility and (2) no jumps. Exchange rates violate both, for instance when central banks act.

| As maturity increases | Effect on option **prices** (%) | Effect on **implied volatility** |
|---|---|---|
| Nonconstant volatility | More pronounced | Usually less pronounced |
| Jumps | Less pronounced | Less pronounced |

**Result:** the smile flattens with maturity.

**Why jumps fade (footnote 2).** Over a long horizon many small shocks and several jumps add up, and the central limit theorem pulls the log price toward normality. For independent increments, skewness decays like $1/\sqrt T$ and excess kurtosis like $1/T$.

*Illustrative check* (Merton jump–diffusion: diffusion volatility 10%, one jump a year on average, jump size SD 6%, zero rates):

| $T$ | $K/F_0=0.90$ | 0.95 | 1.00 | 1.05 | 1.10 |
|---|---:|---:|---:|---:|---:|
| 1 month | 15.5% | 12.1% | 11.1% | 12.0% | 14.9% |
| 3 months | 12.3% | 11.6% | 11.4% | 11.5% | 12.1% |
| 1 year | 11.6% | 11.6% | 11.6% | 11.6% | 11.6% |
| 5 years | 11.6% | 11.6% | 11.6% | 11.6% | 11.6% |

The jumps are always present. After a year they are invisible as a *smile* and appear only as a higher *level*: $\sqrt{0.10^2+1\times0.06^2}=11.7\%$.

---

## 4. Section 20.3 — Volatility Smile for Equity Options

### 4.1 The Shape

```
Implied                                    Density
volatility                                            _
  \                                                  /.\ .
   \                                               _/.  \ .     implied: heavy left tail,
    \__                                         __/ .    \ .             thin right tail
       \____                               ____/  .       \_ . . lognormal
            \________                    K1                 K2
           1.0        K/S0
```

This is often called a **volatility skew**. It applies to individual stocks and to indices. Before October 1987 it was barely visible.

| Strike | Option names | Implied volatility |
|---|---|---|
| Low | OTM put, ITM call | **High** |
| High | ITM put, OTM call | **Low** |

### 4.2 Consistency With the Implied Distribution

- **OTM call at $K_2$:** the right tail is thinner than lognormal, so the price is lower and so is the implied volatility.
- **OTM put at $K_1$:** the left tail is heavier than lognormal, so the price is higher and so is the implied volatility.

### 4.3 Why Equity Volatility Is Skewed

The common root is **negative correlation between price and volatility**. Falling prices raise volatility, which makes further falls possible. Rising prices lower volatility, which makes further rises less likely.

| Explanation | Causal direction | Mechanism |
|---|---|---|
| **Leverage** | Price → volatility | Equity falls, debt/equity rises, equity becomes riskier |
| **Volatility feedback** | Volatility → price | Volatility rises, investors require a higher return, the price drops |
| **Crashophobia** | Fear → option prices | Traders pay up for crash protection |

**How strong is leverage?** Suppose firm value $V=E+D$ has constant volatility $\sigma_V$ and debt is riskless. Then $\sigma_E=\sigma_V(1+D/E)$. With $D/E=0.5$ and $\sigma_V=20\%$, $\sigma_E=30\%$. If equity falls 10%, $D/E=0.556$ and $\sigma_E=31.1\%$. That is only 1.1 points for a 10% fall. Observed index moves are typically larger, so leverage alone is generally regarded as insufficient.

### 4.4 Business Snapshot 20.2 — Crashophobia

Mark Rubinstein suggested that the skew exists because traders fear another crash like October 1987. The supporting evidence in the text: declines in the S&P 500 tend to be accompanied by a **steeper** skew, and increases by a **less steep** one.

> **Risk-neutral, not real-world.** An implied distribution mixes *probabilities* with *risk premia*. A heavy implied left tail can mean that crashes are likely, or that investors pay heavily for money in a crash. The smile alone cannot separate the two.

---

## 5. Section 20.4 — Alternative Ways of Characterizing the Smile

| Horizontal axis | At the money means | Strength | Weakness |
|---|---|---|---|
| $K$ | $K=S_0$ | Simple | The curve shifts whenever $S_0$ moves |
| $K/S_0$ | $K=S_0$ | Stable as spot moves | Ignores drift to maturity |
| $K/F_0$ | $K=F_0$ | $F_0$ is the risk-neutral expected price | Needs the forward |
| Delta | 50-delta option | Adjusts for $\sigma$ and $T$; useful beyond plain options | Circular: delta depends on $\sigma$ |
| $\dfrac1{\sqrt T}\ln\dfrac K{F_0}$ | $K=F_0$ | Makes smiles comparable **across maturities** | Less intuitive |

**Delta definition of ATM.** Hull defines ATM as a call with delta $0.5$ or a put with delta $-0.5$.

*A refinement.* These are the same strike only if $q=0$ (spot delta) or if forward deltas are used. With no yield, $N(d_1)=0.5$ means $d_1=0$, so

$$K_{50\Delta}=F_0e^{\sigma^2T/2}$$

which lies slightly **above** the forward. This is the delta-neutral straddle strike of Chapter 17.

**Footnote 4 (stickiness).** If volatility is a fixed function of $K/S_0$, the curve plotted against $K$ slides right as $S_0$ rises. Derman's research suggests that for exchange-traded options this adjustment is sometimes "sticky". Section 11.6 turns this remark into hedge ratios.

---

## 6. Section 20.5 — Term Structure and Volatility Surfaces

### 6.1 Term Structure

| Short-dated volatility is… | Expectation | Term structure |
|---|---|---|
| Historically **low** | Volatility will rise | Upward sloping |
| Historically **high** | Volatility will fall | Downward sloping |

This is **mean reversion**. A longer option averages volatility over its life, so its implied volatility lies closer to the long-run level.

**Forward volatility.** If volatility depends only on time, variances add, and the volatility between $T_1$ and $T_2$ is

$$\sigma_{1,2}=\sqrt{\frac{\sigma_2^2T_2-\sigma_1^2T_1}{T_2-T_1}}$$

ATM in Table 20.2, from 6 months (12.5%) to 1 year (13.5%): $\sqrt{(0.135^2-0.125^2\times0.5)/0.5}=\mathbf{14.4\%}$.

### 6.2 The Surface: Table 20.2

Implied volatility (%) by $K/S_0$ and maturity, typical of foreign currency options:

| Maturity | 0.90 | 0.95 | 1.00 | 1.05 | 1.10 |
|---|---:|---:|---:|---:|---:|
| 1 month | 14.2 | 13.0 | 12.0 | 13.1 | 14.5 |
| 3 month | 14.0 | 13.0 | 12.0 | 13.1 | 14.2 |
| 6 month | 14.1 | 13.3 | 12.5 | 13.4 | 14.3 |
| 1 year | 14.7 | 14.0 | 13.5 | 14.0 | 14.8 |
| 2 year | 15.0 | 14.4 | 14.0 | 14.5 | 15.1 |
| 5 year | 14.8 | 14.6 | 14.4 | 14.7 | 15.0 |

Entries with reliable market data are computed from prices. The rest are filled in by interpolation. **The smile flattens:** the average of the two end columns exceeds the centre by 2.35 points at 1 month and by only 0.5 points at 5 years.

### 6.3 Reading the Table

**One-dimensional.** Nine months, $K/S_0=1.05$: halfway between 13.4 and 14.0, so $\mathbf{13.7\%}$.

**Bilinear.** Eighteen months, $K/S_0=0.925$: halfway in both directions,

$$\tfrac14(14.7+14.0+15.0+14.4)=\mathbf{14.525\%}$$

**General rule.** With weights $u=\dfrac{K/S_0-m_1}{m_2-m_1}$ and $w=\dfrac{T-T_1}{T_2-T_1}$:

$$\sigma=(1-w)\left[(1-u)\sigma_{11}+u\,\sigma_{12}\right]+w\left[(1-u)\sigma_{21}+u\,\sigma_{22}\right]$$

The result feeds into BSM or a binomial tree.

> **Practitioner refinement.** Interpolate **total variance** $\sigma^2T$ in time, not $\sigma$. For the 9-month point: $\sqrt{\tfrac12(0.134^2\times0.5+0.140^2\times1)/0.75}=13.80\%$, against 13.70%. Total-variance interpolation keeps forward variance constant and non-negative between the quoted dates.

### 6.4 Collapsing the Maturity Dimension

Plotting against $\dfrac1{\sqrt T}\ln\dfrac K{F_0}$ makes the smile much less dependent on maturity. The variable is roughly the number of standard deviations from the forward, multiplied by $\sigma$.

A strike at $K/F_0=0.90$ is a very different bet at different horizons:

| Maturity | $\frac1{\sqrt T}\ln 0.9$ | Standard deviations at 13% volatility |
|---|---:|---:|
| 1 month | −0.365 | −2.8 |
| 1 year | −0.105 | −0.8 |
| 5 years | −0.047 | −0.4 |

Part of the "flattening" in Table 20.2 is therefore just the choice of axis.

---

## 7. Section 20.6 — Minimum Variance Delta

### 7.1 The Problem

The BSM delta asks: *what if $S$ changes and implied volatility does not?* For equities that is not what happens. When $S$ falls, implied volatility tends to rise.

### 7.2 Hull's Formula

$$\boxed{\Delta_{\text{MV}}=\frac{\partial f_{\text{BSM}}}{\partial S}+\frac{\partial f_{\text{BSM}}}{\partial\sigma_{\text{imp}}}\frac{\partial E(\sigma_{\text{imp}})}{\partial S}=\Delta_{\text{BSM}}+\mathcal V_{\text{BSM}}\frac{\partial E(\sigma_{\text{imp}})}{\partial S}}$$

For equities $\partial E(\sigma_{\text{imp}})/\partial S<0$ and $\mathcal V>0$, so $\Delta_{\text{MV}}<\Delta_{\text{BSM}}$.

### 7.3 Why "Minimum Variance"

To first order $df=\Delta_{\text{BSM}}\,dS+\mathcal V\,d\sigma_{\text{imp}}+(\ldots)dt$. Hold $h$ shares against one option and choose $h$ to minimise $\text{var}(df-h\,dS)$:

$$h^*=\frac{\text{cov}(df,dS)}{\text{var}(dS)}=\Delta_{\text{BSM}}+\mathcal V\,\frac{\text{cov}(d\sigma_{\text{imp}},dS)}{\text{var}(dS)}$$

The last ratio is the regression slope of volatility changes on price changes, which is $\partial E(\sigma_{\text{imp}})/\partial S$. ∎

It is the minimum variance hedge ratio of Chapter 3 applied to an option. The *part of volatility risk uncorrelated with $S$* remains and needs other options to hedge.

### 7.4 Illustrative Example

$S_0=K=100$, $T=0.5$, $r=q=0$, $\sigma=20\%$. Suppose volatility rises 0.10 points for each index point lost, so $\partial E(\sigma)/\partial S=-0.001$.

$$\Delta_{\text{BSM}}=0.5282,\qquad\mathcal V=28.14,\qquad\Delta_{\text{MV}}=0.5282-28.14\times0.001=\mathbf{0.5000}$$

**In words:** a trader who is long the call and hedges with the BSM delta has sold *too many* shares. On a rally the call loses value through falling volatility, so the hedged position is effectively short the market.

| Option | $\Delta_{\text{BSM}}$ | $\Delta_{\text{MV}}$ |
|---|---:|---:|
| Call | 0.5282 | 0.5000 (smaller hedge) |
| Put | −0.4718 | −0.5000 (**larger** hedge in absolute terms) |

**Hull and White (2017)** (footnote 5) model the correction with a quadratic in delta:

$$\Delta_{\text{MV}}=\Delta_{\text{BSM}}+\frac{\mathcal V_{\text{BSM}}}{S\sqrt T}\left(a+b\,\Delta_{\text{BSM}}+c\,\Delta_{\text{BSM}}^2\right)$$

with $a$, $b$, $c$ estimated from historical data.

---

## 8. Section 20.7 — The Role of the Model

**If every option has its own volatility, what is the model for?**

| Task | Does the model matter? | Why |
|---|---|---|
| Pricing actively traded vanillas | **Little** | The market supplies prices. BSM is a sophisticated interpolation tool |
| Shape of the smile | **Yes, cosmetically** | Another model gives another surface, but arguably similar dollar prices |
| Greeks and hedging | **Yes** | Delta depends on how the surface is assumed to move |
| Exotics with no active market | **Most** | No nearby prices to interpolate between |

**Why interpolate volatilities rather than prices?** Prices vary steeply and nonlinearly with $K$ and $T$. Volatilities vary slowly, so small interpolation errors in volatility produce small price errors.

> **The key distinction.** Two models can agree on *every* European option price today and still disagree about delta and about barrier or cliquet prices. Vanilla prices fix the distribution of $S_T$ at each date. They do not fix how one date connects to the next.

---

## 9. Section 20.8 — When a Single Large Jump Is Anticipated

### 9.1 The Situation

A stock at $\$50$ will move up or down by $\$8$ on news due in a few days: a takeover outcome or a lawsuit verdict. The distribution in one month is a **mixture of two lognormals**, which is bimodal.

### 9.2 The Extreme Case

Assume only $\$42$ or $\$58$ is possible in one month, with $r=12\%$:

$$u=1.16,\quad d=0.84,\quad a=e^{0.12/12}=1.0101,\quad p=\frac{1.0101-0.84}{1.16-0.84}=0.5314$$

For $42\le K\le58$: $\;c=\dfrac{p(58-K)}{a}$ and $\;P=\dfrac{(1-p)(K-42)}{a}$.

**Example, $K=50$:** $c=0.5314\times8/1.0101=4.21$ and $P=0.4686\times8/1.0101=3.71$.

### 9.3 Table 20.3 Reproduced

| Strike | Call | Put | Implied volatility (%) |
|---:|---:|---:|---:|
| 42 | 8.42 | 0.00 | 0.0 |
| 44 | 7.37 | 0.93 | 58.7 |
| 46 | 6.31 | 1.86 | 66.7 |
| 48 | 5.26 | 2.78 | 69.5 |
| 50 | 4.21 | 3.71 | 69.1 |
| 52 | 3.16 | 4.64 | 66.0 |
| 54 | 2.10 | 5.57 | 60.1 |
| 56 | 1.05 | 6.50 | 49.9 |
| 58 | 0.00 | 7.42 | 0.0 |

*(Computed from unrounded prices. Hull prints 58.8, 66.6, 69.5, 69.2, 66.1, 60.0 and 49.0 for strikes 44–56. Most differences are 0.1; the largest, at 56, is 0.9.)*

### 9.4 Why It Is a Frown

- **The tails are empty.** The stock cannot finish outside $[42,58]$, so options struck at the ends have no time value and an implied volatility of zero.
- **The middle is rich.** The stock is *certain* to move 16% either way, so an ATM straddle surely pays 8.
- **Consequence:** the volatility of the 50-strike option overprices the others. At 69.1%, BSM values the 44 call at 7.79 (true 7.37) and the 56 call at 2.02 (true 1.05, nearly double).

**Less extreme version (illustrative).** Give each outcome its own 20% volatility for the month:

| Strike | 38 | 42 | 46 | 50 | 54 | 58 | 62 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Implied volatility (%) | 42.3 | 55.4 | 67.3 | 69.2 | 61.7 | 50.2 | 41.1 |

The frown survives but no longer drops to zero.

---

## 10. Appendix — Implied Risk-Neutral Distributions

### 10.1 The Breeden–Litzenberger Result (1978)

$$c=e^{-rT}\int_K^\infty(S_T-K)\,g(S_T)\,dS_T$$

**First derivative.** By Leibniz's rule the boundary term is $(K-K)g(K)=0$, leaving

$$\frac{\partial c}{\partial K}=-e^{-rT}\int_K^\infty g(S_T)\,dS_T=-e^{-rT}\,\hat P(S_T>K)$$

**Second derivative:**

$$\frac{\partial^2c}{\partial K^2}=e^{-rT}g(K)\qquad\Longrightarrow\qquad\boxed{g(K)=e^{rT}\frac{\partial^2c}{\partial K^2}}\tag{20A.1}$$

Nothing about the asset's process was assumed. Puts give the same answer, because parity says $c-p$ is linear in $K$.

| Derivative | Traded object | Meaning |
|---|---|---|
| $-\partial c/\partial K$ | Call spread / digital call | Discounted probability of $S_T>K$ |
| $\partial^2c/\partial K^2$ | Butterfly spread | Discounted density at $K$ |

### 10.2 The Butterfly Argument

Let $c_1,c_2,c_3$ be call prices at $K-\delta$, $K$, $K+\delta$. Buy one at each outer strike and sell two in the middle. The payoff is a triangle with base $2\delta$ and height $\delta$, so its area is $\tfrac12\times2\delta\times\delta=\delta^2$. For small $\delta$ the density is about constant over the base:

$$e^{-rT}g(K)\,\delta^2=c_1+c_3-2c_2\qquad\Longrightarrow\qquad\boxed{g(K)=e^{rT}\,\frac{c_1+c_3-2c_2}{\delta^2}}\tag{20A.2}$$

> **No-arbitrage consequence.** A butterfly never has a negative payoff, so $c_1+c_3-2c_2\ge0$. A surface that implies a negative density contains an arbitrage.

### 10.3 Hull's Example 20A.1

$S_0=10$, $r=3\%$, $T=0.25$, no dividends. Volatility falls linearly from 30% at $K=6$ to 22% at $K=14$. The density is taken as constant in each unit interval.

**First interval, $K=6.5$, $\delta=0.5$.** Volatilities 30%, 29.5%, 29% give calls of 4.045, 3.549 and 3.055.

$$g_1=\frac{e^{0.03\times0.25}(4.045+3.055-2\times3.549)}{0.5^2}=\mathbf{0.0057}$$

> **Rounding warning.** With the three-decimal prices printed above, the formula gives $0.0081$, not $0.0057$. A second difference subtracts nearly equal numbers, so keep full precision (4.044912, 3.549067, 3.054635).

**All intervals against a flat 26% lognormal:**

| Interval | Implied $g$ | Lognormal probability | Implied is… |
|---|---:|---:|---|
| 6–7 | 0.0057 | 0.0031 | Higher |
| 7–8 | 0.0444 | 0.0406 | Higher |
| 8–9 | 0.1545 | 0.1672 | Lower |
| 9–10 | 0.2781 | 0.2920 | Lower |
| 10–11 | 0.2813 | 0.2676 | Higher |
| 11–12 | 0.1659 | 0.1502 | Higher |
| 12–13 | 0.0573 | 0.0579 | Lower |
| 13–14 | 0.0113 | 0.0167 | Lower |
| **Total** | **0.9985** | **0.9952** | |

The left tail is heavier and the right tail thinner than lognormal, exactly as a downward skew requires. (Each interval has width 1, so density equals probability here.)

**How accurate is the approximation?** Differentiating the smile exactly gives interval probabilities of 0.0063, 0.0461, 0.1550, 0.2752, 0.2785, 0.1663, 0.0588 and 0.0120, with $\hat P(S_T<6)=0.0003$ and $\hat P(S_T>14)=0.0014$. Hull's step approximation is good to about 0.003.

---

## 11. Advanced Quantitative Extensions & Practitioner Topics

### 11.1 The Density Directly From the Smile

Write $c(K)=c_{\text{BS}}(K,\sigma(K))$ and differentiate twice by the chain rule:

$$\frac{d^2c}{dK^2}=c_{KK}+2c_{K\sigma}\sigma'+c_{\sigma\sigma}\sigma'^2+c_\sigma\sigma''$$

The undiscounted BSM derivatives are

$$c_{KK}=\frac{n(d_2)}{K\sigma\sqrt T},\quad c_{K\sigma}=\frac{d_1n(d_2)}\sigma,\quad c_\sigma=K\sqrt T\,n(d_2),\quad c_{\sigma\sigma}=c_\sigma\frac{d_1d_2}\sigma$$

so

$$\boxed{g(K)=n(d_2)\left[\frac1{K\sigma\sqrt T}+\frac{2d_1}{\sigma}\sigma'+K\sqrt T\,\frac{d_1d_2}\sigma\,\sigma'^2+K\sqrt T\,\sigma''\right]}$$

| Term | Role |
|---|---|
| First | Lognormal density at the local $\sigma(K)$ |
| $\sigma'$ | Slope: shifts mass between the tails |
| $\sigma'^2$ | Second-order slope effect |
| $\sigma''$ | Curvature: a convex smile adds density locally |

*Check on Example 20A.1:* the formula gives $g(6.5)=0.0051$, $g(10)=0.3031$, $g(13.5)=0.0106$, matching numerical second derivatives of the call price to six decimals.

**Digital options need the skew.** A cash-or-nothing call is the limit of a call spread:

$$\text{Digital}=-\frac{dc}{dK}=e^{-rT}N(d_2)-\mathcal V\,\sigma'(K)$$

In Example 20A.1 at $K=10$, the naive value is $e^{-rT}N(d_2)=0.4934$. The skew adds $1.980\times0.01=0.0198$, giving $\mathbf{0.5132}$. Ignoring the skew misprices the digital by 4%, *even though the vanilla at that strike is priced perfectly*.

### 11.2 What Makes a Surface Arbitrage-Free

Let $k=\ln(K/F_0)$ and let $w(k,T)=\sigma_{\text{imp}}^2T$ be total variance.

| Condition | Forbids | Requirement |
|---|---|---|
| **Butterfly** | Negative density | $\left(1-\dfrac{kw'}{2w}\right)^2-\dfrac{w'^2}4\left(\dfrac1w+\dfrac14\right)+\dfrac{w''}2\ge0$ |
| **Calendar** | Negative forward variance | $\partial w/\partial T\ge0$ at fixed $k$ |
| **Wings (Lee 2004)** | Wings too steep for a finite forward price | $\limsup_{\lvert k\rvert\to\infty} w/\lvert k\rvert\le2$ |

**Lee's moment formula** links wing slope to tail thickness. If the right wing satisfies $w\sim\beta_Rk$, and $p^*$ is the largest $p$ with $\hat E[S_T^{1+p}]<\infty$, then

$$\beta_R=2-4\left(\sqrt{p^{*2}+p^*}-p^*\right)$$

A steeper wing means a fatter tail and fewer finite moments. Volatility extrapolated *linearly in $k$* makes $w$ quadratic, which eventually violates the bound.

**Testing Table 20.2** (treating $K/S_0$ as $K/F_0$):

- *Calendar:* total variance rises with maturity in every column. ✓
- *Butterfly:* with linear interpolation in strike the smooth part of the density is positive between 0.90 and 1.10 at every maturity. ✓
- *But* linear interpolation puts a **kink** at each quoted strike. A slope jump $\Delta\sigma'$ creates a point mass of $K\sqrt T\,n(d_2)\,\Delta\sigma'$. At $K/S_0=1$ the mass is 4.8% for 1 month and 8.8% for 5 years: a spurious lump of probability at exactly today's price. Use smooth interpolation when extracting densities or local volatilities. Question 20.22 shows this effect at work.

### 11.3 SVI: A Standard Parametrization

Gatheral's "stochastic volatility inspired" form fits each maturity with five parameters:

$$w(k)=a+b\left[\rho(k-m)+\sqrt{(k-m)^2+\varsigma^2}\right]$$

| Parameter | Controls |
|---|---|
| $a$ | Overall level |
| $b$ | Wing steepness |
| $\rho$ | Tilt (skew) |
| $m$ | Horizontal position |
| $\varsigma$ | Roundness at the bottom |

The wings are linear, with slopes $b(1+\rho)$ on the right and $b(1-\rho)$ on the left, so Lee's bound requires $b(1+\lvert\rho\rvert)\le2$.

> **A good fit is not proof of no arbitrage.** The known counterexample $(a,b,\rho,m,\varsigma)=(-0.0410,\,0.1331,\,0.3060,\,0.3586,\,0.4153)$ at $T=1$ has positive variance everywhere and gentle wings (right slope 0.17). Yet the butterfly expression falls to $-0.033$ near $k=0.88$ and is negative for $k$ between about 0.64 and 1.26. Always test the condition numerically.

### 11.4 Models That Generate Smiles

#### (a) Local volatility (Dupire 1994)

Assume $dS=(r-q)S\,dt+\sigma_{\text{loc}}(S,t)S\,dz$. Exactly one such function reproduces all European prices:

$$\boxed{\sigma_{\text{loc}}^2(K,T)=\frac{\dfrac{\partial c}{\partial T}+qc+(r-q)K\dfrac{\partial c}{\partial K}}{\frac12K^2\dfrac{\partial^2c}{\partial K^2}}}$$

*Derivation* ($r=q=0$). The density obeys the forward (Fokker–Planck) equation $\partial_Tg=\frac12\partial_{SS}(\sigma_{\text{loc}}^2S^2g)$. Multiply by $(S-K)^+$ and integrate by parts twice. Since $\partial_{SS}(S-K)^+$ is a point mass at $K$, this gives $\partial_Tc=\frac12\sigma_{\text{loc}}^2(K,T)K^2g(K)$ with $g(K)=\partial_{KK}c$. ∎

The denominator is the butterfly and (with zero rates) the numerator is the calendar spread. The two no-arbitrage conditions are precisely what make $\sigma_{\text{loc}}^2$ non-negative.

**The rule of two.** Near the money, implied volatility is roughly the *average* of local volatility between spot and strike. Its skew is therefore about **half** the local skew. *Check* with $\sigma_{\text{loc}}(S)=0.2S^{-1.5}$, $S_0=1$, $T=0.5$ (a CEV model): the local slope is $-0.300$ and the implied slope is $-0.151$. ✓

#### (b) Stochastic volatility (Heston 1993)

$$dS=(r-q)S\,dt+\sqrt v\,S\,dz_1,\qquad dv=\kappa(\theta-v)\,dt+\xi\sqrt v\,dz_2,\qquad\text{corr}(dz_1,dz_2)=\rho$$

*Illustrative* 6-month smiles with $v_0=\theta=0.04$, $\kappa=2$, $\xi=0.5$:

| $K/F_0$ | 0.80 | 0.90 | 1.00 | 1.10 | 1.20 | Shape |
|---|---:|---:|---:|---:|---:|---|
| $\rho=-0.7$ | 24.9% | 21.7% | 18.4% | 15.6% | 14.3% | Equity skew |
| $\rho=0$ | 21.3% | 19.6% | 18.8% | 19.4% | 20.7% | Currency smile |
| $\rho=+0.7$ | 14.8% | 15.9% | 19.0% | 22.0% | 24.5% | Upward skew |

**Correlation sets the tilt. Volatility of volatility sets the curvature.** This one table covers Figures 20.1 and 20.3 and Question 20.8.

**Why $\rho=0$ gives a smile (Hull–White 1987).** When volatility is independent of the price, the option value is the average of BSM values over the average variance. BSM value is approximately *linear* in $\sigma$ at the money but *convex* in $\sigma$ in the wings. By Jensen's inequality only the wings gain. *Illustrative:* a 50/50 mix of 10% and 30% volatility for six months gives implied volatilities of 24.4%, 21.6%, 20.0%, 21.3% and 23.5% at $K/F_0=0.8,\ldots,1.2$.

**Flattening with maturity ($\rho=-0.7$):** the 0.90–1.10 spread is 7.2 points at 3 months, 4.5 at 1 year and 1.4 at 5 years.

*A qualification to Section 3.5.* Hull states that nonconstant volatility has a growing percentage impact on **prices** as maturity increases. With strong mean reversion, as here, that need not continue indefinitely. For $\rho=0$, the ATM price differs from its 20%-volatility BSM value by $-4.3\%$ at 3 months, $-6.2\%$ at 1 year and $-3.0\%$ at 5 years.

#### (c) Jumps (Merton 1976)

With jump intensity $\lambda$ and lognormal jumps, condition on the number of jumps $j$:

$$c=\sum_{j=0}^\infty\frac{e^{-\lambda'T}(\lambda'T)^j}{j!}\,c_{\text{BS}}(\sigma_j,r_j)$$

where $m_J$ and $s_J$ are the mean and SD of the log jump, $\bar k=e^{m_J+s_J^2/2}-1$, $\lambda'=\lambda(1+\bar k)$, $\sigma_j^2=\sigma^2+js_J^2/T$ and $r_j=r-\lambda\bar k+j\ln(1+\bar k)/T$.

*Illustrative* equity case ($\sigma=15\%$, $\lambda=0.5$, $m_J=-15\%$, $s_J=10\%$):

| $T$ | $K/F_0=0.90$ | 0.95 | 1.00 | 1.05 | 1.10 |
|---|---:|---:|---:|---:|---:|
| 1 month | 25.6% | 19.8% | 17.1% | 16.2% | 15.9% |
| 6 months | 20.2% | 19.3% | 18.5% | 17.9% | 17.5% |
| 5 years | 19.3% | 19.2% | 19.1% | 19.1% | 19.0% |

#### (d) Which model when?

| Model | Fits vanillas | Short-dated skew | Realistic smile dynamics |
|---|---|---|---|
| Local volatility | Exactly | By construction | Poor: the forward smile flattens too much |
| Stochastic volatility | Approximately | Often too flat | Good |
| Jumps | Approximately | Good | Fair |
| Stochastic-local volatility | Exactly | By construction | Good; widely used for FX exotics |

### 11.5 SABR and the Skewness–Kurtosis Rule

**SABR** (Hagan et al. 2002) models the forward with $dF=\alpha F^\beta dz_1$, $d\alpha=\nu\alpha\,dz_2$ and correlation $\rho$. For $\beta=1$, with $z=\dfrac\nu\alpha\ln\dfrac{F}{K}$:

$$\sigma_{\text{imp}}\approx\alpha\,\frac z{x(z)}\left[1+\left(\frac{\rho\nu\alpha}4+\frac{2-3\rho^2}{24}\nu^2\right)T\right],\quad x(z)=\ln\frac{\sqrt{1-2\rho z+z^2}+z-\rho}{1-\rho}$$

Near the money the slope with respect to $\ln K$ is about $\rho\nu/2$. The formula is an expansion: at long maturities and very low strikes it can imply a negative density.

**From moments to smile** (Backus, Foresi and Wu). For modest skewness $\gamma_1$ and excess kurtosis $\gamma_2$ of the log return,

$$\boxed{\sigma_{\text{imp}}\approx\sigma\left[1-\frac{\gamma_1}6d_1-\frac{\gamma_2}{24}\left(1-d_1^2\right)\right]}$$

where $\sigma$ is the annualised standard deviation of the log return. This puts the chapter in one line: **skewness creates slope, kurtosis creates curvature, and kurtosis lowers ATM volatility.**

*Check* against an exact jump model with $\sigma=16.09\%$, $\gamma_1=-0.085$, $\gamma_2=0.099$, $T=0.5$:

| $K/F_0$ | 0.80 | 0.90 | 1.00 | 1.10 | 1.20 |
|---|---:|---:|---:|---:|---:|
| Exact | 16.61% | 16.23% | 16.00% | 15.87% | 15.80% |
| Approximation | 16.76% | 16.32% | 16.04% | 15.89% | 15.83% |

### 11.6 Smile Dynamics: Three Regimes, Three Deltas

Given today's skew, what happens to the volatility of a **fixed strike** when $S$ moves?

| Regime | Assumption | $\partial\sigma_{\text{imp}}/\partial S$ at fixed $K$ | Delta for an equity skew |
|---|---|---|---|
| **Sticky strike** | $\sigma$ depends on $K$ only | $0$ | $=\Delta_{\text{BSM}}$ |
| **Sticky moneyness** | $\sigma$ depends on $K/S$ only | $-\dfrac KS\dfrac{\partial\sigma}{\partial K}>0$ | $>\Delta_{\text{BSM}}$ |
| **Sticky local volatility** | $\sigma_{\text{loc}}(S,t)$ is fixed | $\approx+\dfrac{\partial\sigma}{\partial K}<0$ (near ATM) | $<\Delta_{\text{BSM}}$ |

*Illustrative:* $S_0=K=100$, $T=0.5$, $\sigma=20\%$, zero rates, skew $\partial\sigma/\partial K=-0.10$ points per index point. The index drops to 95.

| Regime | Delta | New volatility | Change in call value |
|---|---:|---:|---:|
| Sticky strike | 0.528 | 20.0% | −2.28 |
| Sticky moneyness | 0.556 | 19.5% | −2.41 |
| Sticky local volatility | 0.500 | 20.5% | −2.16 |

**Link to Section 20.6.** The minimum variance delta uses the *empirical* slope. Because equity volatility rises when prices fall, it sits on the same side of $\Delta_{\text{BSM}}$ as the local volatility delta.

**A trap in stochastic volatility models.** In Heston the model is scale-invariant, so $\partial f/\partial S$ *with $v$ held fixed* is the sticky-moneyness delta. That is **above** $\Delta_{\text{BSM}}$, the wrong direction for a hedge. The correct hedge adds the expected move in $v$:

$$\Delta_{\text{MV}}=\frac{\partial f}{\partial S}+\frac{\rho\xi}S\frac{\partial f}{\partial v}$$

*Illustrative* ($\rho=-0.7$, $T=0.5$, parameters as in Section 11.4):

| $K/S_0$ | $\Delta_{\text{BSM}}$ | $\partial f/\partial S$ at fixed $v$ | $\Delta_{\text{MV}}$ |
|---|---:|---:|---:|
| 0.90 | 0.778 | 0.840 | **0.733** |
| 1.00 | 0.526 | 0.617 | **0.460** |
| 1.10 | 0.209 | 0.256 | **0.141** |

---

## 12. Complete Worked Solutions to All Practice Questions (20.1–20.23)

*Problem statements are condensed, with all parameters preserved. Numerical answers were computed in Python at full precision and then rounded.*

---

### Question 20.1
**Problem:** What smile is likely when (a) both tails are less heavy than lognormal; (b) the right tail is heavier and the left tail less heavy?

**Solution:**

**(a)** Both OTM calls and OTM puts are worth less than under lognormality, so volatility is **lower at both ends**: a **frown** (inverted U).

**(b)** OTM calls (high $K$) are worth more, and OTM puts (low $K$) less. Volatility **increases with strike**: an **upward-sloping** smile, the mirror image of equities.

---

### Question 20.2
**Problem:** What smile do jumps cause? Is it more pronounced for a 2-year or a 3-month option?

**Solution:** Jumps make both tails heavier, so they produce a **U-shaped smile** like that for currencies. (If jumps are mostly downward, the smile is also tilted.)

It is **more pronounced for the 3-month option**. Over two years jumps average out and the distribution looks like one produced by a smooth process. In the first table of Section 3.5, the 0.90 strike sits 0.9 points above the ATM volatility at 3 months. The same model gives only 0.02 points at 2 years.

---

### Question 20.3
**Problem:** A European call and put share strike and maturity. Implied volatilities are 30% for the call and 25% for the put. What trades would you do?

**Solution:** They should be equal. The call is **too expensive relative to the put**, so $c-p>S_0e^{-qT}-Ke^{-rT}$.

**Trades:** sell the call, buy the put, buy the stock ($e^{-qT}$ shares with dividends reinvested), and borrow $Ke^{-rT}$.

At maturity the short call, long put and stock are together worth exactly $K$ in every state, which repays the loan. The initial cash inflow is riskless profit.

*Illustrative* ($S_0=K=100$, $T=1$, $r=5\%$, $q=0$): $c=14.23$, $p=7.46$, so the profit today is $14.23-7.46-100+95.12=\mathbf{1.90}$.

---

### Question 20.4
**Problem:** Explain carefully why a heavier left tail and less heavy right tail give a downward-sloping smile.

**Solution:** Compare with a lognormal distribution of the same mean and standard deviation.

1. **High strike $K_2$.** A deep-OTM call pays only if $S_T>K_2$. The thin right tail makes this less likely, so its price is below the lognormal price. Since price increases with volatility, its implied volatility is **low**.
2. **Low strike $K_1$.** A deep-OTM put pays only if $S_T<K_1$. The heavy left tail makes this more likely, so its price and its implied volatility are **high**.
3. **ITM options.** By put–call parity, the ITM put at $K_2$ has the same volatility as the OTM call at $K_2$, and the ITM call at $K_1$ the same as the OTM put at $K_1$.

Volatility is therefore high at low strikes and low at high strikes for calls and puts alike: it slopes downward.

---

### Question 20.5
**Problem:** A European call has market price $\$3.00$ and BSM price (30% volatility) $\$3.50$. The BSM price of the matching put is $\$1.00$. What should the put's market price be?

**Solution:** From (20.2), pricing errors are equal:

$$p_{\text{mkt}}=p_{\text{BS}}-(c_{\text{BS}}-c_{\text{mkt}})=1.00-(3.50-3.00)=\mathbf{\$0.50}$$

Parity holds for both sets of prices, so $c-p$ must be the same number in each: $3.50-1.00=2.50=3.00-0.50$. ✓ (The common implied volatility is below 30%, since both options are cheaper than their 30% values.)

---

### Question 20.6
**Problem:** Explain "crashophobia".

**Solution:** It is Rubinstein's explanation for the equity skew. Before October 1987, implied volatility depended little on strike. After the crash, traders feared another one and paid more for deep-OTM puts, which raised volatilities at low strikes. Supporting evidence: the skew tends to steepen when the S&P 500 falls and to become less steep when it rises.

---

### Question 20.7
**Problem:** Stock at $\$20$. News tomorrow will move it up or down by $\$5$. What are the problems in using BSM for 1-month options?

**Solution:** The distribution in one month is **bimodal**, a mix of one lognormal centred near $\$25$ and one near $\$15$. BSM assumes a single lognormal and continuous price changes.

- **No single volatility works.** The smile is a frown: volatility is highest near the money and falls away on both sides.
- **Delta hedging fails.** The price will jump past any chance to rebalance.
- **Historical volatility is irrelevant** to tomorrow's move.

*Illustrative extreme case* (only 15 or 25 possible, zero rates, so $p=0.5$):

| Strike | 16 | 18 | 20 | 22 | 24 |
|---|---:|---:|---:|---:|---:|
| Call value | 4.50 | 3.50 | 2.50 | 1.50 | 0.50 |
| Implied volatility | 90% | 109% | 109% | 98% | 73% |

A better approach is to value the option in each scenario and average, as in Question 20.13.

---

### Question 20.8
**Problem:** What smile is likely for 6-month options when volatility is uncertain and **positively** correlated with the stock price?

**Solution:** An **upward-sloping** smile. When the price rises, volatility rises too, so very high prices become more likely: a heavy right tail. When the price falls, volatility falls, so very low prices become less likely: a thin left tail. High strikes get high volatilities and low strikes low ones. The $\rho=+0.7$ row in Section 11.4 shows this: 14.8% at $K/F_0=0.8$ rising to 24.5% at 1.2.

---

### Question 20.9
**Problem:** Explain the problems in testing a stock option pricing model empirically.

**Solution:**

1. **Joint hypothesis.** A test checks the model *and* market efficiency together. Rejection does not say which failed.
2. **Volatility is unobservable.** It must be estimated, from history or from other option prices, so estimation error is confused with model error.
3. **Data are not synchronous.** The option price and the stock price must be recorded at the same moment. An option that last traded at 1 p.m. cannot be compared with a 4 p.m. stock close.

Further difficulties: bid–ask spreads, unknown dividends, early exercise of American options, and thin trading in deep ITM/OTM strikes.

---

### Question 20.10
**Problem:** A central bank keeps an exchange rate between 0.97 and 1.03. What pattern of implied volatilities would you expect?

**Solution:** Both tails are cut off, so they are **thinner** than lognormal. OTM calls struck near 1.03 and OTM puts struck near 0.97 have little value. Volatility is **low away from the money**: a **frown**, provided the band is credible.

*Illustrative* (six months, density proportional to $1-x^2$ across the band, zero rates):

| Strike | 0.975 | 0.98 | 0.99 | 1.00 | 1.01 | 1.02 | 1.025 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Implied volatility | 1.52% | 1.74% | 1.94% | 1.99% | 1.92% | 1.70% | 1.48% |

**The peso problem.** If traders doubt the peg, the picture reverses. A small probability of a large break produces positive prices for options struck *outside* the band and high wing volatilities.

---

### Question 20.11
**Problem:** Why do traders call deep-OTM options "options on volatility"?

**Solution:** A deep-OTM option has no intrinsic value and a tiny price. Its value rests on the chance of a large move, which depends on volatility. A rise in volatility raises its price by a **large percentage**, and little else affects it as much.

*Illustrative* ($S_0=100$, $T=0.25$, zero rates, volatility 20% → 25%):

| Call strike | Price at 20% | Price increase |
|---|---:|---:|
| 100 | 3.988 | 25% |
| 110 | 0.954 | 76% |
| 120 | 0.147 | 199% |
| 130 | 0.0155 | 497% |

*Caveat:* the *dollar* vega is still largest near the money. The statement is about **percentage** sensitivity.

---

### Question 20.12
**Problem:** A European call ($K=30$, $T=1$) has implied volatility 30%. The European put on the same stock with the same terms has 33%. What is the arbitrage? Does it require lognormality?

**Solution:** The put is **too expensive relative to the call**: $p_{\text{mkt}}-c_{\text{mkt}}>Ke^{-rT}-S_0e^{-qT}$.

**Trades:** **buy the call, sell the put, short the stock**, and invest the net proceeds at the risk-free rate.

At maturity:
- If $S_T>K$: exercise the call, pay $K$, and return the share.
- If $S_T\le K$: the put is exercised against you, you pay $K$, and return the share.

Either way you pay $K$, which is less than the invested proceeds have become.

*Illustrative* ($S_0=30$, $r=5\%$, $q=0$): $c=4.27$, $p=3.15$. Proceeds are $30+3.15-4.27=28.88$, and only $30e^{-0.05}=28.54$ is needed. Profit today: $\mathbf{0.34}$.

**Lognormality is not required.** BSM serves here only to translate prices into volatilities. The profit comes from **put–call parity**, which holds for any distribution. What the arbitrage does require is that the stock can be shorted cheaply and that the options are European.

---

### Question 20.13
**Problem:** Stock at $\$60$. A ruling tomorrow sends it to $\$75$ (favourable) or $\$50$ (unfavourable). Volatility afterwards is 25% if favourable and 40% if unfavourable for six months; $r=6\%$, no dividends. Find the risk-neutral probability of a favourable ruling and the 6-month implied volatilities for calls with strikes 30 to 80.

**Solution:** Ignoring one day's interest,

$$75p+50(1-p)=60\quad\Longrightarrow\quad p=\mathbf{0.4}$$

Today's call is the average of the two post-ruling values:

$$c=0.4\,c_{\text{BS}}(75,K,25\%)+0.6\,c_{\text{BS}}(50,K,40\%)$$

Then invert BSM with $S_0=60$:

| Strike | Call if favourable | Call if unfavourable | Call today | Implied volatility |
|---:|---:|---:|---:|---:|
| 30 | 45.887 | 21.001 | 30.955 | **46.7%** |
| 40 | 36.182 | 12.437 | 21.935 | **47.8%** |
| 50 | 26.502 | 6.310 | 14.387 | **47.7%** |
| 60 | 17.171 | 2.826 | 8.564 | **46.1%** |
| 70 | 9.334 | 1.161 | 4.430 | **43.2%** |
| 80 | 4.159 | 0.451 | 1.934 | **40.4%** |

**Interpretation.** The pattern is a **tilted frown**, peaking around 40–50 and falling at higher strikes. The jump creates the frown. The higher volatility in the bad state creates the equity-like tilt. The values here exceed even the 40% post-ruling volatility because the ruling itself adds variance. That is not true at every strike: at 90 the implied volatility is 38%.

---

### Question 20.14
**Problem:** Exchange rate 0.8000, volatility 12%, equal interest rates. Under lognormality, find the 3-month probabilities of six ranges. Given the usual FX smile, which are too low and which too high?

**Solution:** $\sigma\sqrt T=0.06$ and, with equal rates,

$$P(S_T<x)=N\!\left(\frac{\ln(x/0.8)+0.0018}{0.06}\right)$$

| $x$ | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 |
|---|---:|---:|---:|---:|---:|
| Argument of $N$ | −2.1955 | −1.0456 | 0.0300 | 1.0404 | 1.9931 |

| Range | Lognormal probability | Likely bias |
|---|---:|---|
| (a) below 0.70 | **1.41%** | **Too low** (heavy left tail) |
| (b) 0.70–0.75 | **13.38%** | **Too high** (intermediate move) |
| (c) 0.75–0.80 | **36.41%** | Too low (peak) |
| (d) 0.80–0.85 | **33.90%** | Too low (peak) |
| (e) 0.85–0.90 | **12.59%** | **Too high** (intermediate move) |
| (f) above 0.90 | **2.31%** | **Too low** (heavy right tail) |

**Reasoning.** The heavy tails settle (a) and (f): the estimates are too low. Probabilities sum to 1, so some of the others must be too high. Footnote 1 says which: the implied distribution is more peaked, so *intermediate* moves are over-estimated.

*Illustrative check* with a smile of $12\%+1.2[\ln(K/0.8)]^2$ (about 14.1% at 0.70 and 13.7% at 0.90): the implied probabilities are 2.04%, 11.92%, 37.24%, 34.83%, 11.24% and 2.73%, confirming every sign. The conclusion for (c) and (d) is the least robust, because it depends on how the 12% relates to the smile and on where the ranges are cut.

---

### Question 20.15
**Problem:** $S_0=40$, $r=5\%$, $T=0.5$, no dividends. The 30-strike call has implied volatility 35%, the 50-strike call 28%. Why do they differ? Price both, find the puts by parity, and find the puts' implied volatilities.

**Solution:** They differ because of the **equity skew**: the implied distribution has a heavier left tail and a thinner right tail than lognormal, so low strikes carry higher volatility.

| Strike | $\sigma$ | Call | Put $=c+Ke^{-0.025}-40$ | Put implied volatility |
|---:|---:|---:|---:|---:|
| 30 | 35% | **11.155** | $11.155+29.259-40=\mathbf{0.414}$ | **35%** |
| 50 | 28% | **0.725** | $0.725+48.765-40=\mathbf{9.491}$ | **28%** |

The put volatilities equal the call volatilities, as Section 20.1 requires.

---

### Question 20.16
**Problem:** "The Black–Scholes–Merton model is used by traders as an interpolation tool." Discuss.

**Solution:** The statement is largely right **for actively traded options**. Traders observe prices for some strikes and maturities, convert them to implied volatilities, interpolate on the volatility surface, and convert back to a price with BSM. The model's assumptions need not be true. It only has to be a convenient, monotonic map between price and a slowly varying quantity. If the whole market switched to another reasonable model, the surface would change but dollar prices would hardly move.

It is **incomplete** in three respects:

1. **Hedging.** Greeks depend on the model. An unrealistic one can hedge poorly (Section 20.6).
2. **Exotics.** With no traded neighbours there is nothing to interpolate, so the model determines the price.
3. **Extrapolation.** Beyond the last quoted strike or maturity, the user's assumptions matter again.

---

### Question 20.17
**Problem:** Use Table 20.2 to find the volatility for an 8-month option with $K/S_0=1.04$.

**Solution:** Strike weight $u=(1.04-1.00)/0.05=0.8$; time weight $w=(8-6)/(12-6)=1/3$.

- 6 months: $12.5+0.8(13.4-12.5)=13.22$
- 1 year: $13.5+0.8(14.0-13.5)=13.90$

$$\sigma=13.22+\tfrac13(13.90-13.22)=\mathbf{13.45\%}$$

*(Interpolating total variance in time gives 13.56%.)*

---

### Question 20.18
**Problem:** Stock at $\$4$, no debt, liquidation value at least $\$300{,}000$, 100,000 shares. What smile would you expect?

**Solution:** The liquidation value is at least $\$3$ per share, which acts as a **floor** on the stock price. The left tail is much **thinner** than lognormal, because lognormality allows any price down to zero. Relative to a lognormal distribution with the same standard deviation, the right tail is heavier.

The smile should be **upward sloping**: low volatility for low strikes and higher volatility for high strikes, the opposite of the usual equity pattern. No debt also means no leverage effect.

*Illustrative* ($S_T-3$ lognormal with 80% volatility, one year, zero rates):

| Strike | 3.2 | 3.5 | 4 | 4.5 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Implied volatility | 10.8% | 15.0% | 19.5% | 22.7% | 25.2% | 28.9% | 33.7% |

A put struck below $\$3$ would be worthless and have zero implied volatility.

---

### Question 20.19
**Problem:** Using currency data from the author's website, produce a table similar to Table 20.1.

**Data note.** The address printed in the book returned "404 – not found" when this guide was written (24 December 2026). The results below use the Federal Reserve's H.10 daily exchange rates from FRED instead, for the ten currencies Hull lists, from January 2005 to December 2015 (2,763 daily changes each).

**Method:** compute daily percentage changes, find their standard deviation, and count the days on which the absolute change exceeds $1,2,\ldots,6$ SDs.

**Solution** (percentage of days):

| Move larger than | EUR | GBP | JPY | AUD | **All ten pooled** | Hull | Normal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 SD | 25.81 | 25.08 | 25.41 | 20.59 | **23.85** | 23.32 | 31.73 |
| 2 SD | 5.32 | 4.20 | 4.49 | 4.09 | **4.65** | 4.67 | 4.55 |
| 3 SD | 1.16 | 1.09 | 1.27 | 1.34 | **1.22** | 1.30 | 0.27 |
| 4 SD | 0.25 | 0.43 | 0.58 | 0.69 | **0.47** | 0.49 | 0.01 |
| 5 SD | 0.07 | 0.29 | 0.18 | 0.43 | **0.23** | 0.24 | 0.00 |
| 6 SD | 0.07 | 0.18 | 0.11 | 0.22 | **0.14** | 0.13 | 0.00 |

Every currency shows heavy tails. The euro had 32 moves beyond 3 SD against about 7 expected. The pooled column is very close to Hull's, although the data source and exact dates may differ.

*Interpretation:* some of the excess comes from volatility changing over time, not from jumps on any given day. A full-sample SD is too small for 2008 and too large for 2014.

---

### Question 20.20
**Problem:** Using index data from the author's website, test whether 3-SD down moves are more frequent than 3-SD up moves.

**Data note.** The same missing-page problem applies, so FRED series are used here.

**Method:** standardise daily returns by the sample mean and SD, then count days below $-3$ and above $+3$. If large moves were symmetric, each would be "down" with probability ½, giving a one-sided binomial test.

**Solution:**

| Index and period | Daily returns | 3-SD down | 3-SD up | One-sided $p$-value |
|---|---:|---:|---:|---:|
| NASDAQ Composite, Feb 1971 – Dec 2025 | 13,843 | **135** | **99** | **0.011** |
| NASDAQ Composite, 2005 – 2024 | 5,033 | **45** | **34** | 0.13 |
| S&P 500, Dec 2016 – Dec 2025 | 2,265 | **21** | **11** | 0.055 |

**Conclusion.** Down moves are more frequent in all three samples, but only the longest is significant at 5%. A normal distribution would give about 19 in each tail for the first row, so **both** tails are heavy and the left one more so. This agrees in direction with the equity skew.

*Two cautions.* Large moves cluster in crises, so the binomial independence assumption is too generous and the true $p$-values are higher. And beyond 4 SD the counts are about even (46 down, 47 up for the long NASDAQ sample), because the biggest rallies happen in the middle of crashes.

---

### Question 20.21
**Problem:** Show that a European call and put with the same strike and maturity change in value by the same amount when volatility moves from $\sigma_1$ to $\sigma_2$ within a short period.

**Solution:** Let the prices be $c_1,p_1$ before and $c_2,p_2$ after. The period is short, so $S_0$, $r$, $q$ and $T$ are unchanged. Parity holds both times:

$$p_1+S_0e^{-qT}=c_1+Ke^{-rT},\qquad p_2+S_0e^{-qT}=c_2+Ke^{-rT}$$

Subtract the first from the second:

$$\boxed{p_2-p_1=c_2-c_1}\qquad\blacksquare$$

Dividing by $\sigma_2-\sigma_1$ and taking the limit shows that a call and put with the same terms have the **same vega**.

---

### Question 20.22
**Problem:** Exchange rate 1.0, both rates 2.5%, $T=0.5$. Volatilities at strikes 0.7, 0.8, …, 1.3 are 13, 12, 11, 10, 11, 12, 13%. Find the implied distribution as in Example 20A.1 and compare it with a flat 11.5%.

**Solution:** Take the density as constant on each interval of width 0.1. Use (20A.2) with $K$ at the midpoint and $\delta=0.05$, interpolating the midpoint volatility.

**First interval:** strikes 0.70, 0.75, 0.80 with volatilities 13%, 12.5%, 12% give calls of 0.296274, 0.246906 and 0.197615:

$$g_1=\frac{e^{0.025\times0.5}(0.296274+0.197615-2\times0.246906)}{0.05^2}=\mathbf{0.0315}$$

| Interval | $g$, smile | Probability | $g$, flat 11.5% | Probability | Smile is… |
|---|---:|---:|---:|---:|---|
| 0.7–0.8 | **0.0315** | 0.0032 | **0.0239** | 0.0024 | Higher |
| 0.8–0.9 | **0.7241** | 0.0724 | **0.9329** | 0.0933 | Lower |
| 0.9–1.0 | **4.0787** | 0.4079 | **4.2248** | 0.4225 | Lower* |
| 1.0–1.1 | **3.6766** | 0.3677 | **3.7590** | 0.3759 | Lower* |
| 1.1–1.2 | **0.7285** | 0.0729 | **0.9613** | 0.0961 | Lower |
| 1.2–1.3 | **0.0898** | 0.0090 | **0.0938** | 0.0094 | About equal |
| **Total** | | **0.9329** | | **0.9996** | |

**Comparison.** The smile puts more probability in the left tail and less in the intermediate ranges, as expected for a currency.

**\*Where did the missing 6.7% go?** The smile's probabilities total only 0.933. The cause is the **kink** at $K=1.0$, where the slope of the volatility jumps from $-0.1$ to $+0.1$. By Section 11.2 this creates a point mass of

$$K\sqrt T\,n(d_2)\,\Delta\sigma'=0.0564$$

exactly **at** 1.0. No midpoint butterfly is centred there, so none sees it. Exact differentiation of the interpolated smile accounts for everything:

| Piece | Probability |
|---|---:|
| Six intervals: 0.0040, 0.0794, 0.4024, 0.3686, 0.0780, 0.0098 | 0.9422 |
| Point mass at 1.0 | 0.0564 |
| Below 0.7 (0.0001) and above 1.3 (0.0013) | 0.0014 |
| **Total** | **1.0000** |

Assigning the point mass to the centre makes the smile's distribution **more peaked** than the flat one: $0.4024+0.3686+0.0564=0.827$ between 0.9 and 1.1, against 0.783 for the exact flat-volatility lognormal. Both tails are also heavier: $\hat P(S_T>1.3)$ is 0.0013 against 0.0005 for the flat volatility. That is the classic currency pattern: more in the centre, more in the tails, less in between.

---

### Question 20.23
**Problem:** Use Table 20.2 to find the volatility for an 11-month option with $K/S_0=0.98$.

**Solution:** Strike weight $u=(0.98-0.95)/0.05=0.6$; time weight $w=(11-6)/6=5/6$.

- 6 months: $13.3+0.6(12.5-13.3)=12.82$
- 1 year: $14.0+0.6(13.5-14.0)=13.70$

$$\sigma=12.82+\tfrac56(13.70-12.82)=\mathbf{13.55\%}$$

---

## 13. Python Toolkit

Self-contained; needs only `numpy` and `scipy`. The assertions reproduce the chapter's main results.

```python
import numpy as np
from math import log, sqrt, exp
from scipy.stats import norm
from scipy.optimize import brentq

N, n = norm.cdf, norm.pdf

def bsm(S, K, T, r, q, sig, cp=1):
    """European option value; cp = +1 for a call, -1 for a put."""
    d1 = (log(S/K) + (r - q + sig**2/2)*T) / (sig*sqrt(T))
    d2 = d1 - sig*sqrt(T)
    return cp*(S*exp(-q*T)*N(cp*d1) - K*exp(-r*T)*N(cp*d2))

def vega(S, K, T, r, q, sig):
    d1 = (log(S/K) + (r - q + sig**2/2)*T) / (sig*sqrt(T))
    return S*exp(-q*T)*sqrt(T)*n(d1)

def implied_vol(price, S, K, T, r, q, cp=1):
    return brentq(lambda s: bsm(S, K, T, r, q, s, cp) - price, 1e-4, 8, xtol=1e-12)

def surface_vol(m, t, ms, ts, table):
    """Bilinear interpolation in moneyness m and maturity t."""
    by_maturity = [np.interp(m, ms, row) for row in table]
    return float(np.interp(t, ts, by_maturity))

def implied_density(S, T, r, q, smile, edges):
    """Equation (20A.2) at the midpoint of each interval."""
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        k, d = (a + b)/2, (b - a)/2
        c1, c2, c3 = (bsm(S, x, T, r, q, smile(x)) for x in (k - d, k, k + d))
        out.append(exp(r*T)*(c1 + c3 - 2*c2)/d**2)
    return np.array(out)

def smile_density(K, F, T, s, s1, s2):
    """Section 11.1: density from vol s, slope s1 and curvature s2 at K."""
    d1 = log(F/K)/(s*sqrt(T)) + s*sqrt(T)/2
    d2 = d1 - s*sqrt(T)
    return n(d2)*(1/(K*s*sqrt(T)) + 2*d1/s*s1
                  + K*sqrt(T)*d1*d2/s*s1**2 + K*sqrt(T)*s2)

def svi_butterfly(k, a, b, rho, m, vs):
    """Section 11.2 butterfly expression for an SVI slice; must be >= 0."""
    root = np.sqrt((k - m)**2 + vs**2)
    w = a + b*(rho*(k - m) + root)
    w1 = b*(rho + (k - m)/root)
    w2 = b*vs**2/root**3
    return (1 - k*w1/(2*w))**2 - w1**2/4*(1/w + 0.25) + w2/2

def tail_table(prices):
    """Percentage of days beyond 1..6 SDs (Questions 20.19 and 20.20)."""
    x = np.asarray(prices, float)
    ret = x[1:]/x[:-1] - 1
    z = np.abs(ret)/ret.std(ddof=1)
    return [100*(z > k).mean() for k in range(1, 7)]

MS = [0.90, 0.95, 1.00, 1.05, 1.10]
TS = [1/12, 3/12, 6/12, 1, 2, 5]
TABLE_20_2 = [[14.2, 13.0, 12.0, 13.1, 14.5], [14.0, 13.0, 12.0, 13.1, 14.2],
              [14.1, 13.3, 12.5, 13.4, 14.3], [14.7, 14.0, 13.5, 14.0, 14.8],
              [15.0, 14.4, 14.0, 14.5, 15.1], [14.8, 14.6, 14.4, 14.7, 15.0]]

if __name__ == "__main__":
    ok = lambda x, y, tol: abs(x - y) <= tol
    # Example 20.1: same implied volatility for the call and the put
    p = 0.0236 + 0.59*exp(-0.05) - 0.60*exp(-0.10)
    assert ok(p, 0.0419, 5e-5)
    assert ok(implied_vol(0.0236, 0.60, 0.59, 1, 0.05, 0.10), 0.145, 5e-4)
    assert ok(implied_vol(p, 0.60, 0.59, 1, 0.05, 0.10, -1), 0.145, 5e-4)
    # Section 20.5 text, Questions 20.17 and 20.23
    vol = lambda m, t: surface_vol(m, t, MS, TS, TABLE_20_2)
    assert ok(vol(1.05, 0.75), 13.7, 1e-9)
    assert ok(vol(0.925, 1.5), 14.525, 1e-9)
    assert ok(vol(1.04, 8/12), 13.45, 5e-3)
    assert ok(vol(0.98, 11/12), 13.55, 5e-3)
    # Table 20.3, strike 50
    a = exp(0.12/12); pu = (a - 0.84)/0.32
    assert ok(implied_vol(pu*8/a, 50, 50, 1/12, 0.12, 0), 0.6915, 5e-4)
    # Example 20A.1
    smile = lambda K: 0.30 - 0.01*(K - 6)
    g = implied_density(10, 0.25, 0.03, 0, smile, np.arange(6, 15))
    hull = [.0057, .0444, .1545, .2781, .2813, .1659, .0573, .0113]
    assert np.allclose(g, hull, atol=6e-5) and ok(g.sum(), 0.9985, 5e-5)
    assert ok(smile_density(10, 10*exp(0.0075), 0.25, 0.26, -0.01, 0), 0.3031, 5e-5)
    # Question 20.13
    c = 0.4*bsm(75, 60, .5, .06, 0, .25) + 0.6*bsm(50, 60, .5, .06, 0, .40)
    assert ok(implied_vol(c, 60, 60, .5, .06, 0), 0.4605, 5e-4)
    # Question 20.22
    g = implied_density(1, 0.5, .025, .025, lambda K: .10 + .1*abs(K - 1),
                        np.linspace(0.7, 1.3, 7))
    assert np.allclose(g, [.0315, .7241, 4.0787, 3.6766, .7285, .0898], atol=1e-4)
    # Section 11.3: SVI slice with butterfly arbitrage
    k = np.linspace(-1.5, 1.5, 3001)
    assert svi_butterfly(k, -.0410, .1331, .3060, .3586, .4153).min() < -0.03
    print("all checks passed")
```

---

## 14. Formula Sheet, Pitfalls & Mastery Checklist

### 14.1 Formula Sheet

| Result | Formula |
|---|---|
| Parity (20.1) | $p+S_0e^{-qT}=c+Ke^{-rT}$ |
| Equal pricing errors (20.2) | $p_{\text{BS}}-p_{\text{mkt}}=c_{\text{BS}}-c_{\text{mkt}}$ |
| Maturity-adjusted moneyness | $\frac1{\sqrt T}\ln\frac K{F_0}$ |
| Forward volatility | $\sqrt{(\sigma_2^2T_2-\sigma_1^2T_1)/(T_2-T_1)}$ |
| Minimum variance delta | $\Delta_{\text{BSM}}+\mathcal V_{\text{BSM}}\,\partial E(\sigma_{\text{imp}})/\partial S$ |
| Density (20A.1) | $g(K)=e^{rT}\,\partial^2c/\partial K^2$ |
| Butterfly estimate (20A.2) | $g(K)=e^{rT}(c_1+c_3-2c_2)/\delta^2$ |
| Digital call with skew | $e^{-rT}N(d_2)-\mathcal V\,\sigma'(K)$ |
| Dupire local variance | $\dfrac{c_T+qc+(r-q)Kc_K}{\frac12K^2c_{KK}}$ |
| Smile from moments | $\sigma\left[1-\frac{\gamma_1}6d_1-\frac{\gamma_2}{24}(1-d_1^2)\right]$ |

**Shape decoder**

| Left tail | Right tail | Smile | Typical case |
|---|---|---|---|
| Heavy | Heavy | U-shaped | Currencies; jumps |
| Heavy | Thin | Downward | Equities |
| Thin | Heavy | Upward | Positive price–volatility correlation; price floor |
| Thin | Thin | Frown | Binary event; credible currency band |

### 14.2 Common Mistakes

1. **Thinking calls and puts have separate smiles.** Same strike and maturity means the same volatility.
2. **Reading the wrong tail.** Low strikes describe the *left* tail, even for ITM calls.
3. **Assuming that parity arbitrage needs lognormality.** It needs only parity.
4. **Treating the implied distribution as a forecast.** It is risk-neutral, so it contains risk premia.
5. **Saying "heavy tails" and forgetting the peak.** With equal standard deviations, intermediate moves must be less likely.
6. **Getting the sign of the MV correction wrong.** For equities $\Delta_{\text{MV}}<\Delta_{\text{BSM}}$, so put hedges get *larger* in absolute size.
7. **Pricing digitals with $e^{-rT}N(d_2)$ at the strike's volatility.** The skew term is missing.
8. **Computing butterflies from rounded prices.** Second differences magnify rounding error.
9. **Ignoring kinks** when a linearly interpolated smile is differentiated.
10. **Believing that a perfect fit to vanillas validates a model** for hedging or exotics.

### 14.3 Mastery Checklist

Before moving to **Chapter 21 (Basic Numerical Procedures)**, make sure you can do each of these without notes:

1. **Parity:** Prove (20.2) and explain why it needs no distributional assumption.
2. **Decoding:** Go from any tail description to a smile shape, and back, using OTM options.
3. **Evidence:** Explain what *each* row of Table 20.1 says, including the 1-SD row.
4. **Causes:** Give three explanations for the equity skew with their causal directions, and say why smiles flatten with maturity.
5. **Surface:** Interpolate Table 20.2 bilinearly and explain the case for total variance.
6. **Hedging:** Derive the minimum variance delta as a regression coefficient, and rank the sticky-strike, sticky-moneyness and local volatility deltas.
7. **Role of the model:** Say when BSM is only an interpolator and when the model really matters.
8. **Frown:** Rebuild Table 20.3 from the binomial model.
9. **Density:** Derive (20A.1) by differentiation and (20A.2) from a butterfly, then reproduce $g_1=0.0057$.
10. **Advanced:** State the butterfly and calendar conditions, explain the digital's skew correction, and match each parameter ($\rho$, volatility of volatility, jumps) to a feature of the smile.
