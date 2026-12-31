# Chapter 29: Interest Rate Derivatives: The Standard Market Models — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 29 (pp. 688–706)

> **Chapter Thesis:** Three products dominate the over-the-counter interest rate option market: bond options, caps/floors and European swaptions. The market prices all three with **one formula, Black's model, applied to three different variables**: the forward bond price, the forward interest rate and the forward swap rate. Each use is rigorous because a suitable numeraire makes that variable a martingale, so its expected value equals its forward value and discounting can be done outside the expectation. The price of this simplicity is that the three models contradict one another, and none of them says how the whole yield curve moves.

**Conventions used throughout**

- $P(0,T)$ is the risk-free (OIS) discount factor. Zero rates are continuously compounded unless stated otherwise. Cap, floor and swap rates are compounded at the payment frequency.
- $\sigma$ with any subscript is a lognormal (Black) volatility. $\sigma^*$ is a normal (Bachelier) volatility. $N(\cdot)$ is the cumulative normal distribution and $N'(\cdot)$ its density.
- Every number was recomputed in Python at full precision and rounded only for display.
- Example, figure and equation numbers are those of the 11th Global Edition: Examples 29.1–29.4, Figures 29.1–29.2, Business Snapshots 29.1–29.2, equations (29.1)–(29.11). The chapter prints no numbered tables.
- "Section 29.x" always means a section of Hull's chapter. Other section numbers refer to this guide. Material that goes beyond the book is in Section 7 or marked *(beyond Hull)*.

---

## Table of Contents

1. [Big-Picture Foundations](#1-big-picture-foundations)
2. [Section 29.1 — Bond Options](#2-section-291--bond-options)
3. [Section 29.2 — Interest Rate Caps and Floors](#3-section-292--interest-rate-caps-and-floors)
4. [Section 29.3 — European Swap Options](#4-section-293--european-swap-options)
5. [Section 29.4 — Hedging Interest Rate Derivatives](#5-section-294--hedging-interest-rate-derivatives)
6. [What the Standard Models Cannot Do](#6-what-the-standard-models-cannot-do)
7. [Advanced Extensions](#7-advanced-extensions)
8. [Complete Worked Solutions to All Practice Questions (29.1–29.24)](#8-complete-worked-solutions-to-all-practice-questions-2912924)
9. [Python Toolkit](#9-python-toolkit)
10. [Formula Sheet, Pitfalls & Mastery Checklist](#10-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big-Picture Foundations

### 1.1 Why Interest Rate Derivatives Are Harder

Hull gives four reasons why they are harder to value than equity and currency derivatives.

| Reason | What it means in practice |
|---|---|
| An individual rate behaves in a more complicated way than a stock price or exchange rate | Rates tend to mean-revert, and they can be negative |
| Many products need a model of the **entire zero curve** | The underlying is a curve, not a number |
| Different points on the curve have different volatilities | One $\sigma$ is not enough |
| Rates are used for **discounting** as well as for defining the payoff | The discount factor and the payoff are correlated |

The standard market models avoid the second and third problems by looking at one rate or price at a time. They solve the fourth with a change of numeraire.

### 1.2 One Formula, Three Underlyings

If $\ln V$ is normal with standard deviation $s$, equation (15A.1) gives

$$E[\max(V-K,0)]=E(V)N(d_1)-KN(d_2),\qquad d_{1,2}=\frac{\ln[E(V)/K]\pm s^2/2}{s}$$

Everything in the chapter is this result with different inputs:

| | Bond option | Caplet | Payer swaption |
|---|---|---|---|
| Lognormal variable $V$ | Bond price $B_T$ | Rate $R_k$ | Swap rate $s_T$ |
| Its forward value | $F_B$ | $F_k$ | $s_F$ |
| Numeraire | $P(t,T)$ | $P(t,t_{k+1})$ | Annuity $A(t)$ |
| Multiplier outside the bracket | $P(0,T)$ | $L\delta_kP(0,t_{k+1})$ | $LA$ |
| Standard deviation $s$ | $\sigma_B\sqrt T$ | $\sigma_k\sqrt{t_k}$ | $\sigma\sqrt T$ |
| Equation | (29.1) | (29.7) | (29.10) |

> **The key habit:** ask two separate questions. *When is the variable observed?* That date goes inside $\sqrt{\cdot}$. *When is the money paid?* That date goes into the discount factor.

### 1.3 Who Wants What

| Position | View or need | Equivalent bond position |
|---|---|---|
| Long **cap** or **payer** swaption | Protection against **rising** rates | Long **put** on a bond |
| Long **floor** or **receiver** swaption | Protection against **falling** rates | Long **call** on a bond |

---

## 2. Section 29.1 — Bond Options

A **bond option** is an option to buy or sell a particular bond by a particular date for a particular price.

### 2.1 Embedded Bond Options

| Instrument | Embedded option | Who holds it | Effect |
|---|---|---|---|
| **Callable bond** | Call on the bond | Issuer | Higher yield than a similar bond with no call |
| **Puttable (retractable) bond** | Put on the bond | Investor | Lower yield |
| **Fixed-rate deposit redeemable without penalty** | American put at face value | Depositor | Lower deposit rate |
| **Loan or mortgage with prepayment privilege** | Call on the loan | Borrower | Higher loan rate |
| **Loan commitment** | Put on a bond at face value | Potential borrower | Normally charged for by a fee or in the rate |

**Callable bonds.** The issuer usually cannot call in the first few years, the **lock-out period**. After that the call price normally declines with time. Hull's 10-year example:

| Years | 1–2 | 3–4 | 5–6 | 7–8 | 9–10 |
|---|---:|---:|---:|---:|---:|
| Call price | Not callable | 110 | 107.5 | 106 | 103 |

**Loan commitment.** A bank quotes a 5-year rate of 3%, good for 2 months. The client can "sell" a 5-year bond with a 3% coupon to the bank at face value at any time in the next 2 months. If market rates rise to 4%, that bond is worth less than face value, so the client exercises by taking the loan.

> **Decomposition:** callable bond = straight bond − call. Puttable bond = straight bond + put. Whoever owns the option pays for it through the yield.

### 2.2 European Bond Options: Black's Model

Assume the bond price at the option maturity $T$ is lognormal, with the forward bond price $F_B$ having volatility $\sigma_B$:

$$\boxed{c=P(0,T)\left[F_BN(d_1)-KN(d_2)\right]}\tag{29.1}$$

$$\boxed{p=P(0,T)\left[KN(-d_2)-F_BN(-d_1)\right]}\tag{29.2}$$

$$d_1=\frac{\ln(F_B/K)+\sigma_B^2T/2}{\sigma_B\sqrt T},\qquad d_2=d_1-\sigma_B\sqrt T$$

The forward price comes from the spot price $B_0$ and the present value $I$ of the coupons paid **during the option's life**:

$$F_B=\frac{B_0-I}{P(0,T)}\tag{29.3}$$

**Why this works.** Buy the bond for $B_0$ and borrow $I$ against the coupons. The net outlay $B_0-I$, financed to time $T$, costs $(B_0-I)/P(0,T)$. That must be the forward price.

### 2.3 Cash Price or Quoted Price?

- $B_0$ and $F_B$ are always **cash (dirty)** prices.
- $K$ must also be a cash price. If the contract states the strike as a **quoted (clean)** price, which is more common, use

$$K_{\text{cash}}=K_{\text{quoted}}+\text{accrued interest at the option's expiration date}$$

> **Trap:** the accrued interest is measured at *option expiry*, not today.

### 2.4 Example 29.1 — A 10-Month Call

The bond has 9.75 years to maturity, face value $\$1{,}000$ and a 10% semiannual coupon. The cash price is $\$960$. Coupons of $\$50$ arrive in 3 and 9 months. Zero rates are 9.0% (3 months), 9.5% (9 months) and 10% (10 months). $K=\$1{,}000$ and $\sigma_B=9\%$.

**Step 1 — PV of coupons:** $I=50e^{-0.25\times0.09}+50e^{-0.75\times0.095}=95.45$

**Step 2 — Forward price:** $F_B=(960-95.45)e^{0.1\times0.8333}=939.68$

**Step 3 — Price:** $P(0,T)=e^{-0.1\times10/12}=0.9200$, $\;T=0.8333$.

| Strike is a… | $K$ used | $d_1$ | $d_2$ | Call price |
|---|---:|---:|---:|---:|
| **(a)** Cash price | $1{,}000$ | $-0.7161$ | $-0.7983$ | $\mathbf{\$9.49}$ |
| **(b)** Quoted price | $1{,}000+100\times\frac1{12}=1{,}008.33$ | $-0.8171$ | $-0.8993$ | $\mathbf{\$7.97}$ |

The option expires 1 month after a coupon date, hence one month of accrued interest in (b). The current accrued interest of $\$25$ (quoted price $\$935$) plays no part in the calculation.

### 2.5 The Shape of Bond Price Volatility

**Figure 29.1.** The standard deviation of $\ln B_t$ is zero today (the price is known) and zero at the bond's maturity (the price equals face value). In between it rises and then falls.

**Figure 29.2.** The volatility to use in Black's model is

$$\sigma_B=\frac{\text{standard deviation of }\ln B_T}{\sqrt T}$$

With the bond held fixed, $\sigma_B$ **declines** as the option's life increases. Section 2.8 explains why this makes Black's model inconsistent across option maturities.

```
 Std dev of ln(B)  (Fig 29.1)             sigma_B  (Fig 29.2)
   |        ____                            |*
   |     .-'    '-.                         |   *
   |   .'          '.                       |      *
   |  /              '.                     |         *
   | /                  \                   |            *
   |/____________________\__ time           |_______________*__ option life
   0                  bond maturity         0           bond maturity
```

**A model that produces both figures** *(beyond Hull)*. Suppose the zero curve makes only small parallel moves, with a normal volatility of 1% per year. For a 10-year zero-coupon bond, $\sigma_B\approx0.01(10-T)$ and the standard deviation is $0.01(10-T)\sqrt T$:

| Option life $T$ (years) | 0 | 1 | 2 | 3.33 | 5 | 7 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard deviation (Fig. 29.1) | 0% | 9.00% | 11.31% | **12.17%** | 11.18% | 7.94% | 3.00% | 0% |
| $\sigma_B$ (Fig. 29.2) | 10% | 9% | 8% | 6.67% | 5% | 3% | 1% | 0% |

Setting the derivative of $(M-T)\sqrt T$ to zero puts the peak at $T=M/3$, one third of the bond's life.

### 2.6 Yield Volatilities

Traders often quote **yield** volatilities. Let $D$ be the modified duration, *at the option's maturity*, of the bond underlying the option, and let $y_F$ be the forward yield. Then

$$\frac{\Delta F_B}{F_B}\approx-D\,\Delta y_F=-D\,y_F\,\frac{\Delta y_F}{y_F}$$

Taking standard deviations of the two proportional changes:

$$\boxed{\sigma_B=D\,y_0\,\sigma_y}\tag{29.4}$$

where $y_0$ is the initial forward yield.

**Hull's example:** $D=5$, $y_0=8\%$, $\sigma_y=20\%$ gives $\sigma_B=5\times0.08\times0.2=8\%$.

**Why traders prefer yield volatilities.** Price volatility changes with the option's life because $D$ shrinks (Figure 29.2). Yield volatility strips out $D$ and is more constant across options, just as implied volatility is more stable than option price.

> **Note:** in $D\,y_0\,\sigma_y$, the duration and yield must share the same compounding. With semiannual compounding, $D$ is the Macaulay duration divided by $1+y_0/2$.

### 2.7 Example 29.2 — A Put Priced from Yield Volatility

A 2.25-year European put on a 10-year bond with an 8% semiannual coupon and principal 100. $K=115$, forward yield volatility 20%, zero curve flat at 5% (continuous). The bond's price today is 122.82.

| Strike is a… | $K$ used | Put price |
|---|---:|---:|
| Quoted price | $115+2=117$ | $\mathbf{\$2.36}$ |
| Cash price | $115$ | $\mathbf{\$1.74}$ |

The full manual calculation is Question 29.16. The put is worth more with a quoted strike because the holder receives accrued interest as well as 115.

### 2.8 Why Black's Model Is Inconsistent Across Option Maturities

Each use of (29.1) assumes that the bond price is lognormal at *that option's* maturity. Price options on the **same bond** with maturities $T_1<T_2$ and the assumptions collide. There are three separate reasons.

**1. Pull to par rules out a constant $\sigma_B$.** With one constant volatility, the variance of $\ln B_T$ is $\sigma_B^2T$, which grows for ever. The true variance must return to zero at $T_{\text{bond}}$, because the price is then the known face value. So $\sigma_B\to0$ as $T\to T_{\text{bond}}$, and a volatility that is right for $T_1$ is wrong for $T_2$.

**2. Sensible yield dynamics give each maturity its own volatility** *(beyond Hull)*. For a zero-coupon bond, $\ln B_T=-y_T(T_{\text{bond}}-T)$.

| Assumption about the yield | Consequence for the bond price |
|---|---|
| Constant **normal** yield volatility $s$ | $B_T$ is lognormal, but with $\sigma_B(T)=s\,(T_{\text{bond}}-T)$: a different number for every $T$ |
| Constant **lognormal** yield volatility $\sigma_y$ | $\ln B_T$ is minus a lognormal variable, so $B_T$ is not lognormal at *any* $T$. Equation (29.4), $\sigma_B(T)=D(T)\,y_0\,\sigma_y$, is only a first-order match |

**3. Coupons break the lognormal shape itself** *(beyond Hull)*. Suppose a coupon $C$ is paid at $\tau$, with $T_1<\tau<T_2$. The two forward prices are linked exactly by

$$F_B(t,T_2)=\frac{P(t,T_1)}{P(t,T_2)}\left[F_B(t,T_1)-C\,\frac{P(t,\tau)}{P(t,T_1)}\right]$$

Even if the discount-factor ratios were constant, a lognormal $F_B(t,T_1)$ would make $F_B(t,T_2)$ a lognormal variable *minus a constant*. That is not lognormal, so the two Black models cannot both hold exactly.

**How large is the error?** Use the Section 2.5 model: a 10-year zero-coupon bond, 1% normal yield volatility and a 5% forward yield. The 5-year option correctly has $\sigma_B=5\%$. Now apply that figure to a 9-year option:

| 9-year option | Using $\sigma_B=5\%$ | Correct $\sigma_B=1\%$ |
|---|---:|---:|
| Standard deviation of $\ln B_T$ | 15% | 3% |
| Option struck at the forward, as % of $P(0,T)F_B$ | 5.98% | 1.20% |
| Probability that the last year's yield is negative | 34.2% | 4.6% |

> **What is and is not wrong.** Each Black price is arbitrage-free on its own, because $F_B(t,T)$ is a martingale under its own measure (Section 7.1). A term structure model can even make a zero-coupon bond lognormal at every date, provided the volatility declines. What fails is treating $\sigma_B$ as a property of the *bond*. It belongs to the pair (bond, option maturity). Desks therefore quote yield volatilities and convert with $D(T)$, or use one term structure model for all maturities.

---

## 3. Section 29.2 — Interest Rate Caps and Floors

### 3.1 What They Do

- **Cap:** a series of call options on a floating rate. It places a ceiling on a floating-rate borrower's cost.
- **Floor:** a series of put options on a floating rate. It places a minimum on a floating-rate investor's income.
- **Tenor:** the time between resets, for example three months.

On a principal of $\$10$ million with quarterly resets:

| | Strike | Reference rate | Payoff |
|---|---:|---:|---|
| Cap | 3% | 4% | $0.25\times\$10{,}000{,}000\times(0.04-0.03)=\$25{,}000$ |
| Floor | 2% | 1.5% | $0.25\times\$10{,}000{,}000\times(0.02-0.015)=\$12{,}500$ |

If the loan rate is the reference rate plus a spread (say 25 basis points), the cap limits only the reference rate. The spread is still paid.

**Which reference rate?** LIBOR was the traditional choice. Hull expects rates calculated from overnight rates to become more popular as LIBOR is phased out. Sections 3.2–3.9 assume a rate **set in advance** of each period, as LIBOR was. Section 3.10 covers overnight-based rates.

### 3.2 The Cap as a Portfolio of Rate Options

Reset dates are $t_1,\dots,t_n$ and $t_{n+1}=T$. $R_k$ is observed at $t_k$ and covers $t_k$ to $t_{k+1}$. With $\delta_k=t_{k+1}-t_k$, the payoff at $t_{k+1}$ is

$$L\delta_k\max(R_k-R_K,0)\tag{29.5}$$

Each of these $n$ calls is a **caplet**. Rates are observed at $t_1,\dots,t_n$ and paid at $t_2,\dots,t_{n+1}$.

```
 0          t1          t2          t3        ...   tn         t(n+1)=T
 |----------|-----------|-----------|----- ... -----|-----------|
            observe R1  pay on R1   pay on R2                   pay on Rn
                        observe R2  observe R3
 no payoff at t1: that period's rate is already known at time 0
```

> **Count the caplets.** A 5-year quarterly cap starting today has $19$ caplets, not $20$. A 5-year semiannual cap has $9$.

### 3.3 The Cap as a Portfolio of Bond Options

A payoff at $t_{k+1}$, known at $t_k$, is worth its discounted amount at $t_k$:

$$\frac{L\delta_k}{1+R_k\delta_k}\max(R_k-R_K,0)$$

Add and subtract 1 inside, using $\delta_kR_k-\delta_kR_K=(1+R_k\delta_k)-(1+R_K\delta_k)$:

$$\boxed{\max\left[L-\frac{L(1+R_K\delta_k)}{1+R_k\delta_k},\,0\right]}\tag{29.6}$$

The fraction is the value at $t_k$ of a zero-coupon bond paying $L(1+R_K\delta_k)$ at $t_{k+1}$. So:

> **A caplet is a European put, maturing at $t_k$ with strike $L$, on a zero-coupon bond maturing at $t_{k+1}$ with face value $L(1+R_K\delta_k)$.** A cap is a portfolio of such puts, and a floor is a portfolio of the matching calls.

**Numerical check.** Take $L=\$10$ million, $R_K=8\%$, $\delta=0.25$ and suppose $R_k=9\%$.

- *Rate view:* the payoff is $0.25\times10{,}000{,}000\times0.01=\$25{,}000$ at $t_{k+1}$, worth $25{,}000/1.0225=\$24{,}449.88$ at $t_k$.
- *Bond view:* the bond pays $\$10{,}200{,}000$ at $t_{k+1}$ and is worth $10{,}200{,}000/1.0225=\$9{,}975{,}550.12$. The put pays $10{,}000{,}000-9{,}975{,}550.12=\$24{,}449.88$. ✓

**A caveat** *(beyond Hull)*. The step discounts at $R_k$ itself, so it treats the reference rate as the rate used for discounting. If the reference rate contains a credit spread over OIS, the bond equivalence is only approximate. The caplet formula (29.7) does not need this assumption.

### 3.4 Floors and Collars

- A **floorlet** pays $L\delta_k\max(R_K-R_k,0)$ at $t_{k+1}$.
- A **collar** is a long cap plus a short floor. It keeps the borrower's reference rate between the floor strike and the cap strike. It is usually built so that the two premiums are equal, giving a **zero-cost collar**.

| Reference rate | Long cap ($K_c$) | Short floor ($K_f$) | Borrower's effective rate |
|---|---|---|---|
| $R<K_f$ | 0 | $-(K_f-R)$ | $K_f$ |
| $K_f\le R\le K_c$ | 0 | 0 | $R$ |
| $R>K_c$ | $R-K_c$ | 0 | $K_c$ |

"Zero cost" does not mean free. The borrower has given up the benefit of rates below $K_f$.

### 3.5 Put–Call Parity (Business Snapshot 29.1)

$$\boxed{\text{Value of cap}=\text{Value of floor}+\text{Value of swap}}$$

The cap and floor have the same strike $R_K$. The swap receives floating and pays $R_K$, with **no exchange on the first reset date**. All three have the same life and payment frequency.

**Proof.** Long cap plus short floor pays $R-R_K$ when $R>R_K$, and $-(R_K-R)=R-R_K$ when $R<R_K$. The cash flow is always $R-R_K$, which is the swap's cash flow.

**The adjustment.** A normal LIBOR swap *does* have a payment on the first reset date, set by the rate at time zero. A cap normally does not. The swap in the parity relation must have that first payment removed.

### 3.6 Valuation: Black's Model for Caplets

$$\boxed{\text{Caplet}=L\delta_kP(0,t_{k+1})\left[F_kN(d_1)-R_KN(d_2)\right]}\tag{29.7}$$

$$\boxed{\text{Floorlet}=L\delta_kP(0,t_{k+1})\left[R_KN(-d_2)-F_kN(-d_1)\right]}\tag{29.8}$$

$$d_1=\frac{\ln(F_k/R_K)+\sigma_k^2t_k/2}{\sigma_k\sqrt{t_k}},\qquad d_2=d_1-\sigma_k\sqrt{t_k}$$

$F_k$ is today's forward rate for $t_k$ to $t_{k+1}$ and $\sigma_k$ its volatility. The volatility is scaled by $\sqrt{t_k}$ (observation) and the discounting runs to $t_{k+1}$ (payment).

### 3.7 Example 29.3 — One Caplet

$L=\$10$ million, $R_K=8\%$, $F_k=7\%$ (both quarterly), $\sigma_k=20\%$, $t_k=1$, $t_{k+1}=1.25$, zero rates 6.5% continuous.

$$P(0,1.25)=e^{-0.065\times1.25}=0.9220$$

$$d_1=\frac{\ln(0.07/0.08)+0.2^2\times1/2}{0.20\times1}=-0.5677,\qquad d_2=-0.7677$$

$$0.25\times10\times0.9220\left[0.07N(-0.5677)-0.08N(-0.7677)\right]=0.00519\text{ million}=\mathbf{\$5{,}190}$$

**Parity check.** The matching floorlet is worth $\$28{,}239$. The difference is $-\$23{,}049$, which equals $0.25\times10{,}000{,}000\times0.9220\times(0.07-0.08)$. ✓

### 3.8 Spot Volatilities and Flat Volatilities

| | Spot volatilities | Flat volatilities |
|---|---|---|
| What varies | A different $\sigma_k$ for each **caplet** | One $\sigma$ for all caplets in a cap, but a different one for each **cap maturity** |
| Behaviour | More variable with maturity | Smoother: akin to cumulative averages of spot volatilities |
| Main use | Spotting cheap or expensive caplets; pricing nonstandard caps | Market quotation |

> **Consequence:** under flat volatilities the *same* caplet is given different volatilities depending on which cap contains it. Flat volatility is a quoting convention, not a model.

**Worked bootstrap** *(beyond Hull)*. Annual resets, all forwards 5%, zero curve flat at 5% continuous, at-the-money caps on 100.

| Cap maturity | Flat vol | Cap price | Value of last caplet | Spot vol of last caplet |
|---:|---:|---:|---:|---:|
| 2 years | 18.0% | 0.3244 | 0.3244 | 18.00% |
| 3 years | 20.0% | 0.8444 | 0.5199 | 21.50% |
| 4 years | 20.5% | 1.4422 | 0.5978 | 21.25% |
| 5 years | 20.0% | 2.0246 | 0.5824 | 18.85% |

Each last-caplet value is the difference between consecutive cap prices, and its implied volatility is the spot volatility. When the flat curve rises, spot is above flat. When it falls, spot is below. This is the usual marginal-versus-average relationship.

**A no-arbitrage limit.** A longer cap cannot be cheaper than a shorter one with the same strike and tenor. Here the 5-year flat volatility cannot fall below about **14.2%**, or the last caplet would have a negative price.

**Smile.** Caplet implied volatilities also vary with strike. Some analysts model this with SABR (Section 27.2 of Hull). See Section 7.6.

### 3.9 Theoretical Justification

Use the zero-coupon bond maturing at $t_{k+1}$ as numeraire. Two results from Section 28.4 finish the argument.

1. **Pricing**, equation (28.20): value today = $P(0,t_{k+1})\times$ expected payoff at $t_{k+1}$. Hence

$$\text{Caplet}=L\delta_kP(0,t_{k+1})\,E_{k+1}[\max(R_k-R_K,0)]\tag{29.9}$$

2. **Martingale**, equation (28.22): $E_{k+1}(R_k)=F_k$.

If $F_k$ has constant volatility $\sigma_k$, then $R_k$ is lognormal with standard deviation of $\ln R_k$ equal to $\sigma_k\sqrt{t_k}$. Equation (15A.1) with $E_{k+1}(R_k)=F_k$ gives (29.7). $\blacksquare$

Hull stresses that $R_k$ and $F_k$ may come from **any** yield curve. It need not be the risk-free curve that gives $P(0,t_{k+1})$.

> **What was solved.** Rates appear in both the payoff and the discounting. Under this numeraire the discount factor leaves the expectation, and the correlation between the two is absorbed into the measure.

### 3.10 Practical Refinements

**DerivaGem's payment dates.** The software works *back* from the end of the cap. The first caplet covers between 0.5 and 1.5 regular periods. For a quarterly cap from 1.22 to 2.80 years there are six caplets: 2.55–2.80, 2.30–2.55, 2.05–2.30, 1.80–2.05, 1.55–1.80 and 1.22–1.55 years.

**Day counts.** Replace $\delta_k$ by the accrual fraction $a_k$ in the cap's convention. For May 1 to August 1 under actual/360, $a_k=92/360=0.2556$. The forward rate must use the same convention:

$$1+a_kF_k=\frac{P(0,t_k)}{P(0,t_{k+1})}$$

**Negative rates.** Rates became negative in several currencies from 2014: by mid-2016 in the Swedish krona, Danish krone, yen, euro and Swiss franc. A lognormal rate cannot be negative, so two alternatives are used.

| Model | Assumption | How to use it |
|---|---|---|
| **Shifted lognormal** | $R_k+\alpha$ is lognormal | Replace $F_k$ by $F_k+\alpha$ and $R_K$ by $R_K+\alpha$ in (29.7) and (29.8) |
| **Bachelier normal** | $dF_k=\sigma_k^*\,dz$, not $dF_k=\sigma_kF_k\,dz$ | Use the formulas below |

$$\text{Caplet}=L\delta_kP(0,t_{k+1})\left[(F_k-R_K)N(d)+\sigma_k^*\sqrt{t_k}\,N'(d)\right]$$

$$\text{Floorlet}=L\delta_kP(0,t_{k+1})\left[(R_K-F_k)N(-d)+\sigma_k^*\sqrt{t_k}\,N'(d)\right],\qquad d=\frac{F_k-R_K}{\sigma_k^*\sqrt{t_k}}$$

Both processes have zero drift, so both are martingales, as the numeraire argument requires. The two volatilities are on different scales: for a 3% forward rate, $\sigma_k=33\%$ corresponds to $\sigma_k^*$ of about 1%.

*Illustration (beyond Hull).* $F=-0.20\%$, $R_K=0\%$, $\sigma^*=0.60\%$, $t_k=2$, $t_{k+1}=2.25$, $L=\$10$ million, zero rates $-0.30\%$. Black's formula fails because $\ln(F/K)$ is undefined. Here $d=-0.2357$ and $P(0,2.25)=1.00677$, which exceeds 1. The caplet is worth $\$6{,}239$ and the floorlet $\$11{,}273$. Their difference is $-\$5{,}034$, as parity requires. A shifted lognormal model with $\alpha=2\%$ matches the caplet with a volatility of 31.9% for the *shifted* rate, but it does not let the rate fall below $-2\%$.

**Backward-looking reference rates.** Overnight-based rates are not known until the *end* of the period. Hull's "quick and dirty" adjustment is:

- Define $F_k$ as the forward rate for $t_k$ to $t_{k+1}$ from the OIS zero curve.
- Replace $t_k$ by $0.5(t_k+t_{k+1})$ in $d_1$ and $d_2$, because the overnight rates are observed halfway through the period on average.

If the current period is already under way, put the known overnight rates into $F_k$ and replace $t_k$ by the average time until the remaining ones are observed. Applied to Example 29.3, $t_k=1$ becomes $1.125$ and the price rises from $\$5{,}190$ to $\$5{,}863$. Section 7.5 refines this.

---

## 4. Section 29.3 — European Swap Options

### 4.1 What They Are

A **swaption** gives the right to enter into a certain interest rate swap at a certain future time.

- **Payer swaption:** the right to pay fixed $s_K$ and receive floating. It gains when rates rise.
- **Receiver swaption:** the right to receive fixed $s_K$ and pay floating. It gains when rates fall.

**Hull's corporate example.** In 6 months a company will take a 5-year floating-rate loan and swap it to fixed. It buys a swaption to pay 3%.

| 5-year swap rate in 6 months | Action |
|---|---|
| Below 3% | Let the swaption lapse and swap at the lower market rate |
| Above 3% | Exercise and pay 3% |

| | Forward (deferred) swap | Swaption |
|---|---|---|
| Up-front cost | None | Premium |
| Obligation? | Yes | No |
| Benefits from a favourable move? | No | Yes |

The comparison is the same as a currency forward versus a currency option.

### 4.2 Swaptions as Bond Options (Business Snapshot 29.2)

A swap exchanges a fixed-rate bond for a floating-rate bond, and at the start of the swap the floating-rate bond is worth the principal. Therefore:

| Swaption | Bond option (strike = principal) |
|---|---|
| **Payer** (pay fixed, receive floating) | **Put** on the fixed-rate bond |
| **Receiver** (receive fixed, pay floating) | **Call** on the fixed-rate bond |

### 4.3 Valuation

The swap lasts $n$ years from time $T$ with $m$ payments per year at $T_1,\dots,T_{mn}$, where $T_i\approx T+i/m$. If the market swap rate at $T$ is $s_T$, a payer swaption is worth a series of $mn$ equal cash flows of

$$\frac Lm\max(s_T-s_K,0)$$

This is a **single option** whose payoff is paid repeatedly. A cap, in contrast, is a *portfolio* of separate options. Define the annuity

$$A=\frac1m\sum_{i=1}^{mn}P(0,T_i)$$

Then

$$\boxed{\text{Payer}=LA\left[s_FN(d_1)-s_KN(d_2)\right]}\tag{29.10}$$

$$\boxed{\text{Receiver}=LA\left[s_KN(-d_2)-s_FN(-d_1)\right]}\tag{29.11}$$

$$d_1=\frac{\ln(s_F/s_K)+\sigma^2T/2}{\sigma\sqrt T},\qquad d_2=d_1-\sigma\sqrt T$$

$s_F$ is the forward swap rate and $\sigma$ its volatility. $T$ is the **option** maturity; the swap's life enters only through $A$ and $s_F$.

### 4.4 Example 29.4 — A 5-Year Option on a 3-Year Swap

Zero curve flat at 6% continuous. The holder can pay 6.2% on a 3-year semiannual swap starting in 5 years, $L=\$100$ million. The forward swap rate is 6.1% continuous, i.e. $2(e^{0.061/2}-1)=6.194\%$ semiannual. $\sigma=20\%$.

$$A=\tfrac12\left(e^{-0.06\times5.5}+e^{-0.06\times6}+\dots+e^{-0.06\times8}\right)=2.0036$$

$$d_1=\frac{\ln(0.06194/0.062)+0.2^2\times5/2}{0.2\sqrt5}=0.2214,\qquad d_2=-0.2258$$

$$100\times2.0036\left[0.06194N(0.2214)-0.062N(-0.2258)\right]=\mathbf{\$2.19}\text{ million}$$

Two remarks:

- Hull prints $A=2.0035$. The unrounded value is $2.00356$.
- The 6.1% forward swap rate differs from the 6% risk-free curve. The floating rate here is therefore *not* the risk-free rate. A curve-implied forward swap rate would be 6.09% semiannual.

**Parity check.** The receiver is worth $\$2.203$ million. Payer minus receiver is $-\$0.012$ million $=LA(s_F-s_K)$. ✓

### 4.5 Theoretical Justification

Use the annuity $A(t)$ as numeraire.

1. **Pricing**, equation (28.25): $V(0)=A(0)\,E_A[V(T)/A(T)]$. At $T$ the payer swaption is worth $L\,A(T)\max(s_T-s_K,0)$, so $A(T)$ cancels:

$$\text{Payer}=LA\,E_A[\max(s_T-s_K,0)]$$

2. **Martingale**, equation (28.24): $E_A(s_T)=s_F$.

With $\ln s_T$ normal and standard deviation $\sigma\sqrt T$, equation (15A.1) gives (29.10). $\blacksquare$

Hull's reading: rates can be treated as constant **for discounting**, provided the expected swap rate is set equal to the forward swap rate. The result holds even when the swap's floating rate is not the risk-free rate.

### 4.6 Day Counts and Negative Rates

**Day counts.** With accrual fractions $a_i$ in the fixed leg's convention, set

$$A=\sum_{i=1}^{mn}a_iP(0,T_i)$$

For March 1 to September 1 under actual/365, $a_i=184/365=0.5041$.

**Negative rates.** Either shift both $s_F$ and $s_K$ by $\alpha$ in (29.10) and (29.11), or use the Bachelier model:

$$\text{Payer}=LA\left[(s_F-s_K)N(d)+\sigma^*\sqrt T\,N'(d)\right]$$

$$\text{Receiver}=LA\left[(s_K-s_F)N(-d)+\sigma^*\sqrt T\,N'(d)\right],\qquad d=\frac{s_F-s_K}{\sigma^*\sqrt T}$$

In practice $\alpha$ often depends on both the option's life and the swap's life.

### 4.7 Hedging Callable and Puttable Bonds with Swaptions; Bermudan Intuition *(beyond Hull)*

**From embedded option to swaption.** Combine Section 2.1 with Business Snapshot 29.2:

| Bond | Embedded option | Equivalent swaption | Who is long | Who is short | How the short side hedges |
|---|---|---|---|---|---|
| **Callable** | Issuer's **call** at par after the lock-out | **Receiver** | Issuer | Investor | **Buy** a receiver swaption |
| **Puttable** | Investor's **put** at par | **Payer** | Investor | Issuer | **Buy** a payer swaption |

- **Callable bond = straight bond − receiver swaption.** The issuer calls when rates have fallen, which is when receiving the old, high fixed rate is valuable. An issuer that prefers cash to flexibility *sells* a receiver swaption. If the bond is called, the swaption is exercised against it at the same time.
- **Puttable bond = straight bond + payer swaption.** The investor puts when rates have risen, which is when paying the old, low fixed rate is valuable.

> **Do not mix up the option hedge and the swap hedge.** The option inside a callable bond is a *receiver* swaption. A dealer long the callable bond hedges its remaining **duration** by *paying* fixed in a swap, and hedges its short **option** by *buying* a receiver swaption. The two trades have opposite rate directions.

**Approximating a European-callable bond.** If there is one call date $T$ at par, use a European receiver swaption with:

| Swaption term | Set equal to |
|---|---|
| Option maturity | Call date, less any notice period |
| Swap life | Remaining life of the bond at the call date |
| Principal and payment dates | Those of the bond |
| Strike $s_K$ | Bond coupon **minus** the issuer's credit spread over the swap curve |

The spread adjustment matters. The issuer decides by comparing the coupon with its *own* refinancing rate, not with the swap rate. The hedge therefore leaves credit-spread risk. A call price above par adds a fee paid on exercise, so the matching bond-option strike is the call price, not 100.

**Many call dates: the Bermudan swaption.** Most callable bonds can be called on each of several dates $T_1<\dots<T_e$, with the bond's maturity fixed. This is a **Bermudan swaption** on *co-terminal* swaps: exercising later gives a shorter swap. It has two simple bounds:

$$\boxed{\max_j\ \text{European}(T_j)\ \le\ \text{Bermudan}\ \le\ \text{Floor (receiver) or Cap (payer)}}$$

- **Lower bound.** The holder can decide today to use only one of the dates. The Bermudan is worth at least the **most expensive co-terminal European**.
- **Upper bound.** On exercise at $T_j$ the holder gets $\sum_{i\ge j}X_i$, where $X_i$ is the value of the period-$i$ net payment. This is at most $\sum_{i\ge j}\max(X_i,0)$, the remaining floorlets or caplets. So the forward-start floor or cap with the same strike and periods is worth at least as much (the argument of Section 7.4). It assumes the floating leg is valued as a sum of its period payments.

**Numbers.** A 10-year bond has a 5% annual coupon and can be called at par at years 5, 6, 7, 8 and 9. All swap rates are 5% with annual compounding, there is no credit spread, and the straight bond is worth 100. All values come from one Hull–White model (mean reversion 3%, volatility 1%):

| Receiver swaption, strike 5% | Value per 100 |
|---|---:|
| European, 5-year option on 5-year swap | **2.750** |
| European, 6 into 4 | 2.348 |
| European, 7 into 3 | 1.855 |
| European, 8 into 2 | 1.290 |
| European, 9 into 1 | 0.668 |
| **Bermudan, callable at years 5–9** | **3.063** |
| Upper bound: floor over years 5–10 | 3.305 |

The bond callable only at year 5 is worth $100-2.750=97.25$. The bond callable every year is worth $100-3.063=96.94$. Hedging the second bond with only the 5-into-5 European leaves the **switch option** of 0.313 unhedged: the right to wait and exercise later into a shorter swap.

**Why Black-76 cannot price it.** Black-76 gives the distribution of *one* swap rate at *one* date. The Bermudan holder must compare, at each date, the value of exercising with the value of waiting. The second depends on all later co-terminal swap rates and on their **joint** evolution. In a one-factor short-rate model, mean reversion controls this inter-temporal correlation. Desks therefore:

1. calibrate a model to the co-terminal European swaptions, which are also the natural vega hedges;
2. price by backward induction on a **short-rate tree or grid**, or by **LIBOR/forward market model Monte Carlo** with a regression-based exercise rule (Chapters 32 and 33);
3. rebalance, because the likely exercise date, and so the mix of European hedges, moves with rates.

---

## 5. Section 29.4 — Hedging Interest Rate Derivatives

### 5.1 Many Deltas

Delta risk is the risk from a shift in the zero curve. A curve can shift in many ways, so there are many deltas.

| Approach | Description | Comment |
|---|---|---|
| 1. **DV01** (or **PV01**) | 1-basis-point parallel shift in the zero curve | Simple, but blind to twists |
| 2. **Instrument quotes** | Small change in the quote of each instrument used to build the curve | **Preferred by traders** |
| 3. **Buckets**: **bucketed PV01 / KR01 (Key Rate 01)** | Shift one section of the zero or forward curve by 1 basis point | See Business Snapshot 6.3 and Section 5.6 |
| 4. **Principal components** | Shift along each of the first few factors | First factor is roughly a parallel shift; second is a twist |

Traders like the second approach because the curve can change only if one of those quotes changes, and because the quoted instruments are the ones used for hedging.

### 5.2 Worked Example: Bucketing a Swaption *(beyond Hull)*

Take the swaption of Example 29.4, but let the flat 6% curve also determine the floating leg. Then $s_F=6.091\%$ and the value is $\$2{,}070{,}982$. Bump the zero rate at each yearly node by 1 basis point, with linear interpolation between nodes. Each row is a **KR01**.

| Zero rate bumped (KR01) | Payer swaption | Forward swap (pay 6.091%) |
|---|---:|---:|
| 5-year | $-\$20{,}980$ | $-\$36{,}439$ |
| 6-year | $+\$1{,}027$ | $+\$2{,}547$ |
| 7-year | $+\$1{,}129$ | $+\$2{,}799$ |
| 8-year | $+\$29{,}264$ | $+\$51{,}738$ |
| **Total = parallel DV01** | $\mathbf{+\$10{,}440}$ | $\mathbf{+\$20{,}646}$ |

**The lesson.** The net DV01 hides two large, opposite positions. A payer swaption is short the 8-year point and long the 5-year point *in bond terms*. Hedging the $\$10{,}440$ with a single 6-year instrument would remove parallel risk but leave a large exposure to a steeper or flatter curve.

### 5.3 Many Gammas

With 10 curve instruments, $\partial^2\Pi/\partial x_i\partial x_j$ gives $\frac{10\times11}{2}=55$ different gammas. Hull calls this possible "information overload" and lists three ways out:

1. Ignore cross-gammas and keep the 10 with $i=j$.
2. Use a single gamma with respect to a parallel shift.
3. Use gammas for the first two principal components.

### 5.4 Vega

- **Simple:** change all Black volatilities of caps and swaptions by the same small amount. This assumes a single factor drives all volatilities.
- **Better:** carry out a principal components analysis on cap and swaption volatilities, and compute vega for the first two or three factors.

### 5.5 Greeks in Closed Form *(beyond Hull)*

With $A$ held fixed, differentiate (29.10). A caplet has the same formulas with $A\to\delta_kP(0,t_{k+1})$, $s_F\to F_k$ and $T\to t_k$.

| Greek of the payer swaption | Formula | Section 5.2 example |
|---|---|---:|
| Delta to $s_F$ | $LA\,N(d_1)$ | $\$11{,}480$ per bp |
| Gamma to $s_F$ | $LA\,\dfrac{N'(d_1)}{s_F\sigma\sqrt T}$ | $\$28.9$ per bp² |
| Vega | $LA\,s_F\sqrt T\,N'(d_1)$ | $\$107{,}037$ per 1% volatility |

$N(d_1)=0.573$ is the number of forward swaps needed to hedge one swaption. The delta to $s_F$ ($\$11{,}480$) exceeds the DV01 ($\$10{,}440$) because a parallel rise in rates also shrinks the annuity $A$, which lowers the value of an existing asset.

### 5.6 Bucketed PV01, KR01 and the Limits of Black Deltas *(beyond Hull)*

**Terminology on the desk**

| Term | Meaning |
|---|---|
| **DV01 / PV01** | Change in value for a 1-basis-point parallel move. Some desks reserve "PV01" for the value of a 1-basis-point annuity, $0.0001\,LA$, so check the definition and the sign |
| **KR01 (Key Rate 01)** | Change in value when *one* key rate (2-, 5-, 10-year, …) moves 1 basis point and the effect fades linearly to zero at the neighbouring key rates |
| **Bucketed PV01** | The full vector of such sensitivities, by key rate or by forward-rate section |

The triangular key-rate bumps add up to exactly 1 basis point at every maturity. So, to first order,

$$\sum_j\text{KR01}_j=\text{DV01}$$

The Section 5.2 table shows this: $-20{,}980+1{,}027+1{,}129+29{,}264=10{,}440$. A desk hedges by choosing instrument sizes $h_i$ so that $\sum_ih_i\,\text{KR01}_j(i)=-\text{KR01}_j(\text{book})$ in **every** bucket $j$. Matching only the sum leaves curve risk.

**The link to Black-76's consistency problem.** A KR01 for an option also depends on what the model holds fixed when rates move. Take the Section 5.2 swaption, and choose the volatility in each model so that all three give the *same price*, $\$2{,}070{,}982$:

| Model for $s_T$ | Volatility | $N(d_1)$ or $N(d)$ | Delta to $s_F$, per bp |
|---|---:|---:|---:|
| Black (lognormal) | 20.00% | 0.573 | $\$11{,}480$ |
| Shifted Black, shift 2% | 15.03% | 0.551 | $\$11{,}040$ |
| Bachelier (normal) | 121.9 bp | 0.484 | $\$9{,}698$ |

The prices agree, but the hedges differ by about 16%. The consequences for a mixed book are:

1. **Deltas are not strictly additive across products.** The bond-option model says the forward *price* is lognormal, the cap model says each forward *rate* is, and the swaption model says the *swap rate* is. These cannot all be true (Section 6). Adding their KR01s nets numbers built on conflicting assumptions about how volatility reacts to rates.
2. **Black-76 says nothing about co-movement.** Each option has its own rate and its own measure. The KR01 vector shows exposure to each bucket, but how the buckets move *together* must come from outside: principal components, historical correlations or a term structure model.
3. **Vega needs buckets too.** Volatilities are separate inputs for each expiry, tenor and strike, so desks report vega on that grid (Section 7.6).

**In practice,** desks apply one convention to the whole book, for example normal volatility held fixed or a SABR backbone. They hedge KR01s with swaps and vega with caps and swaptions, and use a term structure model for products that depend on the joint behaviour of rates.

---

## 6. What the Standard Models Cannot Do

Hull's summary makes three points that deserve their own section.

**1. The models are mutually inconsistent.** If bond prices are lognormal, rates and swap rates are not. Even for one bond, different option maturities conflict (Section 2.8). If rates are lognormal, bond prices and swap rates are not. A swap rate is roughly a weighted average of forward rates, and an average of lognormal variables is not lognormal.

**2. They do not extend to American-style products.** Each model gives the distribution of *one* variable at *one* date. An American or Bermudan swaption needs the joint evolution of the curve. That is the job of Chapters 32 and 33.

**3. The two-step recipe is not universal.** The recipe is: set the expected value equal to the forward value, then discount at today's zero rate. It is correct for the plain vanilla products here because payment timing matches the numeraire. When it does not, for example if a rate is paid on the day it is observed, a **convexity, timing or quanto adjustment** is needed (Chapter 30).

| Product | Standard market model? |
|---|---|
| European bond option, cap, floor, European swaption | Yes |
| Bermudan or American swaption, callable bond with several call dates | No; needs a term structure model (Section 4.7) |
| In-arrears swap, CMS swap | Not directly; needs a Chapter 30 adjustment |

---

## 7. Advanced Extensions

*Everything in this section goes beyond Hull's Chapter 29.*

### 7.1 Exact Numeraire Proofs for All Three Standard Market Models

#### Step 0 — The change-of-numeraire theorem

Let $M(t)$ be the money market account, $M(0)=1$, and $\mathbb Q$ the risk-neutral measure. For every traded asset $f$ with no income, $f/M$ is a $\mathbb Q$-martingale (assuming the usual integrability). Take a traded numeraire $g>0$ with no income and define $\mathbb Q^g$ by its **Radon–Nikodym derivative**

$$Z(t)=\left.\frac{d\mathbb Q^g}{d\mathbb Q}\right|_{\mathcal F_t}=\frac{g(t)}{g(0)M(t)}$$

This is a valid density: it is positive, it is a $\mathbb Q$-martingale because $g/M$ is one, and $Z(0)=1$.

**Martingale property.** By Bayes' rule for conditional expectations,

$$\mathbb E^g\!\left[\frac{f(T)}{g(T)}\Big|\mathcal F_t\right]=\frac{1}{Z(t)}\mathbb E^{\mathbb Q}\!\left[Z(T)\frac{f(T)}{g(T)}\Big|\mathcal F_t\right]=\frac{1}{Z(t)g(0)}\mathbb E^{\mathbb Q}\!\left[\frac{f(T)}{M(T)}\Big|\mathcal F_t\right]=\frac{f(t)}{Z(t)g(0)M(t)}=\frac{f(t)}{g(t)}$$

**Pricing formula.** Set $t=0$ and rearrange:

$$\boxed{V_0=g(0)\,\mathbb E^g\!\left[\frac{V_T}{g(T)}\right]}\tag{A}$$

**Black's integral.** If $X_T=X_0e^{-s^2/2+sz}$ with $z\sim\mathcal N(0,1)$, then $X_T>K$ exactly when $z>-d_2$, where $d_2=[\ln(X_0/K)-s^2/2]/s$. Completing the square, $e^{-s^2/2+sz}N'(z)=N'(z-s)$, so

$$\mathbb E[\max(X_T-K,0)]=X_0\int_{-d_2}^{\infty}N'(z-s)\,dz-K\int_{-d_2}^{\infty}N'(z)\,dz=X_0N(d_1)-KN(d_2),\quad d_1=d_2+s\tag{B}$$

Each proof below has the same three steps: choose $g$, show that the underlying is (traded asset)/$g$, then apply (A) and (B).

#### Proof 1 — Bond option under the $T$-forward measure $\mathbb Q^T$

**Numeraire.** $g(t)=P(t,T)$, so
$$\left.\frac{d\mathbb Q^T}{d\mathbb Q}\right|_{\mathcal F_t}=\frac{P(t,T)}{P(0,T)M(t)},\qquad\left.\frac{d\mathbb Q^T}{d\mathbb Q}\right|_{\mathcal F_T}=\frac{1}{P(0,T)M(T)}$$

**The underlying is a traded ratio.** The bond matures at $T^*$ and pays $c_i$ at $t_i$ (the last $c_i$ includes principal). Let $B(t,T^*)$ be its cash price and $I(t)=\sum_{t<t_i\le T}c_iP(t,t_i)$ the value of the coupons still to come before the option matures. Then

$$B(t,T^*)-I(t)=\sum_{t_i>T}c_iP(t,t_i)$$

This is a fixed portfolio of zero-coupon bonds that pays nothing up to $T$, so it is a traded asset with no income. (The bond alone is not: its price drops at each coupon date.) By Step 0,

$$F_B(t)=\frac{B(t,T^*)-I(t)}{P(t,T)}\ \text{ is a }\mathbb Q^T\text{-martingale, so}\quad \mathbb E^{\mathbb Q^T}[B_T]=F_B(0)$$

because $I(T)=0$ and $P(T,T)=1$ give $F_B(T)=B_T$.

**Price.** Apply (A) with $g(T)=P(T,T)=1$:

$$\boxed{V_0=P(0,T)\,\mathbb E^{\mathbb Q^T}[\max(B_T-K,0)]}$$

If $dF_B=\sigma_BF_B\,dz^T$, then (B) with $X_0=F_B(0)$ and $s=\sigma_B\sqrt T$ gives (29.1). $\blacksquare$

#### Proof 2 — Caplet and floorlet under the payment-date measure $\mathbb Q^{t_{k+1}}$

**Numeraire.** $g(t)=P(t,t_{k+1})$, the *discounting* (OIS) bond maturing on the **payment** date:
$$\left.\frac{d\mathbb Q^{t_{k+1}}}{d\mathbb Q}\right|_{\mathcal F_t}=\frac{P(t,t_{k+1})}{P(0,t_{k+1})M(t)}$$

**(a) Single curve.** The same curve gives forwards and discount factors (here $\tau_k=\delta_k$):

$$F_k(t)=\frac{P(t,t_k)-P(t,t_{k+1})}{\tau_kP(t,t_{k+1})}$$

The numerator divided by $\tau_k$ is a portfolio: long $1/\tau_k$ of the $t_k$ bond, short $1/\tau_k$ of the $t_{k+1}$ bond. It is traded and pays nothing before $t_k$. So $F_k$ is a $\mathbb Q^{t_{k+1}}$-martingale for $t\le t_k$, and $F_k(t_k)=[1/P(t_k,t_{k+1})-1]/\tau_k=R_k$.

**(b) Multi-curve: OIS discounting with a separate LIBOR or term-rate forward curve.** $R_k$ now contains a credit or liquidity spread, so the portfolio in (a) no longer replicates it. Use instead the traded claim that **pays $R_k$ at $t_{k+1}$**, the floating side of an FRA. Call its value $V^R(t)$ and define

$$F_k(t)=\frac{V^R(t)}{P(t,t_{k+1})}=\mathbb E^{\mathbb Q^{t_{k+1}}}[R_k\,|\,\mathcal F_t]$$

This is the fixed rate that makes a payment of $\tau_k(R_k-F_k)$ at $t_{k+1}$ worth zero, i.e. the market forward rate. It is a traded asset over the numeraire, hence a martingale, whichever curve generates $R_k$. Writing it as $F_k=\frac{1}{\tau_k}\left[\frac{P^{L}(t,t_k)}{P^{L}(t,t_{k+1})}-1\right]$ with a "LIBOR curve" $P^L$ is only notation: $P^L$ is not a traded bond price, and the martingale property comes from $V^R$.

**(c) SOFR compounded in arrears.** Here $R_k=[M(t_{k+1})/M(t_k)-1]/\tau_k$, treating overnight compounding as continuous. Rolling $\$1$ from $t_k$ to $t_{k+1}$ costs $P(t,t_k)$ today, so $V^R(t)=[P(t,t_k)-P(t,t_{k+1})]/\tau_k$. The single-curve formula in (a) is again exact for $t\le t_k$. The difference is that $R_k$ stays random until $t_{k+1}$ (Section 7.5).

**Price.** For a rate set in advance, the payoff $L\delta_k\max(R_k-R_K,0)$ is known at $t_k$ and paid at $t_{k+1}$, where $g=1$. So (A) gives

$$\boxed{V_0=L\delta_kP(0,t_{k+1})\,\mathbb E^{\mathbb Q^{t_{k+1}}}[\max(R_k-R_K,0)]}$$

With $dF_k=\sigma_kF_k\,dz^{k+1}$, (B) with $X_0=F_k(0)$ and $s=\sigma_k\sqrt{t_k}$ gives (29.7). For the floorlet, use $\max(R_K-R_k,0)=\max(R_k-R_K,0)-(R_k-R_K)$ and $\mathbb E^{\mathbb Q^{t_{k+1}}}[R_k]=F_k(0)$, which gives (29.8). $\blacksquare$

**Why the payment date matters.** In the single-curve case the density between neighbouring measures is

$$\left.\frac{d\mathbb Q^{t_k}}{d\mathbb Q^{t_{k+1}}}\right|_{\mathcal F_t}=\frac{1+\delta_kF_k(t)}{1+\delta_kF_k(0)}$$

By Girsanov's theorem, $F_k$ acquires the drift $\delta_k\sigma_k^2F_k^2/(1+\delta_kF_k)$ under $\mathbb Q^{t_k}$. That drift is the source of the in-arrears convexity adjustment in Chapter 30.

#### Proof 3 — European swaption under the annuity (swap) measure $\mathbb Q^A$

**Numeraire.** $A(t)=\sum_{i=1}^{mn}a_iP(t,T_i)$, with $a_i=1/m$ in the basic case. It is a portfolio of zero-coupon bonds with positive weights, so it is traded and positive, and it pays nothing up to $T$:
$$\left.\frac{d\mathbb Q^A}{d\mathbb Q}\right|_{\mathcal F_t}=\frac{A(t)}{A(0)M(t)},\qquad\left.\frac{d\mathbb Q^A}{d\mathbb Q^T}\right|_{\mathcal F_T}=\frac{A(T)}{A(0)}P(0,T)$$

**The underlying is a traded ratio.** Per unit of principal, a swap paying $s$ is worth $V_{\text{float}}(t)-sA(t)$. The forward swap rate sets this to zero:

$$S(t)=\frac{V_{\text{float}}(t)}{A(t)}$$

- *Multi-curve:* $V_{\text{float}}(t)=\sum_j\delta_jP(t,t_{j+1})F_j(t)=\sum_j\delta_jV^R_j(t)$ is a sum of the traded claims in Proof 2(b).
- *Single curve:* that sum telescopes, $\sum_j[P(t,t_j)-P(t,t_{j+1})]=P(t,T)-P(t,T_{mn})$, so $S(t)=\dfrac{P(t,T)-P(t,T_{mn})}{A(t)}$.

In both cases the numerator is traded and pays nothing up to $T$. So $S$ is a $\mathbb Q^A$-martingale and $\mathbb E^{\mathbb Q^A}[S_T]=S(0)=s_F$.

**Price.** At $T$ the payer swaption is worth $L\max(V_{\text{float}}(T)-s_KA(T),0)=LA(T)\max(S_T-s_K,0)$. In (A) with $g=A$, the random $A(T)$ cancels:

$$\boxed{V_0=A(0)\,\mathbb E^{\mathbb Q^A}\!\left[\frac{LA(T)\max(S_T-s_K,0)}{A(T)}\right]=LA(0)\,\mathbb E^{\mathbb Q^A}[\max(S_T-s_K,0)]}$$

With $dS=\sigma S\,dz^A$, (B) with $s=\sigma\sqrt T$ gives (29.10). $\blacksquare$

#### A numerical check of all three proofs

The Hull–White model of Section 4.7 gives the exact joint distribution at year 5. The underlyings are a 10-year 5% annual bond, the rate from year 5 to 6 and the 5-year swap rate from year 5. Their forward values are 100, 5% and 5%. Expected values under each measure are:

| Measure (numeraire) | $\mathbb E[B_T]$ | $\mathbb E[R_k]$ | $\mathbb E[S_T]$ | 5-into-5 payer swaption |
|---|---:|---:|---:|---:|
| $\mathbb Q^T$, $\;P(t,5)$ | **100.000** | 5.044% | 5.116% | 2.7495 |
| $\mathbb Q^{t_{k+1}}$, $\;P(t,6)$ | 100.180 | **5.000%** | 5.075% | 2.7495 |
| $\mathbb Q^A$, $\;A(t)$ | 100.505 | 4.921% | **5.000%** | 2.7495 |

Each variable has expected value equal to its forward value **only under its own measure** (bold). The swaption price is the same under all of them, as (A) requires.

#### Summary

| Variable | Written as a ratio | Martingale under |
|---|---|---|
| Forward bond price $F_B(t)$ | $\dfrac{B(t)-I(t)}{P(t,T)}$ | $P(t,T)$ |
| Forward rate $F_k(t)$, single curve | $\dfrac{[P(t,t_k)-P(t,t_{k+1})]/\delta_k}{P(t,t_{k+1})}$ | $P(t,t_{k+1})$ |
| Forward rate $F_k(t)$, any curve | $\dfrac{\text{value of receiving }R_k\text{ at }t_{k+1}}{P(t,t_{k+1})}$ | $P(t,t_{k+1})$ |
| Forward swap rate $s(t)$ | $\dfrac{\text{value of floating leg}}{A(t)}$ | $A(t)$ |

A driftless process still needs a *volatility* assumption. Black takes it proportional to the variable, and Bachelier takes it constant. **No-arbitrage fixes the drift; the distribution is a modelling choice.**

This also explains the inconsistency in Section 6. Each caplet lives in its own measure, so knowing every caplet price tells you nothing about how the forward rates move *together*.

### 7.2 Bachelier, Shifted Black, and Translating Between Volatilities

**Deriving the Bachelier formula.** Let $F$ be a forward rate under $\mathbb Q^{t_{k+1}}$ or a forward swap rate under $\mathbb Q^A$. Section 7.1 shows that it has no drift. With constant normal volatility, $dF=\sigma_N\,dz$ (here $\sigma_N=\sigma^*$), so

$$F_T=F_0+\sigma_N\sqrt T\,z\sim\mathcal N(F_0,\sigma_N^2T),\qquad z\sim\mathcal N(0,1)$$

Let $d=\dfrac{F_0-K}{\sigma_N\sqrt T}$. The call pays when $F_T>K$, that is when $z>-d$:

$$\mathbb E[\max(F_T-K,0)]=(F_0-K)\int_{-d}^{\infty}N'(z)\,dz+\sigma_N\sqrt T\int_{-d}^{\infty}zN'(z)\,dz$$

The first integral is $N(d)$. For the second, $zN'(z)=-\frac{d}{dz}N'(z)$, so it equals $N'(-d)=N'(d)$. Multiply by the numeraire factor $A$, which is $LA(0)$ for a swaption or $L\delta_kP(0,t_{k+1})$ for a caplet (with $T=t_k$):

$$\boxed{c=A\left[(F_0-K)N(d)+\sigma_N\sqrt T\,N'(d)\right]}$$

Parity, $c-p=A(F_0-K)$, with $1-N(d)=N(-d)$ gives the put:

$$\boxed{p=A\left[(K-F_0)N(-d)+\sigma_N\sqrt T\,N'(d)\right]}\qquad\blacksquare$$

The formula is exact for any sign of $F_0$ and $K$.

**Shifted Black.** Let $X=F+s$ with a fixed shift $s>0$ (the $\alpha$ of Section 3.10). A constant does not change the drift, so $X$ is also a martingale. If $dX=\sigma_sX\,dz$, then $\max(F_T-K,0)=\max(X_T-(K+s),0)$ and Black's integral gives

$$\boxed{c=A\left[(F_0+s)N(d_1)-(K+s)N(d_2)\right]},\qquad d_{1,2}=\frac{\ln\frac{F_0+s}{K+s}\pm\frac12\sigma_s^2T}{\sigma_s\sqrt T}$$

It needs $F_0>-s$ and $K>-s$, and it keeps rates above $-s$. It sits between the other two models: $s=0$ is Black, and $s\to\infty$ with $\sigma_s(F_0+s)$ held at $\sigma_N$ is Bachelier.

**Translating volatilities.** A standard approximation for strikes near the money is

$$\sigma^*\approx\sigma\sqrt{FK}\left(1-\frac{\sigma^2T}{24}\right)$$

| $F$ | $K$ | $\sigma$ | $T$ | Exact $\sigma^*$ | Approximation | Naive $\sigma F$ |
|---:|---:|---:|---:|---:|---:|---:|
| 3% | 3% | 33% | 1 | 0.9855% | 0.9855% | 0.9900% |
| 3% | 3% | 33% | 5 | 0.9680% | 0.9675% | 0.9900% |
| 7% | 8% | 20% | 1 | 1.4953% | 1.4942% | 1.4000% |
| 6.194% | 6.2% | 20% | 5 | 1.2291% | 1.2291% | 1.2388% |

The first row confirms Hull's remark that 33% lognormal is about 1% normal when the forward is 3%.

**At-the-money shortcut.** In the Bachelier model with $K=F$, the bracket is exactly $\sigma^*\sqrt{T/2\pi}\approx0.4\,\sigma^*\sqrt T$. For a 1% normal volatility and $T=1$, it is 39.9 basis points before multiplying by $L\delta P$ or $LA$.

**Each model implies a skew in the other.** For $F=3\%$ and $T=5$:

| Strike | Black vol implied by a flat 0.99% normal vol | Normal vol implied by a flat 33% Black vol |
|---:|---:|---:|
| 1% | 58.2% | 0.588% |
| 2% | 41.6% | 0.796% |
| 3% | 33.8% | 0.968% |
| 4% | 29.0% | 1.122% |
| 5% | 25.6% | 1.263% |
| 6% | 23.1% | 1.397% |

So a steep downward-sloping Black skew may only mean that rates are closer to normal than to lognormal.

### 7.3 From Caplet Volatilities to Swaption Volatility

A swaption depends on something caps ignore: the **correlation** between forward rates. Write the forward swap rate as

$$s(t)=\sum_iw_i(t)F_i(t),\qquad w_i=\frac{\delta_iP(t,T_i)}{A(t)}$$

The weights move much less than the rates. Freezing them at time 0 gives the well-known approximation

$$\boxed{\sigma_{\text{swap}}^2\,s_F^2\approx\sum_{i,j}w_iw_jF_iF_j\,\rho_{ij}\,\sigma_i\sigma_j}$$

for constant volatilities up to $T$.

**Test on the Example 29.4 dates.** Six semiannual forward rates of 6.091%, each with 20% volatility, and $\rho_{ij}=e^{-\beta|T_i-T_j|}$. The last column is a full simulation of the six rates (400,000 antithetic paths), converted to a Black volatility at a 6.2% strike.

| $\beta$ | Correlation, first vs last rate | Approximate $\sigma_{\text{swap}}$ | Payer swaption (USD m) | Monte Carlo $\sigma_{\text{swap}}$ (std. error) |
|---:|---:|---:|---:|---:|
| 0 | 1.000 | 20.00% | 2.071 | 19.90% (0.06%) |
| 0.05 | 0.882 | 19.53% | 2.020 | 19.54% (0.06%) |
| 0.10 | 0.779 | 19.08% | 1.972 | 19.15% (0.05%) |
| 0.50 | 0.287 | 16.17% | 1.659 | 16.19% (0.04%) |

**Reading it.** Imperfect correlation lowers swaption volatility, because the forward rates partly diversify one another. Comparing cap and swaption volatilities is therefore a trade on correlation, not a free lunch. Chapter 33 develops the model behind this test.

### 7.4 A Cap Is Worth at Least as Much as the Matching Payer Swaption

Compare a payer swaption with a forward-start cap that has the same strike $K$ and covers the same periods.

**Proof.** At time $T$ the swaption is worth $\max(\sum_jX_j,0)$, where $X_j$ is the value of receiving $L\delta_j(R_j-K)$. The caplet for period $j$ is worth at least $\max(X_j,0)$. Since

$$\sum_j\max(X_j,0)\ge\max\left(\sum_jX_j,\,0\right)$$

the cap is worth at least as much as the swaption at $T$, and hence today. $\blacksquare$

**Numbers.** On the Example 29.4 dates, with 20% volatility for every rate, a 6.2% strike and the flat 6% curve:

| Instrument | Value (USD m) |
|---|---:|
| Payer swaption, 5-year option on 3-year swap | 2.071 |
| Same caplets, if every rate were fixed at year 5 | 2.071 |
| Actual cap, with rates fixed at years 5, 5.5, …, 7.5 | 2.309 |

Here the whole gap is the extra observation time of the later caplets. A sloped curve or imperfect correlation would widen it.

### 7.5 Backward-Looking Caplets: Is the Midpoint Right?

Hull's rule replaces $t_k$ by the midpoint of the accrual period. The midpoint is the average time at which overnight rates are observed. The option, however, depends on the **variance** of their average.

**Derivation.** Suppose the forward rate has normal volatility $\sigma^*$ before $t_k$. During the period, a fraction $(t-t_k)/\delta$ of the overnight rates is already fixed, so the volatility decays linearly:

$$\sigma^*(t)=\sigma^*\min\left(1,\ \frac{t_{k+1}-t}{\delta}\right)$$

Total variance is

$$\sigma^{*2}\left[t_k+\int_{t_k}^{t_{k+1}}\left(\frac{t_{k+1}-t}{\delta}\right)^2dt\right]=\sigma^{*2}\left(t_k+\frac\delta3\right)$$

> **Refined rule:** under these assumptions the effective time is $t_k+\delta/3$, not $t_k+\delta/2$.

| Case | $t_k$ (rate set in advance) | $t_k+\delta/3$ | $t_k+\delta/2$ (Hull) |
|---|---:|---:|---:|
| Example 29.3 inputs, price in dollars | 5,190 | 5,641 | 5,863 |
| ATM, $\sigma^*=1\%$, $t_k=0.25$, $\delta=0.25$, in bp | 19.95 | 23.03 | 24.43 |
| ATM, $\sigma^*=1\%$, $t_k=5$, $\delta=0.25$, in bp | 89.21 | 89.95 | 90.31 |

The two rules barely differ for long-dated caplets, which is where a "quick and dirty" rule is safe. They differ most for the front caplet.

**Inside the accrual period.** With time $s<\delta$ left, the remaining variance is $\sigma^{*2}s^3/(3\delta^2)$. It vanishes much faster than for an ordinary option.

**Ordering.** Suppose the forward-looking rate is the conditional expectation at $t_k$ of the backward-looking one. Then Jensen's inequality says the backward-looking caplet is worth at least as much. It has all of the same uncertainty, plus what happens during the period.

### 7.6 SABR: Smile, Calibration and the Volatility Cube

SABR, in Hull's Section 27.2 notation, is $dF=\sigma F^\beta dz$ and $d\sigma/\sigma=v\,dw$, with correlation $\rho$ between $dz$ and $dw$. An approximate formula converts its parameters into a Black volatility for each strike, which goes straight into (29.7) or (29.10).

| Parameter | Main effect on the smile |
|---|---|
| $\sigma_0$ | Overall level |
| $\beta$ and $\rho$ | Slope (skew). The two are hard to separate, so $\beta$ is often fixed, commonly at 0.5 |
| $v$ | Curvature |

**Example.** $F=3\%$, $T=5$, $\beta=0.5$, $\rho=-0.3$, $v=0.4$, with $\sigma_0=0.0550$ chosen so that the formula gives 33% at the money. The last column is a simulation of the SABR process itself with 100,000 paths and 2,000 time steps.

| Strike | Formula Black vol | Equivalent normal vol | Simulated Black vol |
|---:|---:|---:|---:|
| 1% | 53.6% | 0.921% | 48.6% |
| 2% | 39.8% | 0.951% | 37.3% |
| 3% | 33.0% | 0.968% | 31.4% |
| 4% | 29.7% | 1.013% | 28.4% |
| 5% | 28.4% | 1.093% | 27.1% |
| 6% | 28.1% | 1.197% | 26.7% |

**The formula is an approximation.** It is most accurate when $v^2T$ is small. Here $v^2T=0.8$, and it overstates volatility by 1–2 points at strikes of 3% and above, and by about 5 points at 1%. The gap is not simulation noise: runs with 200, 800 and 2,000 steps agree to within about 0.2 points. Practitioners often live with this because the parameters are fitted to market prices *through the formula*. It matters when the same parameters are used in a simulation.

**Smile changes the hedge.** The delta of a 3% strike caplet, per unit of $L\delta P$, is:

| Assumption when $F$ moves | Delta |
|---|---:|
| Black volatility unchanged | 0.644 |
| SABR, $\sigma_0$ unchanged | 0.628 |
| SABR, $\sigma_0$ moves as $\rho$ implies (Bartlett) | 0.525 |

The gap between the first and last rows is nearly 20% of the hedge. Choosing a smile model means choosing a hedge ratio.

**Low and negative rates: two SABR variants.** Lognormal SABR output fails when $F$ or $K$ is not positive. Two fixes are used.

| | **Shifted SABR** | **Normal SABR** |
|---|---|---|
| Process | $dF=\sigma(F+s)^\beta dz$ | $dF=\sigma\,dz$, i.e. $\beta=0$ |
| Formula inputs | $F+s$ and $K+s$ in the usual SABR formula | $F$ and $K$ unchanged |
| Output | **Shifted-Black** volatility | **Normal** (Bachelier) volatility |
| Pricing formula | Shifted Black, same $s$ | Bachelier |
| Lowest rate | $-s$ | None |

In both cases $d\sigma/\sigma=v\,dw$ as before. The normal SABR approximation is

$$\sigma_N(K)\approx\sigma_0\,\frac{\zeta}{\chi(\zeta)}\left[1+\frac{2-3\rho^2}{24}v^2T\right],\qquad\zeta=\frac{v}{\sigma_0}(F-K),\qquad\chi(\zeta)=\ln\frac{\sqrt{1-2\rho\zeta+\zeta^2}+\zeta-\rho}{1-\rho}$$

with $\zeta/\chi\to1$ at the money. For other values of $\beta$, desks also convert SABR output into Bachelier volatilities so that everything is quoted in basis points.

*Example with a negative forward.* $F=-0.20\%$, $T=2$. Normal SABR has $\sigma_0=60$ bp, $\rho=0.2$, $v=0.35$. The shifted model has $s=3\%$, $\beta=0.5$, and was fitted to the normal SABR column ($\sigma_0=0.0361$, $\rho=-0.141$, $v=0.355$). The simulation uses 400,000 antithetic paths and 200 steps.

| Strike | Normal SABR (bp) | Simulated normal vol (std. error) | Shifted SABR: shifted-Black vol | Same, as normal vol (bp) |
|---:|---:|---:|---:|---:|
| $-1.20\%$ | 61.0 | 61.0 (0.1) | 27.0% | 60.8 |
| $-0.70\%$ | 60.2 | 60.2 (0.1) | 23.9% | 60.5 |
| $-0.20\%$ | 61.2 | 61.2 (0.1) | 22.0% | 61.3 |
| $0.30\%$ | 63.7 | 63.6 (0.1) | 21.0% | 63.6 |
| $0.80\%$ | 67.4 | 67.1 (0.1) | 20.6% | 67.1 |
| $1.80\%$ | 76.5 | 76.0 (0.2) | 20.7% | 76.7 |

The two models describe the same smile to within 0.3 bp, with very different $\rho$. Parameters mean nothing without their $\beta$ and shift.

**Calibrating the 3D cube (expiry × tenor × strike).** The cube is a grid of smiles. Each (expiry, tenor) node has its own $(\sigma_0,\rho,v)$, with $\beta$ and $s$ fixed by convention.

1. **Collect quotes.** Swaptions: an at-the-money matrix by expiry and tenor, plus smile quotes at strikes of ATM $\pm25,50,100,200$ bp, usually as differences from ATM. Caps: flat volatilities by maturity and *absolute* strike.
2. **Strip the caps.** Bootstrap caplet volatilities (Section 3.8), one strike at a time. Caplets then form an expiry × strike surface, one for each index tenor. It acts as the short-tenor (1- or 3-month) edge of the cube. SOFR in-arrears caplets need the effective expiry of Section 7.5.
3. **Fix $\beta$ and $s$.** Typical choices are $\beta=0$ or $0.5$, with a common shift for each currency or tenor.
4. **Fit each node.** Solve for $\sigma_0$ from the ATM quote, so ATM is matched exactly, and choose $\rho$ and $v$ to minimise squared volatility errors, often weighted by vega or bid–offer.
5. **Interpolate the parameters**, or the ATM volatility with $\rho$ and $v$, in expiry and tenor. Off-grid options are then priced from the interpolated smile.
6. **Check.** Implied densities must not be negative (the approximation can fail at low strikes and long expiries), cap prices must not fall with maturity, and parameters should be smooth across nodes. CMS prices test the high-strike wing (Chapter 30).

*Illustration with hypothetical quotes.* Normal volatilities in bp, fitted with normal SABR ($\beta=0$, ATM exact):

| Node | $F$ | $-200$ | $-100$ | $-50$ | ATM | $+50$ | $+100$ | $+200$ | $\sigma_0$ (bp) | $\rho$ | $v$ | RMS error (bp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1y × 3m caplet | 3.2% | 106 | 97 | 95 | 95 | 97 | 101 | 112 | 93.1 | 0.08 | 0.49 | 0.10 |
| 1y × 5y | 3.4% | 108 | 99 | 96 | 95 | 96 | 99 | 108 | 93.3 | 0.00 | 0.47 | 0.11 |
| 5y × 5y | 3.6% | 93 | 88 | 86.5 | 86 | 86.5 | 88 | 93 | 82.7 | 0.00 | 0.31 | 0.04 |
| 10y × 10y | 3.7% | 80 | 76.5 | 75.5 | 75 | 75.2 | 76 | 79 | 71.9 | $-0.02$ | 0.23 | 0.03 |

In these quotes $v$ falls with expiry, a common pattern: smiles flatten at long horizons. A shifted SABR fit ($\beta=0.5$, $s=3\%$) to the same nodes has errors of 0.15–0.41 bp and $\rho$ between $-0.10$ and $-0.26$.

> **Reading a quote.** A cube quote needs six facts: expiry, tenor, strike (absolute or relative to ATM), volatility type (normal, Black or shifted Black), the shift, and the discounting curve. A shifted-Black volatility without its shift cannot be turned into a price.

**What the cube does not do.** Every node is its own SABR model under its own measure. The cube makes European prices consistent across *strikes*, but not across *rates*. Bermudans still need a term structure model (Section 4.7).

### 7.7 Market Conventions Worth Knowing

- **Volatility quotes.** Normal (basis point) volatilities became standard in many markets as rates approached zero. Always check whether "80" means 80 bp normal.
- **Swaption cube.** Swaption volatilities depend on option expiry, swap length and strike. Hull's formulas use one point of this cube at a time. Section 7.6 shows how it is built.
- **Physical versus cash settlement.** The market formula assumes delivery of a swap, or its value under the discount curve. Some contracts settle using an annuity computed from the swap rate itself. In that case the settlement annuity is not the numeraire, and (29.10) is no longer exact.
- **LIBOR.** The main U.S. dollar LIBOR panel settings ended on June 30, 2023. New dollar caps generally reference SOFR, either compounded in arrears or as a term rate set in advance. Section 3.6 applies to the second case and Sections 3.10 and 7.5 to the first.

---

## 8. Complete Worked Solutions to All Practice Questions (29.1–29.24)

> **Conventions.** Questions are paraphrased. All arithmetic was carried out at full precision. Where Hull asks for DerivaGem, the same formulas were programmed in Python. DerivaGem was not run, so small differences could arise from its date handling.

### Question 29.1
**Problem:** A 3-month floating rate is capped at 2% on $\$20$ million. The rate on a reset date is 4%. What is paid, and when?

**Solution:**
$$20{,}000{,}000\times0.25\times(0.04-0.02)=\mathbf{\$100{,}000}$$
It is paid **3 months after the reset date**, because the rate is observed at the start of the period and paid at the end.

---

### Question 29.2
**Problem:** Explain why a swaption can be regarded as a type of bond option.

**Solution:**
A swap exchanges a fixed-rate bond for a floating-rate bond. At the start of the swap the floating-rate bond is worth the principal. Exercising a swaption therefore exchanges a fixed-rate bond for the principal:
- **Payer swaption:** give up the fixed-rate bond and receive the principal. This is a **put** with strike equal to the principal.
- **Receiver swaption:** receive the fixed-rate bond and give up the principal. This is a **call** with strike equal to the principal.

---

### Question 29.3
**Problem:** Value a 1-year European put on a 10-year bond. Cash price $\$125$, strike $\$110$, 1-year rate 10%, $\sigma_B=8\%$, PV of coupons $\$10$.

**Solution:**
$$F_B=(125-10)e^{0.1}=127.09,\qquad P(0,1)=0.9048$$
$$d_1=\frac{\ln(127.09/110)+0.08^2/2}{0.08}=1.8456,\qquad d_2=1.7656$$
$$p=0.9048\left[110N(-1.7656)-127.09N(-1.8456)\right]=\mathbf{\$0.12}$$

---

### Question 29.4
**Problem:** How are (a) spot and (b) flat volatilities used to value a 5-year cap?

**Solution:**
Split the cap into caplets and value each with (29.7).
- **(a) Spot:** caplet $k$ uses its own volatility $\sigma_k$, which depends on $t_k$. The same $\sigma_k$ applies to that caplet in any cap containing it.
- **(b) Flat:** every caplet uses the *same* volatility, the one quoted for 5-year caps. A 4-year cap would use a different one for all its caplets.

If the two sets are consistent, the total cap value is the same, although individual caplet values differ.

---

### Question 29.5
**Problem:** Value a caplet on the 3-month rate for months 15–18. Strike 13%, forward 12% (both quarterly), principal $\$1{,}000$, 18-month rate 11.5% continuous, volatility 12%.

**Solution:**
$t_k=1.25$, $t_{k+1}=1.5$, $P(0,1.5)=e^{-0.115\times1.5}=0.8416$.
$$d_1=\frac{\ln(0.12/0.13)+0.12^2\times1.25/2}{0.12\sqrt{1.25}}=-0.5295,\qquad d_2=-0.6637$$
$$1{,}000\times0.25\times0.8416\left[0.12N(-0.5295)-0.13N(-0.6637)\right]=\mathbf{\$0.60}$$

---

### Question 29.6
**Problem:** The implied price volatility from a 5-year option on a bond maturing in 10 years is used to price a 9-year option on the same bond. Is the price too high or too low?

**Solution:**
**Too high.** At the 5-year point the bond has 5 years left, and at the 9-year point only 1 year. Its price is then pulled strongly towards face value. Figure 29.2 shows that $\sigma_B$ declines as the option's life increases. The 5-year volatility is therefore too large for the 9-year option, and option prices increase with volatility.

*Illustration (Section 2.5 model):* $\sigma_B$ is about 5% for the 5-year option and 1% for the 9-year option.

---

### Question 29.7
**Problem:** Value a 4-year European call on a bond maturing in 5 years. The 5-year bond costs $\$105$. A 4-year bond with the same coupon costs $\$102$. Both have principal $\$100$. $K=\$100$, 4-year rate 10%, $\sigma_B=2\%$.

**Solution:**
The 4-year bond supplies the PV of the coupons paid during the option's life:
$$I=102-100e^{-0.1\times4}=102-67.03=34.97$$
$$F_B=\frac{105-34.97}{0.6703}=104.48$$
$$d_1=\frac{\ln(104.48/100)+0.02^2\times4/2}{0.02\sqrt4}=1.1146,\qquad d_2=1.0746$$
$$c=0.6703\left[104.48N(1.1146)-100N(1.0746)\right]=\mathbf{\$3.19}$$

---

### Question 29.8
**Problem:** The yield volatility for a 5-year put on a bond maturing in 10 years is 22%. Modified duration at option maturity is 4.2 years and the forward yield is 7%. How should the option be valued?

**Solution:**
Convert to a price volatility with (29.4):
$$\sigma_B=4.2\times0.07\times0.22=0.0647=\mathbf{6.47\%}$$
Then use (29.2) with $T=5$, $F_B$ from (29.3) and $K$ as a cash price.

---

### Question 29.9
**Problem:** What is a 5-year zero-cost collar equivalent to when the cap and floor strikes are equal? What is the common strike?

**Solution:**
By put–call parity, long cap plus short floor at the same strike is a **swap receiving floating and paying fixed**. Since the collar costs nothing, the swap is worth zero, so the common strike is the **swap rate**.

*Detail:* there is no payment on the first reset date, so it is a 5-year swap without its first exchange. The strike is the par rate for that swap, which equals the ordinary 5-year swap rate only if removing the first exchange has no effect on value.

---

### Question 29.10
**Problem:** Derive put–call parity for European bond options.

**Solution:**
Consider two portfolios, with $K$ a cash strike:
- **A:** a call plus cash $KP(0,T)$.
- **B:** a put plus the bond, plus a loan of $I$ repaid from the coupons received before $T$.

At $T$ both are worth $\max(B_T,K)$. Hence
$$\boxed{c+KP(0,T)=p+B_0-I}\qquad\text{or}\qquad c-p=P(0,T)(F_B-K)$$
*Check with Example 29.1(a):* the put is worth $64.98$, so $c-p=9.49-64.98=-55.49$, and $0.9200\times(939.68-1{,}000)=-55.49$. ✓

---

### Question 29.11
**Problem:** Derive put–call parity for European swaptions.

**Solution:**
Take a payer and a receiver swaption with the same $s_K$, $T$ and swap. Long payer plus short receiver:
- $s_T>s_K$: you exercise the payer and end up paying $s_K$.
- $s_T<s_K$: the receiver is exercised against you and you again pay $s_K$.

Either way you hold the swap that pays $s_K$ and receives floating. So
$$\boxed{\text{Payer}-\text{Receiver}=\text{Forward swap paying }s_K=LA(s_F-s_K)}$$

---

### Question 29.12
**Problem:** Why is there an arbitrage opportunity if the implied Black flat volatility of a cap differs from that of a floor (same strike and maturity)?

**Solution:**
Parity, cap − floor = swap, holds with **no model at all**. Black's formulas also satisfy it at any *common* volatility $\sigma$:
$$\text{Cap}_{\text{Black}}(\sigma)-\text{Floor}_{\text{Black}}(\sigma)=\text{Swap}$$
Choose $\sigma$ to match the market floor price. Subtracting the two parity equations shows that $\sigma$ also matches the market cap price. The implied volatilities must be equal.

If the cap's volatility is higher, the cap is too expensive relative to the floor. **Sell the cap, buy the floor, and enter the swap receiving floating and paying $R_K$.** All future cash flows cancel and the initial profit is kept. If the cap's volatility is lower, do the reverse.

---

### Question 29.13
**Problem:** When a bond's price is lognormal, can its yield be negative?

**Solution:**
**Yes.** A lognormal price has no upper limit. If the price exceeds the undiscounted sum of the remaining cash flows, the yield must be negative. In Example 29.1 the bond has 18 coupons of $\$50$ left at option maturity, so any price above $1{,}000+18\times50=\$1{,}900$ implies a negative yield. The model gives this a positive, though tiny, probability.

---

### Question 29.14
**Problem:** Value a 4-year option to enter a 3-year annual-pay swap paying 5%. Principal $\$10$ million, volatility 20%, all swap rates 5%, all OIS rates 4.7%.

**Solution:**
Take the OIS rates as continuously compounded. Payments occur at years 5, 6 and 7:
$$A=e^{-0.047\times5}+e^{-0.047\times6}+e^{-0.047\times7}=2.2645$$
$$d_1=\frac{0.2^2\times4/2}{0.2\sqrt4}=0.2,\qquad d_2=-0.2$$
$$10\times2.2645\times0.05\left[N(0.2)-N(-0.2)\right]=0.1795\text{ million}=\mathbf{\$179{,}483}$$
If 4.7% is instead annually compounded, $A=2.2790$ and the value is $\$180{,}634$. DerivaGem takes continuously compounded OIS rates, so the first figure is the one to compare with it.

---

### Question 29.15
**Problem:** A zero-coupon bond's yield follows $dR=\mu\,dt+\sigma\,dz$. Use Itô's lemma to show that the bond price volatility declines to zero as maturity approaches.

**Solution:**
Take $R$ continuously compounded and a face value of 1, so $B=e^{-R(T-t)}$. Then
$$\frac{\partial B}{\partial t}=RB,\qquad\frac{\partial B}{\partial R}=-(T-t)B,\qquad\frac{\partial^2B}{\partial R^2}=(T-t)^2B$$
Itô's lemma gives
$$\frac{dB}{B}=\left[R-\mu(T-t)+\tfrac12\sigma^2(T-t)^2\right]dt-\sigma(T-t)\,dz$$
The volatility of the bond price is $\sigma(T-t)$. Provided $\sigma$ stays bounded, it **tends to zero** as $t\to T$. $\blacksquare$ This is the pull-to-par effect in Figure 29.1.

---

### Question 29.16
**Problem:** Verify the prices in Example 29.2 by hand.

**Solution:**
**1. Bond price.** Coupons of 4 at 0.5, 1.0, …, 10 years, plus 100 at year 10, discounted at 5%: $B_0=122.82$.

**2. Coupons during the option's life** (0.5, 1.0, 1.5, 2.0 years): $I=15.04$.

**3. Forward price.** $P(0,2.25)=e^{-0.1125}=0.8936$ and
$$F_B=\frac{122.82-15.04}{0.8936}=120.62$$

**4. Forward yield.** The curve is flat, so it is 5% continuous, or $2(e^{0.025}-1)=5.063\%$ semiannual.

**5. Modified duration at option maturity.** The remaining 16 cash flows occur 0.25, 0.75, …, 7.75 years later. The Macaulay duration is 5.994, so $D=5.994/(1+0.05063/2)=5.846$.

**6. Price volatility.** $\sigma_B=5.846\times0.05063\times0.2=5.92\%$.

**7. Strikes.** The option matures midway between coupon dates, so accrued interest is $4\times0.5=2$.

| Strike type | $K$ | $d_1$ | $d_2$ | Put |
|---|---:|---:|---:|---:|
| Quoted | 117 | 0.3878 | 0.2990 | $\mathbf{\$2.36}$ |
| Cash | 115 | 0.5819 | 0.4931 | $\mathbf{\$1.74}$ |

Both agree with Hull. *Compounding matters:* using the 5.994 duration with the 5% continuous yield gives $\sigma_B=5.99\%$ and prices of 2.41 and 1.78.

---

### Question 29.17
**Problem:** OIS zero rates are 6.5% continuous. All 6-month LIBOR forwards are 6.7% semiannual. A 5-year semiannual cap at 8% on $\$100$ costs $\$3$. Find (a) the implied flat volatility and (b) the floor rate in a zero-cost collar.

**Solution:**
There are 9 caplets, observed at 0.5, 1.0, …, 4.5 years and paid 6 months later.

**(a)** Solve
$$\sum_{k=1}^{9}100\times0.5\,e^{-0.065(0.5k+0.5)}\left[0.067N(d_1)-0.08N(d_2)\right]=3$$
The result is $\sigma=\mathbf{31.5\%}$.

| $t_k$ | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | 4.5 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Caplet, 8% | 0.092 | 0.186 | 0.259 | 0.317 | 0.364 | 0.403 | 0.435 | 0.461 | 0.484 | 3.000 |
| Floorlet, 5.90% | 0.116 | 0.205 | 0.271 | 0.322 | 0.362 | 0.395 | 0.422 | 0.444 | 0.462 | 3.000 |

**(b)** The floor must also be worth $\$3$ at the same volatility. Solving for the strike gives $\mathbf{5.90\%}$.

---

### Question 29.18
**Problem:** Show that $V_1+f=V_2$, where $V_1$ is a payer swaption, $f$ a forward swap **receiving** $s_K$, and $V_2$ a receiver swaption. Deduce that $V_1=V_2$ when $s_K$ is the forward swap rate.

**Solution:**
At $T_1$, let $X$ be the value of the swap receiving $s_K$. Then $f$ is worth $X$, the payer swaption $\max(-X,0)$ and the receiver swaption $\max(X,0)$.

| At $T_1$ | $X>0$ (rates below $s_K$) | $X\le0$ (rates at or above $s_K$) |
|---|---|---|
| $V_1$ | $0$ | $-X$ |
| $f$ | $X$ | $X$ |
| **$V_1+f$** | $X$ | $0$ |
| **$V_2$** | $X$ | $0$ |

The values are equal in every state, so $V_1+f=V_2$ today. When $s_K$ equals the current forward swap rate, the forward swap is worth zero, $f=0$, and $\mathbf{V_1=V_2}$. $\blacksquare$

---

### Question 29.19
**Problem:** Rates as in 29.17. Value an option to pay 6% and receive LIBOR on a 5-year semiannual swap starting in 1 year. Principal $\$100$ million, volatility 21%.

**Solution:**
Since all forward LIBOR rates are 6.7%, $s_F=6.7\%$. Payments occur at 1.5, 2.0, …, 6.0 years:
$$A=\tfrac12\sum_{i=1}^{10}e^{-0.065(1+0.5i)}=3.9355$$
$$d_1=\frac{\ln(0.067/0.06)+0.21^2/2}{0.21}=0.6305,\qquad d_2=0.4205$$
$$100\times3.9355\left[0.067N(0.6305)-0.06N(0.4205)\right]=\mathbf{\$3.75}\text{ million}$$
The intrinsic part, $LA(s_F-s_K)$, is $\$2.75$ million.

---

### Question 29.20
**Problem:** Describe how to calculate (a) flat from spot volatilities and (b) spot from flat volatilities.

**Solution:**
**(a) Flat from spot.** For each cap maturity:
1. Price every caplet with its spot volatility and add up.
2. Find the single volatility which, used for all the caplets, gives the same total.

**(b) Spot from flat (bootstrap).**
1. Price caps of successive maturities with their flat volatilities, interpolating where a maturity is not quoted.
2. Subtract consecutive cap prices to get the value of each additional caplet.
3. Imply a volatility from each caplet value. These are the spot volatilities.

All caps must have the same strike and tenor. Section 3.8 has a numerical example. A negative caplet value in step 2 means the flat volatilities allow arbitrage.

---

### Question 29.21
**Problem:** Value an 8-month European put on a Treasury bond with 14.25 years to maturity. Cash price $\$910$, strike $\$900$, volatility 10%, a $\$35$ coupon in 3 months, rates 8%. Treat the strike as (i) a cash price and (ii) a quoted price.

**Solution:**
$$I=35e^{-0.08\times0.25}=34.31,\qquad F_B=(910-34.31)e^{0.08\times8/12}=923.66,\qquad P(0,T)=0.9481$$
At expiry it is 5 months since the last coupon, so accrued interest is $35\times\frac56=29.17$.

| Strike type | $K$ | $d_1$ | $d_2$ | Put |
|---|---:|---:|---:|---:|
| Cash | 900.00 | 0.3587 | 0.2770 | $\mathbf{\$18.34}$ |
| Quoted | 929.17 | $-0.0319$ | $-0.1136$ | $\mathbf{\$31.29}$ |

The choice of strike definition changes the price by about 70%.

---

### Question 29.22
**Problem:** Value a swaption to **receive** 7.6% on a 5-year annual-pay swap starting in 4 years. Forward swap rate 8%, volatility 25%, principal $\$1$ million, OIS rates 7.8% continuous.

**Solution:**
$$A=\sum_{i=5}^{9}e^{-0.078i}=2.9140$$
$$d_1=\frac{\ln(0.08/0.076)+0.25^2\times4/2}{0.25\sqrt4}=0.3526,\qquad d_2=-0.1474$$
A receiver swaption uses (29.11):
$$1{,}000{,}000\times2.9140\left[0.076N(0.1474)-0.08N(-0.3526)\right]=\mathbf{\$39{,}273}$$

---

### Question 29.23
**Problem:** Value a 5-year collar with quarterly resets, cap 7% and floor 5%. Forward rates 6% quarterly, flat volatility 20%, principal $\$100$, OIS rates 5.8%.

**Solution:**
There are 19 caplets and 19 floorlets, observed at 0.25, 0.50, …, 4.75 years and paid 0.25 years later. Each uses $L\delta_k=100\times0.25=25$.

**Sample calculation, $t_k=0.25$.** $P(0,0.5)=e^{-0.058\times0.5}=0.9714$ and $\sigma\sqrt{t_k}=0.1$. For the caplet,
$$d_1=\frac{\ln(0.06/0.07)+0.2^2\times0.25/2}{0.2\sqrt{0.25}}=-1.4915,\qquad d_2=-1.5915$$
$$25\times0.9714\left[0.06N(-1.4915)-0.07N(-1.5915)\right]=\$0.0042$$

**The first and last pairs**

| $t_k$ | $P(0,t_{k+1})$ | Caplet $d_1$, $d_2$ | Caplet, 7% | Floorlet $d_1$, $d_2$ | Floorlet, 5% |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.9714 | $-1.4915$, $-1.5915$ | $\$0.0042$ | $1.8732$, $1.7732$ | $\$0.0018$ |
| 4.75 | 0.7483 | $-0.1357$, $-0.5716$ | $\$0.1290$ | $0.6362$, $0.2003$ | $\$0.0990$ |

**Totals over all 19 periods**

| Component | Value |
|---|---:|
| Cap at 7% | $\$1.514$ |
| Floor at 5% | $\$1.116$ |
| **Collar = cap − floor** | $\mathbf{\$0.398}$ |

The borrower pays about $\$0.40$ per $\$100$. The cap is worth more than the floor although both strikes are 1% from the forward, because a lognormal distribution is skewed upwards.

**Python Black-76 versus DerivaGem.** The question asks for DerivaGem. These values come from the `cap` function in Section 9, which applies the same Black formulas; DerivaGem itself was not run. If your DerivaGem output differs, check the inputs first:

| Convention to check | Cap | Floor | Collar |
|---|---:|---:|---:|
| **As above:** 6% forwards quarterly, 5.8% OIS continuous | 1.514 | 1.116 | **0.398** |
| Forwards entered as 6% *continuous* (6.045% quarterly) | 1.576 | 1.080 | 0.496 |
| OIS 5.8% entered as quarterly compounded | 1.516 | 1.117 | 0.399 |

Also check that the first caplet is observed at 0.25 (19 caplets, not 20), that the volatility type is Black rather than normal, and that the rate is treated as set in advance (Section 3.10).

---

### Question 29.24
**Problem:** Value a 2-year option to enter a 5-year semiannual swap paying 6%. OIS zero rates are 5%, 6%, 6.5% and 7% for 1, 2, 5 and 10 years. Principal $\$100$, forward swap rate 7%, volatility 15%. How might a corporation use it, and what bond option is equivalent?

**Solution:**
Interpolate the zero rates linearly for the ten payment dates:

| $T_i$ | 2.5 | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 | 5.5 | 6.0 | 6.5 | 7.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero rate (%) | 6.083 | 6.167 | 6.250 | 6.333 | 6.417 | 6.500 | 6.550 | 6.600 | 6.650 | 6.700 |
| $P(0,T_i)$ | 0.8589 | 0.8311 | 0.8035 | 0.7762 | 0.7492 | 0.7225 | 0.6975 | 0.6730 | 0.6490 | 0.6256 |

$$A=\tfrac12\sum P(0,T_i)=3.6933$$
$$d_1=\frac{\ln(0.07/0.06)+0.15^2\times2/2}{0.15\sqrt2}=0.8327,\qquad d_2=0.6206$$
$$100\times3.6933\left[0.07N(0.8327)-0.06N(0.6206)\right]=\mathbf{\$4.38}$$

**Python Black-76 versus DerivaGem.** The $\$4.38$ comes from the `swaption` and `annuity` functions in Section 9; DerivaGem itself was not run. The Black formula is the same, so any difference should come from how the inputs are read:

| Convention to check | $A$ | Value |
|---|---:|---:|
| **As above:** continuous zero rates, linear interpolation, 7% forward semiannual | 3.6933 | $\mathbf{\$4.38}$ |
| Linear interpolation of $\ln P(0,t)$ instead of zero rates | 3.6818 | $\$4.37$ |
| Zero rates read as annually compounded | 3.7276 | $\$4.43$ |
| Forward swap rate read as 7% continuous (7.124% semiannual) | 3.6933 | $\$4.75$ |

The 7% forward swap rate is an *input*. The OIS curve alone would imply 7.07%, so software that derives the forward from a single curve will not reproduce $\$4.38$. The compounding of the swap rate matters far more than the interpolation method.

**Corporate use.** A company that will borrow at a floating rate for 5 years, starting in 2 years, and wants fixed-rate funding can use it to guarantee a swap rate of no more than 6%. If the swap rate is lower in 2 years, it lets the option lapse.

**Equivalent bond option.** A 2-year European **put**, with strike $\$100$, on a bond that will then have 5 years to maturity and pays a 6% semiannual coupon.

---

### Answer Key at a Glance

| Q | Answer | Q | Answer |
|---|---|---|---|
| 29.1 | $\$100{,}000$, 3 months later | 29.13 | Yes |
| 29.2 | Payer = put; receiver = call | 29.14 | $\$179{,}483$ |
| 29.3 | $\$0.12$ | 29.15 | Volatility $=\sigma(T-t)\to0$ |
| 29.4 | Per caplet vs per cap | 29.16 | $\$2.36$ and $\$1.74$ |
| 29.5 | $\$0.60$ | 29.17 | 31.5%; 5.90% |
| 29.6 | Too high | 29.18 | Proof |
| 29.7 | $\$3.19$ | 29.19 | $\$3.75$ million |
| 29.8 | $\sigma_B=6.47\%$ | 29.20 | Bootstrap |
| 29.9 | Swap; the swap rate | 29.21 | $\$18.34$ (cash); $\$31.29$ (quoted) |
| 29.10 | $c+KP(0,T)=p+B_0-I$ | 29.22 | $\$39{,}273$ |
| 29.11 | Payer − receiver $=LA(s_F-s_K)$ | 29.23 | $\$0.398$ |
| 29.12 | Parity is model-free | 29.24 | $\$4.38$ |

---

## 9. Python Toolkit

The block is self-contained (NumPy and SciPy). Running it re-checks the main results in this guide in a few seconds. The simulations behind the Monte Carlo columns in Sections 7.3 and 7.6, and the shifted SABR fits in Section 7.6, are not included.

```python
import numpy as np
from math import exp, log, sqrt
from scipy.optimize import brentq, least_squares
from scipy.stats import norm

# ---------- undiscounted option formulas: w = +1 call/payer, -1 put/receiver ----------
def black(F, K, vol, T, w=1, shift=0.0):
    F, K, s = F + shift, K + shift, vol * sqrt(T)
    d1 = log(F / K) / s + s / 2
    return w * (F * norm.cdf(w * d1) - K * norm.cdf(w * (d1 - s)))

def bachelier(F, K, nvol, T, w=1):
    s = nvol * sqrt(T); d = (F - K) / s
    return w * (F - K) * norm.cdf(w * d) + s * norm.pdf(d)

# ---------- products ----------
def bond_option(B0, I, P, K, vol, T, w=1):                  # eqs (29.1)-(29.3)
    return P * black((B0 - I) / P, K, vol, T, w)

def cap(F, K, vol, r, T, m, w=1, L=100):                    # flat curves, w=-1 floor
    d = 1 / m                                               # first caplet observed at d
    return sum(L * d * exp(-r * (k + 1) * d) * black(F, K, vol, k * d, w)
               for k in range(1, round(T * m)))

def annuity(P, T, n, m):                                    # P is a discount function
    return sum(P(T + i / m) for i in range(1, n * m + 1)) / m

def swaption(sF, sK, vol, T, A, w=1, L=100):                # eqs (29.10), (29.11)
    return L * A * black(sF, sK, vol, T, w)

def spot_vols(flat, F, K, r):                               # annual resets, Section 3.8
    caplet = lambda k, v: 100 * exp(-r * (k + 1)) * black(F, K, v, k)
    out, prev = [], 0.0
    for n, v in enumerate(flat, start=1):                   # n caplets in the cap
        total = sum(caplet(k, v) for k in range(1, n + 1))
        out.append(brentq(lambda s: caplet(n, s) - (total - prev), 1e-4, 3))
        prev = total
    return out

def swap_vol(F, w, vols, rho):                              # frozen weights, Section 7.3
    x = np.asarray(F) * w * vols
    return sqrt(x @ rho @ x) / (np.asarray(F) @ w)

def sabr_vol(F, K, T, s0, beta, rho, v):                    # Section 7.6
    b, fk = 1 - beta, (F * K) ** ((1 - beta) / 2)
    corr = 1 + (b*b*s0*s0/24/fk**2 + rho*beta*v*s0/4/fk + (2 - 3*rho*rho)*v*v/24) * T
    if abs(F - K) < 1e-12:
        return s0 / fk * corr
    l = log(F / K); z = v / s0 * fk * l
    chi = log((sqrt(1 - 2*rho*z + z*z) + z - rho) / (1 - rho))
    return s0 / fk / (1 + b*b*l*l/24 + b**4*l**4/1920) * z / chi * corr

def normal_sabr(F, K, T, s0, rho, v):                       # beta = 0, Section 7.6
    c, z = 1 + (2 - 3*rho*rho) * v*v * T / 24, v / s0 * (F - K)
    if abs(z) < 1e-9:
        return s0 * c
    return s0 * c * z / log((sqrt(1 - 2*rho*z + z*z) + z - rho) / (1 - rho))

def fit_normal_sabr(F, T, offsets, vols):                   # exact ATM, least squares in rho, v
    atm = vols[list(offsets).index(0)]
    s0 = lambda r, v: atm / (1 + (2 - 3*r*r) * v*v * T / 24)
    err = lambda p: [1e4 * (normal_sabr(F, F + o, T, s0(*p), *p) - q) for o, q in zip(offsets, vols)]
    p = least_squares(err, [0, .3], bounds=([-.95, .01], [.95, 3])).x
    return s0(*p), *p

class HullWhite:                                            # Sections 4.7 and 7.1; annual 5% curve
    def __init__(self, a=.03, sig=.01, r=.05):
        self.H = lambda t: (1 - exp(-a * t)) / a
        self.V = lambda t: sig**2 * (exp(2 * a * t) - 1) / (2 * a)     # variance of state x
        self.D = lambda t: (1 + r) ** -t
        self.z = np.linspace(-9, 9, 4001); self.w = norm.pdf(self.z) * (self.z[1] - self.z[0])
    def P(self, t, T, x):
        h, H = self.H(t), self.H(T)
        return self.D(T) / self.D(t) * np.exp(-(H - h) * x - (H*H - h*h) * self.V(t) / 2)
    def N(self, t, x):                                      # model numeraire, N(0) = 1
        return np.exp(self.H(t) * x + self.H(t)**2 * self.V(t) / 2) / self.D(t)
    def E(self, f, t):                                      # E[f(x_t)]
        return self.w @ f(self.z * sqrt(self.V(t)))
    def swap(self, t, x, K, end):                           # receive K annually, pay floating
        return K * sum(self.P(t, i, x) for i in range(t + 1, end + 1)) + self.P(t, end, x) - 1
    def european(self, t, K, end, w=1):                     # w = +1 receiver, -1 payer
        return self.E(lambda x: 100 * np.maximum(w * self.swap(t, x, K, end), 0) / self.N(t, x), t)
    def floor(self, t0, K, end):
        let = lambda t: self.E(lambda x: 100 * self.P(t, t+1, x) / self.N(t, x)
                               * np.maximum(K - 1 / self.P(t, t+1, x) + 1, 0), t)
        return sum(let(t) for t in range(t0, end))
    def bermudan(self, dates, K, end, w=1):                 # backward induction
        g, q = np.polynomial.hermite_e.hermegauss(80); q = q / q.sum()
        x, val = self.z * sqrt(self.V(dates[-1])), None
        for j in range(len(dates) - 1, -1, -1):
            t = dates[j]; ex = 100 * np.maximum(w * self.swap(t, x, K, end), 0) / self.N(t, x)
            if val is not None:                             # exercise now or wait
                s = sqrt(self.V(dates[j + 1]) - self.V(t))
                ex = np.maximum(ex, sum(qi * np.interp(x + s * gi, x, val) for gi, qi in zip(g, q)))
            val = ex
        return self.E(lambda y: np.interp(y, x, val), dates[0])

if __name__ == "__main__":
    def near(x, y, tol):
        assert abs(x - y) <= tol, (x, y)
    flat = lambda r: (lambda t: exp(-r * t))
    # Example 29.1
    I, P = 50 * exp(-.0225) + 50 * exp(-.07125), exp(-1 / 12)
    near(bond_option(960, I, P, 1000, .09, 10/12), 9.49, .005)
    near(bond_option(960, I, P, 1000 + 100/12, .09, 10/12), 7.97, .005)
    # Example 29.2 and Question 29.16
    t = np.arange(1, 21) / 2; cf = np.where(t == 10, 104.0, 4.0); pv = cf * np.exp(-.05 * t)
    B0, I, T = pv.sum(), pv[t < 2.25].sum(), 2.25
    P = exp(-.05 * T); FB = (B0 - I) / P; y = 2 * (exp(.025) - 1); late = t > T
    D = ((t - T) * pv)[late].sum() / P / FB / (1 + y / 2)
    near(B0, 122.82, .005); near(D, 5.846, .001)
    near(bond_option(B0, I, P, 117, D * y * .2, T, -1), 2.36, .005)
    near(bond_option(B0, I, P, 115, D * y * .2, T, -1), 1.74, .005)
    # Example 29.3, with backward-looking variants
    k = .25 * 1e7 * exp(-.065 * 1.25)
    for T, v in [(1, 5190), (1 + .25/3, 5641), (1.125, 5863)]:
        near(k * black(.07, .08, .2, T), v, .6)
    # Example 29.4 and swaption questions
    A = annuity(flat(.06), 5, 3, 2)
    near(swaption(.06194, .062, .2, 5, A), 2.19, .005)
    near(swaption(.05, .05, .2, 4, annuity(flat(.047), 4, 3, 1), L=1e7), 179483, 1)   # Q14
    near(swaption(.067, .06, .21, 1, annuity(flat(.065), 1, 5, 2)), 3.75, .005)       # Q19
    near(swaption(.08, .076, .25, 4, annuity(flat(.078), 4, 5, 1), -1, 1e6), 39273, 1) # Q22
    z = lambda t: np.interp(t, [1, 2, 5, 10], [.05, .06, .065, .07])
    near(swaption(.07, .06, .15, 2, annuity(lambda t: exp(-z(t)*t), 2, 5, 2)), 4.38, .005)  # Q24
    # Bond option and cap questions
    near(bond_option(125, 10, exp(-.1), 110, .08, 1, -1), .12, .005)                  # Q3
    near(250 * exp(-.1725) * black(.12, .13, .12, 1.25), .60, .005)                   # Q5
    near(bond_option(105, 102 - 100*exp(-.4), exp(-.4), 100, .02, 4), 3.19, .005)     # Q7
    for K, v in [(900, 18.34), (900 + 35*5/6, 31.29)]:                                # Q21
        near(bond_option(910, 35*exp(-.02), exp(-.16/3), K, .10, 8/12, -1), v, .005)
    vol = brentq(lambda s: cap(.067, .08, s, .065, 5, 2) - 3, .01, 1)                 # Q17
    floor = brentq(lambda x: cap(.067, x, vol, .065, 5, 2, -1) - 3, .02, .08)
    near(vol, .315, .0005); near(floor, .0590, .00005)
    near(cap(.06, .07, .2, .058, 5, 4) - cap(.06, .05, .2, .058, 5, 4, -1), .398, .0005)  # Q23
    # Section 3.8 bootstrap, 3.10 negative rate, 7.2 normal vol
    for a, b in zip(spot_vols([.18, .20, .205, .20], .05, .05, .05), [.18, .2150, .2125, .1885]):
        near(a, b, .0001)
    near(.25 * 1e7 * exp(.003 * 2.25) * bachelier(-.002, 0, .006, 2), 6239, 1)
    near(black(-.002, 0, .3188, 2, shift=.02), bachelier(-.002, 0, .006, 2), 1e-6)
    near(brentq(lambda s: bachelier(.03, .03, s, 1) - black(.03, .03, .33, 1), 1e-4, .1), .009855, 1e-6)
    # Section 7.3 swaption vol, 7.6 SABR
    w = np.exp(-.06 * np.arange(5.5, 8.1, .5)); w /= w.sum(); g = np.arange(6) / 2
    for beta, v in [(0, .2), (.05, .1953), (.1, .1908), (.5, .1617)]:
        near(swap_vol([.0609] * 6, w, .2, np.exp(-beta * abs(g[:, None] - g))), v, .0001)
    for K, v in [(.01, .536), (.03, .330), (.06, .281)]:
        near(sabr_vol(.03, K, 5, .0550068512, .5, -.3, .4), v, .0005)
    # Section 2.8: wrong and right volatility for the 9-year option
    for s, price, prob in [(.15, .0598, .342), (.03, .0120, .046)]:
        near(black(1, 1, s / 3, 9), price, .00005); near(norm.cdf((-.05 - s*s/2) / s), prob, .0005)
    # Section 4.7: co-terminal Europeans <= Bermudan <= floor
    hw = HullWhite(); eur = [hw.european(t, .05, 10) for t in range(5, 10)]
    for x, y in zip(eur, [2.750, 2.348, 1.855, 1.290, .668]):
        near(x, y, .001)
    berm, fl = hw.bermudan([5, 6, 7, 8, 9], .05, 10), hw.floor(5, .05, 10)
    near(berm, 3.063, .001); near(fl, 3.305, .001); assert max(eur) <= berm <= fl
    # Section 5.6: same price, three deltas
    sF, A = 2 * (exp(.03) - 1), annuity(flat(.06), 5, 3, 2); p = black(sF, .062, .2, 5)
    nv = brentq(lambda s: bachelier(sF, .062, s, 5) - p, .001, .05)
    sv = brentq(lambda s: black(sF, .062, s, 5, shift=.02) - p, .01, 1)
    near(nv, .01219, 1e-5); near(sv, .1503, .0001)
    for f, dlt in [(lambda F: black(F, .062, .2, 5), 11480), (lambda F: bachelier(F, .062, nv, 5), 9698),
                   (lambda F: black(F, .062, sv, 5, shift=.02), 11040)]:
        near(1e4 * A * (f(sF + 1e-6) - f(sF - 1e-6)) / 2e-6, dlt, 1)
    # Section 7.1: each variable is a martingale only under its own measure
    ann = lambda x: sum(hw.P(5, i, x) for i in range(6, 11)); A0 = sum(hw.D(i) for i in range(6, 11))
    bond = lambda x: hw.swap(5, x, .05, 10) + 1
    rate = lambda x: 1 / hw.P(5, 6, x) - 1
    swp = lambda x: (1 - hw.P(5, 10, x)) / ann(x)
    for g, g0, vals in [(lambda x: 1.0, hw.D(5), (1.00000, .05044, .05116)),
                        (lambda x: hw.P(5, 6, x), hw.D(6), (1.00180, .05000, .05075)),
                        (ann, A0, (1.00505, .04921, .05000))]:
        ev = lambda f: hw.E(lambda x: f(x) * g(x) / hw.N(5, x), 5) / g0
        for f, v in zip((bond, rate, swp), vals):
            near(ev(f), v, 1e-5)
        near(100 * g0 * ev(lambda x: np.maximum(swp(x) - .05, 0) * ann(x) / g(x)), 2.7495, .0001)
    # Section 7.2: a very large shift turns shifted Black into Bachelier
    near(black(.03, .035, .01 / 100.03, 5, shift=100), bachelier(.03, .035, .01, 5), 1e-6)
    # Section 7.6: normal SABR smile and cube nodes
    for K, v in [(-.012, 61.0), (-.002, 61.2), (.008, 67.4), (.018, 76.5)]:
        near(1e4 * normal_sabr(-.002, K, 2, .006, .2, .35), v, .06)
    off = [-.02, -.01, -.005, 0, .005, .01, .02]
    for F, T, q, ans in [(.032, 1, [106, 97, 95, 95, 97, 101, 112], (93.1, .08, .49)),
                         (.034, 1, [108, 99, 96, 95, 96, 99, 108], (93.3, .00, .47)),
                         (.036, 5, [93, 88, 86.5, 86, 86.5, 88, 93], (82.7, .00, .31)),
                         (.037, 10, [80, 76.5, 75.5, 75, 75.2, 76, 79], (71.9, -.02, .23))]:
        s0, rho, v = fit_normal_sabr(F, T, off, [x / 1e4 for x in q])
        near(1e4 * s0, ans[0], .06); near(rho, ans[1], .006); near(v, ans[2], .006)
    # Q23: totals, first and last caplet/floorlet, compounding variants
    near(cap(.06, .07, .2, .058, 5, 4), 1.514, .0005); near(cap(.06, .05, .2, .058, 5, 4, -1), 1.116, .0005)
    for T, c, f in [(.25, .0042, .0018), (4.75, .1290, .0990)]:
        near(25 * exp(-.058 * (T + .25)) * black(.06, .07, .2, T), c, .00005)
        near(25 * exp(-.058 * (T + .25)) * black(.06, .05, .2, T, -1), f, .00005)
    collar = lambda F, r: cap(F, .07, .2, r, 5, 4) - cap(F, .05, .2, r, 5, 4, -1)
    near(collar(4 * (exp(.015) - 1), .058), .496, .0005); near(collar(.06, 4 * log(1.0145)), .399, .0005)
    # Q24: convention variants
    X = np.array([1, 2, 5, 10]); Y = np.array([.05, .06, .065, .07])
    for P, F, v in [(lambda t: exp(-np.interp(t, X, X * Y)), .07, 4.37),
                    (lambda t: (1 + z(t)) ** -t, .07, 4.43),
                    (lambda t: exp(-z(t) * t), 2 * (exp(.035) - 1), 4.75)]:
        near(swaption(F, .06, .15, 2, annuity(P, 2, 5, 2)), v, .005)
    print("All checks passed")
```

---

## 10. Formula Sheet, Pitfalls & Mastery Checklist

### 10.1 Formula Sheet

| Topic | Formula |
|---|---|
| Bond call | $P(0,T)[F_BN(d_1)-KN(d_2)]$ |
| Forward bond price | $F_B=(B_0-I)/P(0,T)$ |
| Cash strike | Quoted strike + accrued interest at option expiry |
| Yield to price volatility | $\sigma_B=D\,y_0\,\sigma_y$ |
| Caplet | $L\delta_kP(0,t_{k+1})[F_kN(d_1)-R_KN(d_2)]$, with $\sigma_k\sqrt{t_k}$ |
| Floorlet | $L\delta_kP(0,t_{k+1})[R_KN(-d_2)-F_kN(-d_1)]$ |
| Caplet as a bond put | Strike $L$, face value $L(1+R_K\delta_k)$, expiry $t_k$ |
| Cap–floor parity | Cap − floor = swap receiving floating, paying $R_K$ |
| Annuity | $A=\frac1m\sum P(0,T_i)$, or $\sum a_iP(0,T_i)$ |
| Payer swaption | $LA[s_FN(d_1)-s_KN(d_2)]$ |
| Receiver swaption | $LA[s_KN(-d_2)-s_FN(-d_1)]$ |
| Swaption parity | Payer − receiver $=LA(s_F-s_K)$ |
| Bachelier call | $(F-K)N(d)+\sigma^*\sqrt T\,N'(d)$, $\;d=(F-K)/(\sigma^*\sqrt T)$ |
| Shifted lognormal | Black with $F+\alpha$, $K+\alpha$ |
| Change of numeraire | $V_0=g(0)\,\mathbb E^g[V_T/g(T)]$, with $d\mathbb Q^g/d\mathbb Q=g(T)/[g(0)M(T)]$ |
| Callable / puttable bond | Straight bond − receiver swaption / straight bond + payer swaption |
| Bermudan bounds | Best co-terminal European ≤ Bermudan ≤ floor (receiver) or cap (payer) |
| Key rate sensitivities | $\sum_j\text{KR01}_j=\text{DV01}$ (first order) |
| Backward-looking caplet | $t_k\to\frac12(t_k+t_{k+1})$ (Hull); $t_k+\delta/3$ (Section 7.5) |

### 10.2 Common Pitfalls

1. **Discounting a caplet to $t_k$.** The payoff arrives at $t_{k+1}$. Only the volatility uses $t_k$.
2. **Counting an extra caplet.** There is no payoff on the first reset date.
3. **Mixing clean and dirty prices.** $F_B$ and $K$ must both be cash prices.
4. **Using today's accrued interest** rather than accrued interest at option expiry.
5. **Subtracting all coupons** in (29.3). Only those paid during the option's life count.
6. **Using today's duration** in (29.4). It must be the duration at option maturity.
7. **Mixing compounding conventions.** $F_k$, $R_K$, $s_F$ and $s_K$ use the payment frequency; zero rates here are continuous.
8. **Using the swap's life in $\sqrt T$** for a swaption. $T$ is the option's life.
9. **Reversing the bond equivalence.** *Payer* = *put*, because paying fixed gains when bond prices fall.
10. **Treating a flat volatility as the caplet's own volatility.**
11. **Confusing a 1% normal volatility with a 1% lognormal volatility.**
12. **Hedging net DV01 only.** A swaption's bucket exposures are large and of opposite sign.
13. **Using one $\sigma_B$ for every option on a bond.** It must fall towards zero as the option maturity approaches the bond's maturity.
14. **Hedging a multi-call bond with one European swaption.** This leaves the switch option unhedged.
15. **Quoting a shifted-Black or SABR volatility without its shift** (and $\beta$).

### 10.3 Mastery Checklist

Before moving to **Chapter 30 (Convexity, Timing, and Quanto Adjustments)**, make sure you can do each of these without notes:

- [ ] Identify the embedded option, and its owner, in a callable bond, a puttable bond, a redeemable deposit and a loan commitment.
- [ ] Price Example 29.1 with both strike definitions.
- [ ] Sketch Figures 29.1 and 29.2 and explain the pull to par.
- [ ] Convert a yield volatility to a price volatility with consistent compounding.
- [ ] Derive (29.6) and state the strike and face value of the equivalent bond put.
- [ ] Prove cap–floor parity and explain the first-reset-date adjustment.
- [ ] Bootstrap spot volatilities from flat volatilities.
- [ ] Name the numeraire for each of the three models and say what it makes a martingale.
- [ ] Price a payer and a receiver swaption and check them with parity.
- [ ] Explain why a cap is a portfolio of options but a swaption is a single option.
- [ ] Price a caplet when the forward rate is negative.
- [ ] Compare four ways of defining delta, and say which one traders prefer.
- [ ] Explain why the three models are mutually inconsistent, and what correlation has to do with it.
- [ ] Say when "expected value = forward value, then discount" fails.
- [ ] Explain why Black's bond option model is inconsistent across option maturities on the same bond.
- [ ] Map callable and puttable bonds to receiver and payer swaptions, and give both bounds for a Bermudan.
- [ ] Prove the martingale property and pricing formula for all three models, including the multi-curve caplet.
- [ ] Derive the Bachelier formula from $F_T\sim\mathcal N(F_0,\sigma_N^2T)$.
- [ ] Read a KR01 ladder, and describe how a SABR cube is calibrated.
