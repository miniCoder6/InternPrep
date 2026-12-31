# Chapter 34: Swaps Revisited — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 34 (pp. 773–784)

> **Chapter Thesis:** Every swap belongs to one of three groups. If each payment is linear in a rate paid at its natural time and in its natural currency, **assume forward rates are realized**. If the payment is linear but the rate is paid at the wrong time, in the wrong form or in the wrong currency, **assume *adjusted* forward rates are realized**. If someone has a choice, or a payment depends on a condition, the swap is a plain swap **plus options**. The skill this chapter teaches is sorting a term sheet into the right group.

---

## Table of Contents

1. [Big Picture, Notation & Swap Map](#1-big-picture-notation--swap-map)
2. [Section 34.1 — Variations on the Vanilla Deal](#2-section-341--variations-on-the-vanilla-deal)
3. [Section 34.2 — Compounding Swaps](#3-section-342--compounding-swaps)
4. [Section 34.3 — Currency and Nonstandard Swaps](#4-section-343--currency-and-nonstandard-swaps)
5. [Section 34.4 — Equity Swaps](#5-section-344--equity-swaps)
6. [Section 34.5 — Accrual Swaps](#6-section-345--accrual-swaps)
7. [Section 34.5 — Cancelable Swaps](#7-section-345--cancelable-swaps)
8. [Section 34.5 — Cancelable Compounding Swaps](#8-section-345--cancelable-compounding-swaps)
9. [Section 34.6 — Other Swaps](#9-section-346--other-swaps)
10. [Complete Worked Solutions to All Practice Questions (34.1–34.7)](#10-complete-worked-solutions-to-all-practice-questions-341347)
11. [Python Toolkit](#11-python-toolkit)
12. [Formula Sheet, Pitfalls & Mastery Checklist](#12-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture, Notation & Swap Map

### 1.1 The Standard Recipe and Why It Works
1. Calculate the net cash flows **assuming future rates equal today's forward rates**.
2. **Discount** them at the risk-free (OIS) rate.

This is not a forecast. A payment of $L R_i\tau$ at $T_{i+1}$, where $R_i$ applies to $[T_i,T_{i+1}]$, has value
$$P(0,T_{i+1})\,E_{i+1}(R_i)\,L\tau=P(0,T_{i+1})\,F_i\,L\tau$$
because $F_i$ is a martingale when the numeraire is $P(t,T_{i+1})$. Equivalently, an FRA that swaps $R_i$ for $F_i$ costs nothing, so you can lock the forward rates in.

The recipe therefore needs **three conditions**: the payment is *linear* in the rate, it is made at the *end of the rate's own period*, and it is in the *rate's own currency*.

### 1.2 Decision Tree

```
        Does any party have a choice, or does a payment depend
        on a condition (a range, a trigger, a max or min)?
                 |                             |
                YES                            NO
                 |                             |
       PLAIN SWAP + OPTIONS         Is each rate paid at its natural
       accrual    -> binaries       time, in its natural form and in
       cancelable -> swaptions      its natural currency?
       5/30 swap  -> spread option       |              |
                                        YES             NO
                                         |              |
                                 ASSUME FORWARDS   ASSUME ADJUSTED FORWARDS
                                 ARE REALIZED      swap rate / yield -> (30.1)
                                                   wrong time        -> (30.3)
                                                   wrong currency    -> (30.5)
```

### 1.3 The Swap Map

| Swap | Group | Extra inputs beyond the curves |
|---|---|---|
| Amortizing, step-up, unequal principals or frequencies | Forwards | None |
| Basis swap | Forwards | None (a curve for each rate) |
| Compounding swap | Forwards, sometimes approximately | None |
| Fixed/floating currency swaps | Forwards | Spot exchange rate, basis |
| Equity swap (total return) | Replication | Current index level only |
| Constant maturity swap (CMS) | Adjusted forwards | Swap rate volatility, correlation |
| Diff swap | Adjusted forwards | Rate volatility, FX volatility, correlation |
| Accrual swap | Options | Volatility, and in practice the skew |
| Cancelable swap | Options | Swaption volatility or a term structure model |
| Index amortizing swap | Options, path-dependent | A term structure model |

### 1.4 Notation

| Symbol | Meaning |
|---|---|
| $L,\ L_i$ | Notional principal, constant or for period $i$ |
| $R_i,\ F_i$ | Floating rate for a period and its forward value today |
| $\tau$ | Accrual period in years |
| $P(t,T)$ | Risk-free zero-coupon bond price |
| $s,\ s_c$ | Spread added to the *interest* rate; spread added to the *compounding* rate |
| $E,\ E_0$ | Equity index now, and at the last payment date |
| $R_K,\ Q$ | Accrual cutoff rate and the fixed rate that accrues |
| $s_i$ | In Section 6 only: payment date for accrual day $i$ |

### 1.5 Concordance

| Hull reference | Content | In this guide |
|---|---|---|
| Business Snapshot 34.1 | Swap with unequal principals and frequencies | [2.2](#22-business-snapshot-341-unequal-principals-and-frequencies), Question 34.1 |
| Business Snapshot 34.2, footnote 1 | Compounding swap | [3.1](#31-business-snapshot-342), [3.3](#33-when-is-the-recipe-exact-footnote-1) |
| Example 34.1 | Compounding swap valuation | [3.2](#32-example-341-worked-out) |
| Business Snapshot 34.3, footnote 3 | Equity swap | [5](#5-section-344--equity-swaps) |
| Section 34.5 | Accrual, cancelable, cancelable compounding | [6](#6-section-345--accrual-swaps)–[8](#8-section-345--cancelable-compounding-swaps) |
| Business Snapshot 34.4 | P&G's 5/30 swap | [9.3](#93-business-snapshot-344-the-pg-530-swap), Question 34.7 |

> **Precision note.** Hull numbers no equations in this chapter; numbers such as (30.1) refer to Chapter 30. All results were recomputed at full precision. Sections marked *(beyond Hull)* are additions.

---

## 2. Section 34.1 — Variations on the Vanilla Deal

### 2.1 Principals That Change on a Schedule

| Swap | Principal | Hull's typical user |
|---|---|---|
| **Step-up** | Increases with time | A construction company that borrows more and more at floating and wants fixed |
| **Amortizing** | Decreases with time | A company with fixed-rate debt on a repayment schedule that wants floating |

"In a predetermined way" is the key phrase. If the schedule is known today, each payment is still linear in one rate, so the recipe works.

### 2.2 Business Snapshot 34.1: Unequal Principals and Frequencies

| Term | Fixed side | Floating side |
|---|---|---|
| Payer | Microsoft | Goldman Sachs |
| Principal | USD 100 million | USD **120** million |
| Rate | 2% per annum | 3-month compounded SOFR |
| Day count | Actual/365 | Actual/360 |
| Payments | Every **6** months | Every **3** months |
| First and last payment | 11 July 2021, 11 January 2026 | 11 April 2021, 11 January 2026 |

Trade date 4 January 2021, effective 11 January 2021, *following business day* convention, U.S. calendar.

The two legs never need to match. Value each one separately:
$$V_{\text{Microsoft}}=\underbrace{120\,[1-P(0,T_n)]}_{\text{floating leg}}-\underbrace{100\times0.02\sum_i\tau_iP(0,T_i)}_{\text{fixed leg}}\quad(\$\text{ million, at the start})$$
**Quick consequence:** the fixed rate that makes this swap worth zero is $120/100=1.2$ times the ordinary par swap rate.

### 2.3 The Par Rate for Any Schedule *(beyond Hull)*
Setting the two legs equal gives
$$\boxed{K=\frac{\sum_iL_i\tau_iP(0,T_i)F_i}{\sum_iL_i\tau_iP(0,T_i)}}$$
The par rate is a **weighted average of forward rates**, with weights equal to discounted principals.

**Example.** Annual payments; 1-year forward rates of 2.0%, 2.5%, 3.0%, 3.5% and 4.0% for years 1 to 5:

| Schedule (\$ million) | Par fixed rate |
|---|---:|
| Constant: 100, 100, 100, 100, 100 | 2.968% |
| Amortizing: 100, 80, 60, 40, 20 | **2.643%** |
| Step-up: 20, 40, 60, 80, 100 | **3.307%** |

With an upward-sloping curve, amortizing swaps have *lower* par rates because they put weight on the early, low forwards.

**Hedging view.** The amortizing swap above is exactly five vanilla swaps of \$20 million each, with lives of 1, 2, 3, 4 and 5 years. That is how it can be hedged with liquid instruments.

### 2.4 Which Floating Rate?
- **Before:** LIBOR was the most common floating rate.
- **As LIBOR is phased out:** overnight rates compounded over the period, as in an OIS, become more common.
- **A continuing need:** banks would like a floating rate that includes a **credit spread**, because their own funding costs do.

The recipe works in every case. Use **two curves**: project cash flows with the reference rate's forward curve, and discount with the risk-free (OIS) curve.

A **basis swap** exchanges one floating rate for another. It suits a company whose assets earn one floating rate and whose liabilities cost a different one.

### 2.5 LIBOR-in-Arrears and CMS Swaps (Timing & Convexity Corrections)
Unlike a vanilla swap—where the floating rate $R_k$ observed at $t_k$ is paid naturally at $t_{k+1} = t_k + \tau$—two important Section 34.1 variations break natural payment alignment:
- **LIBOR-in-Arrears Swap:** Observed at $t_k$ (or $t_{k+1}$) and paid **immediately at $t_k$** rather than $t_{k+1}$. Because the rate is paid early by $\tau$, the forward rate must be adjusted upward via the **timing adjustment** (Chapter 30 eq. 30.3 / exact caplet strip):
  $$F_k^{\text{arrears}} = F_k + \frac{\tau F_k^2 \left(e^{\sigma_k^2 t_k} - 1\right)}{1 + \tau F_k} \approx F_k + \frac{\tau F_k^2 \sigma_k^2 t_k}{1 + \tau F_k}$$
- **Constant Maturity Swap (CMS):** Exchanges a floating rate (or fixed rate) for a **long-tenor swap rate** $y_k$ (e.g., 10-year swap rate observed at $t_k$) paid as a single cash flow at $t_k$ (or $t_{k+1}$). Because $y_k$'s natural numeraire is its swap annuity $G(y_k)$ rather than a single zero-coupon bond $P(t_k, t_{k+1})$, each reset requires **both** a convexity adjustment ($-\tfrac{1}{2} y_0^2 \sigma_y^2 t_k \frac{G''}{G'}$) and (if paid at $t_{k+1}$) a timing adjustment.

---

## 3. Section 34.2 — Compounding Swaps

### 3.1 Business Snapshot 34.2
A compounding swap has **one payment date**, at the end. Interest is not paid when earned; it is compounded forward.

| Term | Fixed side (Microsoft pays) | Floating side (Goldman pays) |
|---|---|---|
| Principal | USD 100 million | USD 100 million |
| Interest rate | 2% | SOFR + 20 bp |
| **Compounding rate** | 2.3% | SOFR (no spread) |
| Compounding dates | Quarterly | Quarterly |
| Payment date | 11 January 2026 | 11 January 2026 |

> **Two rates per side.** The *interest rate* applies to the principal. The *compounding rate* applies to interest already earned. Mixing them up is the most common error.

For $n$ periods of length $\tau$, with constant interest rate $c$ and compounding rate $r_c$, the final payment is
$$\boxed{A_n=Lc\tau\sum_{i=0}^{n-1}(1+r_c\tau)^i=Lc\tau\,\frac{(1+r_c\tau)^n-1}{r_c\tau}}$$

### 3.2 Example 34.1 Worked Out
Three years, annual resets, \$100 million. Pay fixed, receive floating. Fixed: 4%, compounded at 3.9%. Floating: 12-month rate, compounded at the 12-month rate minus 20 bp. All forward rates are 5%; OIS rates are 4%.

| End of year | Fixed amount (\$m) | Floating amount (\$m) |
|---:|---|---|
| 1 | $4.000$ | $5.000$ |
| 2 | $4.000\times1.039+4=8.156$ | $5.000\times1.048+5=10.240$ |
| 3 | $8.156\times1.039+4=\mathbf{12.474}$ | $10.240\times1.048+5=\mathbf{15.731}$ |

$$V=\frac{15.731-12.474}{1.04^3}=\mathbf{\$2.895\text{ million}}$$
(Without intermediate rounding the answer is \$2.896 million.) Forwards of 5% are used for **projection** and OIS rates of 4% for **discounting**.

### 3.3 When Is the Recipe Exact? (Footnote 1)

| How $Q$ grows over one period | Recipe |
|---|---|
| $Q(1+R\tau)$, no compounding spread | **Exact** |
| $Q(1+R\tau)(1+s_c\tau)$ | **Exact** |
| $Q[1+(R+s_c)\tau]$, the usual convention | **Small approximation** |

**Proof** *(beyond Hull; for a risk-free floating rate)*. Suppose \$1 is invested at $T_i$ and rolled over at the floating rate until $T_n$. It becomes $\prod_{j}(1+R_j\tau)$. Buying the bond maturing at $T_i$ today finances this strategy, so its value today is $P(0,T_i)$. Therefore
$$E_{T_n}\left[\prod_{j=i+1}^{n}(1+R_j\tau)\right]=\frac{P(0,T_i)}{P(0,T_n)}=\prod_{j=i+1}^{n}(1+F_j\tau)$$
The product of **every** consecutive period's growth factor has an expectation equal to its forward value.
- *No spread:* interest from period $i$ is $(1+R_i\tau)-1$ times later growth factors, a difference of two such products. Exact.
- *Multiplicative spread:* the constant $(1+s_c\tau)^k$ factors out. Exact.
- *Additive spread:* expanding $\prod(1+R_j\tau+s_c\tau)$ creates products with **some periods missing**. The remaining rates are correlated with the numeraire $P(t,T_n)$, and nothing cancels that effect. $\blacksquare$

The interest spread $s$ never causes a problem; only the compounding spread $s_c$ does.

**How small is the error?** Under a normal (Ho–Lee) model with a rate volatility of 1% per year, a flat 3% semiannual curve and \$100 million:

| Swap | $s,\ s_c$ | Forwards recipe, final payment | True expectation | Error |
|---|---:|---:|---:|---:|
| 10 years, semiannual | 50, 50 bp | \$41.4777m | \$41.4727m | \$0.0049m |
| Question 34.3 (2 years, semiannual) | 10, 20 bp | \$6.350394m | \$6.350388m | \$5 |

The 10-year error is about 0.01% of the payment. Hull's word "small" is justified.

> **If the reference rate is not risk-free,** as in Example 34.1, the argument also needs an assumption about the spread between the two rates, for example that it is deterministic.

---

## 4. Section 34.3 — Currency and Nonstandard Swaps

### 4.1 Three Kinds of Currency Swap

| Type | Example: USD side | Example: GBP side |
|---|---|---|
| **Fixed-for-fixed** | Fixed rate on USD principal | Fixed rate on GBP principal |
| **Floating-for-floating** | USD floating (+ spread) on USD principal | GBP floating (+ spread) on GBP principal |
| **Cross-currency interest rate swap** | Floating | Fixed (or the reverse) |

Principals are usually specified in both currencies and exchanged at the **start and end**.

### 4.2 Valuation
1. Assume each currency's forward rates are realized.
2. Discount **USD flows at USD zero rates** and **GBP flows at GBP zero rates**.
3. Convert to one currency at the **current spot** exchange rate.

**Example** *(beyond Hull)*. Receive 3% annually on £80 million; pay USD floating on \$100 million; three years left; a payment has just been made. The GBP curve is flat at 3.5% (annual) and spot is 1.2700 USD per GBP.

- GBP fixed leg with principal: $80\left[\sum_{k=1}^3\frac{0.03}{1.035^k}+\frac1{1.035^3}\right]=£78.879$ million, or \$100.177 million.
- USD floating leg with principal: \$100 million, because a risk-free floater is worth par on a reset date.
- **Value: $+\$0.177$ million.**

### 4.3 "Zero-Value" Calibration and Footnote 2
Trades that could be done today at mid-market must be valued at zero. Otherwise, as footnote 2 warns, a bank's own traders can arbitrage its valuation system.

This matters for floating-for-floating swaps. Discounting both legs at their own risk-free rates says that floating versus floating with no spread is worth zero. The market instead quotes a **cross-currency basis spread**. Practitioners adjust one currency's discount curve until quoted basis swaps have zero value, then use that curve for all other cross-currency trades. (Chapter 7 of this series, Section 15.4, covers the basis.)

### 4.4 When Forwards Must Be Adjusted

| Payment depends on | Adjustment | Equation |
|---|---|---|
| A bond yield or swap rate | Convexity | (30.1) |
| A rate observed and paid at unnatural times | Timing | (30.3) |
| A rate in one currency applied to principal in another | Quanto | (30.5) |

The recipe becomes **"assume *adjusted* forward rates are realized."**

### 4.5 Constant Maturity Swaps: Two Adjustments at Once *(beyond Hull)*
In a CMS, the floating payment is a long swap rate. Let $y$ be the forward swap rate observed at $T$ and paid at $T+\tau$. The swap rate is paid once rather than along its whole annuity (convexity), and it is paid $\tau$ late (timing). To first order:
$$\boxed{y^{\text{adj}}=y-\underbrace{\frac12y^2\sigma_y^2T\frac{G''(y)}{G'(y)}}_{\text{convexity, }>0}-\underbrace{\frac{y\,\tau F\rho\,\sigma_y\sigma_FT}{1+F\tau}}_{\text{timing}}}$$
Here $F$ is the forward rate for $[T,T+\tau]$, $\sigma_F$ is its volatility and $\rho$ is its correlation with $y$.

**Example.** A 5-year swap receives the 10-year swap rate annually, observed at the start of each year. The curve is flat at 4% (annual), $\sigma_y=\sigma_F=20\%$, $\rho=0.7$:

| Payment year | Observed at | Convexity (bp) | Timing (bp) | Adjusted rate |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0.00 | 0.00 | 4.0000% |
| 2 | 1 | +3.19 | −0.43 | 4.0276% |
| 3 | 2 | +6.37 | −0.86 | 4.0551% |
| 4 | 3 | +9.56 | −1.29 | 4.0827% |
| 5 | 4 | +12.74 | −1.72 | 4.1102% |

The fair fixed rate is 4.053%, **5.3 bp above** the swap rate. On \$100 million, ignoring the adjustments would misprice the swap by \$0.236 million.

### 4.6 Differential (Diff) Swaps
A **diff swap** applies a floating rate in currency $Y$ to a principal in currency $X$. It expresses a view on foreign rates with no currency exposure in the payoff. The adjusted forward rate for a rate observed at $t_i$ is
$$\boxed{F_i^{\text{adj}}=F_i\,e^{\rho_i\,\sigma_{F,i}\,\sigma_{W,i}\,t_i}}$$
where $W$ is the forward exchange rate in units of **$Y$ per unit of $X$** (rate currency per payment currency) and $\rho_i$ is its correlation with $F_i$.

- Use $t_i$, the **observation** time. The rate stops moving once it is observed.
- Discount in the **payment** currency.
- The first payment needs no adjustment, because its rate is already known.

Question 34.6 is a complete example.

---

## 5. Section 34.4 — Equity Swaps

### 5.1 Structure and Uses
One side pays the return on an equity index applied to a principal. The other pays a fixed or floating return. In **Business Snapshot 34.3**, Microsoft pays the 3-month total return on the S&P 500 on \$100 million:
$$\text{Equity payment}=100\,\frac{I_1-I_0}{I_0}$$
Goldman Sachs pays 3-month compounded SOFR (Actual/360) on \$100 million. Payments are quarterly for five years, and $I_0$ **resets** at each payment date.

- **Use:** a fund manager can raise or cut index exposure without trading stock.
- **Interpretation:** a package of forward contracts on the index.
- **Total return index:** dividends are reinvested, so the payer passes on dividends as well as price changes.
- **Negative returns:** if the index falls, the equity "receiver" *pays* the loss as well as the floating interest.

### 5.2 Why the Value Is Zero at the Start and After Each Payment

```
  Payment date k            during the period             Payment date k+1
  borrow L        --->      hold L of the index   --->    sell index: L(I1/I0)
  buy index: -L             (reinvest dividends)          repay loan: L(1 + R)
  net cost 0                                              net: L(I1/I0 - 1) - L R
```
The final cash flow is exactly equity return minus floating interest, and the strategy costs nothing. Repeating it each period replicates the whole swap. So the swap is worth zero at the start and immediately after every payment, **whatever the index volatility or expected return**.

### 5.3 Value Between Payment Dates
Future periods are worth zero at the next payment date, so only the **next** exchange matters. Let $a$ be the floating interest per dollar earned so far, compounded from observed overnight rates, and let $P$ be the discount factor to the next payment date.

- **Floating payment.** Investing $L(1+a)$ now at the overnight rate gives $L(1+R)$ at the payment date, so the interest alone is worth $L(1+a)-LP$.
- **Equity payment.** Holding $L/E_0$ index units gives $LI_1/E_0$, so the return alone is worth $L\dfrac{E}{E_0}-LP$.

$$\boxed{V_{\text{receive equity}}=L\left[\frac{E}{E_0}-(1+a)\right]}$$

> **Precision flag: Hull's equity term.** The text gives the value of the next equity cash flow as $L(E-E_0)/E_0=LE/E_0-L$. The replication argument gives $LE/E_0-LP$. The two agree only when $P=1$.
>
> **A quick test:** at the start of the swap, $E=E_0$ and $a=0$. Hull's expression makes the equity payment worth 0, but the floating payment is worth $L(1-P)>0$. The swap would then not be worth zero, contradicting the result in Section 5.2. Using $-LP$ on **both** legs restores consistency. The gap is $L(1-P)$, which is small for quarterly payments but not negligible.

**Example.** $L=\$100$ million, $E_0=4{,}000$, $E=4{,}100$. Of a 92-day quarter, 61 days have passed with overnight rates averaging about 4% (Actual/360), so $a\approx0.00678$. The rate for the last 31 days is 4.2%, so $P=0.99640$.

| Item (\$ million) | Replication | Using $L(E-E_0)/E_0$ |
|---|---:|---:|
| Equity payment | $102.500-99.640=2.860$ | $2.500$ |
| Floating payment | $100.678-99.640=1.038$ | $1.038$ |
| **Swap, receive equity** | **1.822** | 1.462 |

### 5.4 Extensions *(beyond Hull)*

| Variation | Value to the equity receiver |
|---|---|
| **Fixed instead of floating** | $LE/E_0-B_{\text{fix}}$, where $B_{\text{fix}}$ is the bond with the remaining fixed payments and principal $L$ |
| **Price-return index, dividend yield $q$** | At the start: $-L\sum_kP(0,T_{k-1})\left(1-e^{-q\tau}\right)$. The receiver misses the dividends, so the floating side needs a negative spread |

- **Delta.** The equity receiver is long $L/E_0$ index units and must rebalance at each reset, because the *dollar* principal is constant.
- **Financing spread.** Dealers quote floating **plus or minus a spread**, which reflects funding, stock borrowing fees and dividend taxes.
- **Credit exposure** is reset toward zero at each payment. A large market move within one period is still a real exposure.

---

## 6. Section 34.5 — Accrual Swaps

### 6.1 Structure
Interest on one side accrues only on days when the reference rate is inside a range. In Hull's example, a fixed rate $Q$ is exchanged for compounded SOFR every quarter, and the fixed side accrues only when SOFR is **below 2%**.

| | Fixed payment for the quarter |
|---|---|
| Regular swap | $QL\,n_1/n_2$, with $n_1$ days in the quarter and $n_2$ in the year |
| Accrual swap | $QL\,n_3/n_2$, with $n_3$ days when SOFR was below 2% |

On holidays, the rate for the preceding business day normally applies (footnote 4).

### 6.2 Decomposition
The fixed-rate payer saves $QL/n_2$ on each day that SOFR is above 2%:
$$\boxed{\text{Accrual swap (pay fixed)}=\text{Regular swap (pay fixed)}+\sum_{\text{days}}\text{binary option paying }\frac{QL}{n_2}\text{ if }R_i>R_K}$$
The fixed payer is **long** the binaries and the fixed receiver is **short** them. That is why receivers get a higher fixed rate $Q$ than in a regular swap.

### 6.3 Valuing One Day
Let $R_i$ be the rate for $[t_i,t_i+\tau]$, with forward value $F_i$ and volatility $\sigma_i$.

**Step 1.** With numeraire $P(t,t_i+\tau)$ and a lognormal rate, $\Pr(R_i>R_K)=N(d_2)$, where
$$d_2=\frac{\ln(F_i/R_K)-\sigma_i^2t_i/2}{\sigma_i\sqrt{t_i}}$$
**Step 2.** The binary is not paid at $t_i+\tau$. It is paid at the next swap payment date, $s_i$. Changing the numeraire to $P(t,s_i)$ requires a small timing adjustment to $F_i$, which turns $d_2$ into $d_2^*$.

**Step 3.** The value for day $i$ is
$$\boxed{\frac{QL}{n_2}\,P(0,s_i)\,N(d_2^*)}$$
and the total is the sum over all days in the swap. In practice the timing adjustment is often ignored.

### 6.4 Worked Example *(beyond Hull)*
Five-year swap, quarterly payments, $L=\$100$ million, $Q=2.5\%$, $R_K=2\%$. All forward rates are 1.8% with a volatility of 30%, and discounting is at 1.8% (continuous).

| Item | Value (\$ million) |
|---|---:|
| Regular fixed leg (interest only) | 11.927 |
| Binary options | **3.612** |
| Accrual fixed leg | **8.315** |

The fixed side is worth about 70% of a regular fixed leg.

**How much do the details matter?**

| Change | Binary options (\$m) |
|---|---:|
| Base case | 3.612 |
| Include the timing adjustment (perfect correlation) | 3.608 |
| Volatility 20% | 3.377 |
| Volatility 50% | 3.468 |
| Skew: volatility falls 4 points per 1% rise in strike | **4.111** |

Three lessons:
1. **Hull is right about timing.** It changes the value by about 0.1%.
2. **Volatility can work either way.** For an out-of-the-money binary, volatility first raises $N(d_2)$, then lowers it as $-\sigma^2t/2$ dominates.
3. **The skew matters most.** See below.

### 6.5 The Skew Correction *(beyond Hull)*
A binary is the limit of a tight call spread, so its undiscounted value is $-\partial C/\partial K$. When implied volatility depends on the strike:
$$\boxed{\Pr(R>R_K)=N(d_2)-F\,n(d_1)\sqrt{t}\;\frac{\partial\sigma}{\partial K}}$$
where $n(\cdot)$ is the standard normal density. A downward-sloping skew ($\partial\sigma/\partial K<0$) **raises** the probability of finishing above the strike. Using the at-the-strike volatility alone misses this.

**Hedging.** Dealers replace each binary with a narrow caplet spread. This limits the very large gamma near the cutoff.

> **Low or negative rates.** The lognormal formula fails if $F_i\le0$. With a normal volatility $\sigma_N$, use $N\left(\dfrac{F_i-R_K}{\sigma_N\sqrt{t_i}}\right)$ instead.

Question 34.5 extends the analysis to a range with two boundaries.

---

## 7. Section 34.5 — Cancelable Swaps

### 7.1 The Key Identity
**Terminating a swap is the same as entering the offsetting swap.** Therefore:

| Who can cancel? | Microsoft's position |
|---|---|
| Microsoft | Regular swap **+ long** option to enter the offsetting swap |
| Goldman Sachs | Regular swap **+ short** option (Goldman may offset) |

| Swap you hold | Your right to cancel is a | You cancel when |
|---|---|---|
| Receive fixed | **Payer** swaption | Rates have risen |
| Pay fixed | **Receiver** swaption | Rates have fallen |

### 7.2 One Cancelation Date: European Swaption
Hull's example: in a 10-year swap, Microsoft receives 6% and pays floating, and can terminate after 6 years.
$$\text{Cancelable swap}=\text{10-year receive-6\% swap}+6\times4\text{ European payer swaption at }6\%$$

**With numbers** *(beyond Hull)*. Semiannual payments, a flat 5% curve (semiannual compounding), 20% swaption volatility, per \$100 of principal:

| Component | Value (\$) |
|---|---:|
| 10-year swap, receive 6% | 7.795 |
| 6 × 4 payer swaption at 6% (Black, Chapter 29) | 1.694 |
| **Cancelable swap** | **9.488** |

**A second way to see it.** Start with a 6-year swap and add the right to *extend* it by 4 years:
$$\text{6-year receive swap}+6\times4\text{ receiver swaption}=5.129+4.360=\mathbf{9.488}$$
The results agree because of swaption put–call parity: receiver minus payer equals the forward receive-fixed swap ($4.360-1.694=2.666$). **A cancelable swap and an extendable swap are the same contract.**

### 7.3 Several Cancelation Dates: Bermudan Swaption
Hull's example: a 5-year semiannual swap in which Microsoft receives 6% and pays floating. The **counterparty** can terminate on payment dates between year 2 and year 5. Microsoft is **short** a Bermudan swaption to receive 6% and pay floating, in a swap ending at year 5.

> **Fixed end date.** Each exercise date leads to a *different* remaining swap: 3 years if exercised at year 2, 1 year if exercised at year 4. This is called a *co-terminal* structure.

**With numbers** *(beyond Hull)*. Flat 6% curve (semiannual), a normal short-rate tree with volatility 1% per year and 20 steps per period, per \$100:

| Exercise at year | 2 | 2.5 | 3 | 3.5 | 4 | 4.5 | **Any (Bermudan)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Receiver swaption value | 1.399 | 1.284 | 1.109 | 0.885 | 0.621 | 0.325 | **1.615** |

- The regular swap is worth zero, so the cancelable swap is worth $-\$1.615$ to Microsoft. It should receive more than 6% to compensate.
- The Bermudan is worth more than the best single European (1.399). The difference of 0.216 is the **switch value**.
- Rolling back the cancelable swap directly, with cancelation built into the tree, also gives $-1.615$. The decomposition is an identity, not an approximation.

### 7.4 Practical Points *(beyond Hull)*
- **Callable bond issuers** are the natural users. A company issues a callable fixed-rate bond and enters a cancelable swap receiving fixed, where the *dealer* can cancel. The dealer's payment for that option lowers the company's floating cost.
- **Exercise is rarely at the money.** With several dates left, the holder waits until the swap is sufficiently valuable to give up the remaining flexibility.
- **Calibration.** Fit the model to the co-terminal European swaptions first (2 × 3, 3 × 2, 4 × 1). The Bermudan premium above them then depends on mean reversion.

---

## 8. Section 34.5 — Cancelable Compounding Swaps

### 8.1 What Happens on Termination
Each side pays its **compounded amount up to the termination date**. Nothing is forfeited.

### 8.2 The Trick: Make the Floating Side Trivial
Suppose the floating rate is risk-free and compounds at the risk-free rate. Add the principal $L$ to **both** sides at the end of the swap. The net value does not change, but the floating side is now always worth par immediately after a payment date, excluding interest already accrued. The cancelation decision then depends **only on the fixed side**.

Let $A_k$ be the fixed amount accumulated by date $k$. It is **deterministic**, so no extra state variable is needed. Hull says canceling "sets the fixed side equal to par"; with accrued interest written out:

| Action at date $k$ | Fixed side is worth |
|---|---|
| Continue | $V_k$, rolled back from $L+A_n$ at maturity |
| Cancel | $L+A_k$ |

**Algorithm:**
1. Build an interest rate tree (Chapter 32).
2. Set the value at maturity to $L+A_n$.
3. Roll back. At each cancelation date:
   - **receiving fixed:** $V\leftarrow\max(V,\ L+A_k)$
   - **paying fixed:** $V\leftarrow\min(V,\ L+A_k)$
4. The value to the fixed receiver is $V_0-L$; to the fixed payer it is $L-V_0$.

### 8.3 Handling Spreads

| Floating side | Method |
|---|---|
| Risk-free, compounded at risk-free | Section 8.2, exact |
| Risk-free **+ spread**, compounded at risk-free | **Subtract the spread cash flows from the fixed side**, then as above |
| Compounded at risk-free **+ spread** | Hull's approximation, below |

**Hull's approximation.** At each cancelation date:
1. Value the floating side assuming forward rates are realized.
2. Value it again assuming the rate is risk-free and compounds at the risk-free rate.
3. Step 1 minus step 2 is the **value of spreads**.
4. Subtract the value of spreads from the fixed side when deciding whether to cancel.

Footnote 5 notes the flaw: it assumes that the exercise decision is not affected by future payments compounding at a rate different from the floating rate.

### 8.4 Worked Example *(beyond Hull)*
Take Question 34.3's terms but with a **5-year** life. Fixed is 3% compounded at 3.3%, semiannually, on \$100 million. The curve is flat at 3% and the short-rate volatility is 1%. Cancelation is allowed on payment dates from year 1 to year 4.5. "Floating with spreads" means risk-free + 10 bp, compounded at risk-free + 20 bp.

| Value (\$ million) | Floating at risk-free | Floating with spreads |
|---|---:|---:|
| Receive fixed, no cancelation | 0.095 | −0.432 |
| Receive fixed, **you** can cancel | 2.307 | 1.974 |
| Pay fixed, no cancelation | −0.095 | 0.432 |
| Pay fixed, **you** can cancel | 2.192 | 2.512 |

*In the second column the accrued and final spread amounts are both computed at forward rates and netted against the fixed side.* Notice that the option is worth more than \$2 million in every case, far more than the swap itself.

---

## 9. Section 34.6 — Other Swaps

### 9.1 Index Amortizing Rate Swaps
Also called **indexed principal swaps**, these were very popular in the U.S. in the mid-1990s. The principal falls by an amount that depends on interest rates: **the lower the rate, the faster the reduction**.

**Purpose:** the fixed side imitates an agency mortgage-backed security. When rates fall, homeowners refinance and mortgage principal is repaid early.

**The fixed receiver is short options:**

| Rates | Principal | Effect on the fixed receiver |
|---|---|---|
| Fall | Shrinks quickly | The gain is cut short |
| Rise | Stays high | The loss continues in full |

**With numbers** *(beyond Hull)*. Receive 5% quarterly for 5 years on \$100 initial principal. After a 2-year lockout, the principal falls each quarter by 50%, 25%, 10%, 3% or 0% when the 3-month rate is 200 bp below, 100 bp below, at, 100 bp above or 200 bp above 5% (interpolated). Normal volatility is 1% per year:

| Flat curve | Ordinary swap | Index amortizing swap | Average life (years) |
|---:|---:|---:|---:|
| 3% | 9.25 | 4.23 | 2.61 |
| 4% | 4.51 | 1.66 | 3.01 |
| 5% | 0.00 | **−1.31** | 3.55 |
| 6% | −4.29 | −4.73 | 4.10 |
| 7% | −8.38 | −8.45 | 4.53 |

This is **negative convexity**: limited gains and nearly full losses. The receiver should earn a fixed rate of about 5.41% rather than 5% for selling these options. Because the principal depends on the *path* of rates, Monte Carlo simulation is the natural method.

### 9.2 Commodity Swaps
A company that uses 100,000 barrels of oil a year agrees to pay \$5 million a year for 10 years and to receive $100{,}000S$. Its oil cost is **locked in at \$50 per barrel**. A producer could take the opposite side.

A commodity swap is a strip of forwards at one fixed price. The recipe applies with forward *prices* $F_i$:
$$V_{\text{consumer}}=\sum_iq_i(F_i-K)P(0,T_i),\qquad\boxed{K_{\text{par}}=\frac{\sum_iq_iF_iP(0,T_i)}{\sum_iq_iP(0,T_i)}}$$

**Example** *(beyond Hull)*. Five annual forward prices of \$54, \$52, \$50, \$49 and \$48, with rates at 4%. The par price is \$50.72. A consumer paying \$50 on 100,000 barrels a year has a swap worth \$319,661. The first two settlements are expected gains and the last two expected losses, so the consumer's counterparty carries credit exposure later on. Commodity derivatives are covered in Chapter 35.

### 9.3 Business Snapshot 34.4: The P&G "5/30" Swap

| Term | Detail |
|---|---|
| Parties and date | Bankers Trust (BT) and Procter & Gamble, 2 November 1993 |
| Size and life | \$200 million, 5 years, semiannual |
| BT pays | 5.30% per annum |
| P&G pays | Average 30-day CP rate − 75 bp + **spread** |
| Spread | Zero for the first payment (2 May 1994); then as below for the other nine |

$$\boxed{\text{Spread}=\max\left[0,\ \frac{98.5\left(\dfrac{\text{5-year CMT\%}}{5.78\%}\right)-(\text{30-year TSY price})}{100}\right]}$$
The Treasury bond is the 6.25% issue maturing in August 2023. The result is a **decimal interest rate**, not basis points. If the formula gives 0.1 and the CP rate is 6%, P&G pays $6\%-0.75\%+10\%=15.25\%$.

**What P&G hoped for:** a spread of zero, and so funding at CP minus 75 bp in place of 5.30% fixed.

**What P&G had really done** *(analysis beyond Hull)*. It had **sold a leveraged put option on Treasury prices** in return for 75 bp a year (\$1.5 million). Both terms move against it when rates rise: the CMT term rises, and the bond price falls.

| Flat yield | Bond price (30 years) | Spread |
|---:|---:|---:|
| 5.0% | 119.32 | 0 |
| 6.0% | 103.46 | 0 |
| **6.04%** | 102.91 | **Breakeven** |
| 6.5% | 96.72 | 14.05% |
| 7.0% | 90.65 | 28.64% |
| 7.5% | 85.16 | 42.65% |
| 8.0% | 80.20 | 56.13% |

**The leverage.** Near 7%, each 1 bp rise in yields adds
$$\underbrace{17.0}_{98.5/5.78}+\underbrace{11.5}_{\text{bond price term}}\approx\mathbf{28.6\text{ bp}}$$
to the rate P&G pays. On \$200 million over nine payments, that is worth about \$2.2 million per basis point, compared with \$83,000 for an ordinary 5-year swap of the same size. The swap behaved like a position of more than **\$5 billion**.

**What happened.** Interest rates rose sharply in early 1994. According to outside sources, the spread was [fixed on 4 May 1994 for the rest of the swap's life](https://www.coursesidekick.com/economics/463065), P&G [sued](https://www.americanbanker.com/news/bt-is-sued-for-130m-by-p-amp-g-in-swaps-deal), and in the settlement of two disputed swaps it [reportedly agreed to pay \$35 million of the \$195 million owed](https://www.americanbanker.com/news/p-amp-g-settlement-a-huge-victory-for-derivatives).

> **Lessons.** (1) A below-market funding rate means you have sold something. (2) Check the *units* and the *multiplier*, not only the notional. (3) Run a scenario table like the one above *before* signing. (4) If you cannot value a deal yourself, get independent quotes.

### 9.4 Swaps Covered Elsewhere

| Swap | Chapter |
|---|---|
| Asset swaps | 24 |
| Total return swaps, credit default swaps | 25 |
| Volatility and variance swaps | 26 |
| Energy and commodity derivatives | 35 |

---

## 9A. Advanced Quantitative Extensions *(beyond Hull)*

### 9A.1 Two-Period Compounding Covariance Expansion (Technical Note 18)
For a floating leg compounding an additive-spread or non-OIS rate over two subperiods $[T_0, T_1]$ and $[T_1, T_2]$ with $\tau_1 = \tau_2 = \tau$:
$$(1 + (R_1 + s)\tau)(1 + (R_2 + s)\tau) - 1 = (R_1 + R_2 + 2s)\tau + \tau^2 (R_1 + s)(R_2 + s)$$
Taking $\mathbb{E}^{T_2}[\cdot]$, the cross-term satisfies $\mathbb{E}^{T_2}[R_1 R_2] = \mathbb{E}^{T_2}[R_1]\,\mathbb{E}^{T_2}[R_2] + \operatorname{Cov}^{T_2}(R_1, R_2)$. Only when $s = 0$ (or a purely multiplicative scale) and $R_j$ is the **risk-free OIS/SOFR rate** matching the discount curve does the exact telescoping identity $\mathbb{E}^{T_n}[\prod_j(1+R_j\tau)] = P(0,T_0)/P(0,T_n)$ absorb $\operatorname{Cov}(R_1, R_2)$ cleanly; with an additive spread $s \neq 0$, an extra $s\tau^2(R_1 + R_2)$ term remains slightly sensitive to forward-rate covariance (Technical Note 18).

### 9A.2 Equity Swap Replication with Repo & Stochastic Dividends (Technical Note 19)
Let an equity index with spot $E_t$ earn continuous dividend yield $q$ (or financing/repo borrow spread $b_{\text{repo}}$). Under the risk-neutral measure $\mathbb{Q}$, the total-return index $\tilde{E}_t = E_t e^{q t}$ satisfies $\mathbb{E}_0^{\mathbb{Q}}[e^{-\int_0^{T} r_u du} \tilde{E}_T / \tilde{E}_0] = 1$. Hence at any reset $t_i$, exchanging $\frac{\tilde{E}_{t_{i+1}}}{\tilde{E}_{t_i}} - 1$ for risk-free SOFR compounded over $[t_i, t_{i+1}]$ replicates buying $\$1$ of stock funded at SOFR—**zero value regardless of $\sigma_E$**. Between reset dates $t \in (t_i, t_{i+1})$ for a forward-looking floating leg whose next principal-plus-interest amount $L(1+a)$ is already fixed, the value to the equity receiver is $L\big[\frac{\tilde{E}_t}{\tilde{E}_{t_i}} - (1+a)P(t, t_{i+1})\big]$ (and when future dividends or equity repo/borrow spreads are *stochastic*, dividend-swap and repo-basis sensitivities introduce residual pricing risk beyond spot-replication).

### 9A.3 Bilateral vs. Cleared Valuation of Exotic Swaps (XVA & Collateral Optionality)
Unlike vanilla OIS swaps cleared at LCH/CME with daily variation margin, nonstandard swaps (long-dated amortizing, CMS, diff, and cancelable swaps) frequently sit in **bilateral CSA netting sets** with corporate or sovereign end users:
1. **CVA & Wrong-Way Risk (WWR):** In an amortizing cross-currency or diff swap where cash flows peak late (or a corporate receiver swap where rates fall alongside corporate distress), exposure correlates with counterparty default hazard, inflating CVA sharply beyond naive independent-exposure estimates.
2. **FVA & CSA Collateral Optionality (ColVA):** Uncollateralized exotic swaps (such as P&G's 5/30 or corporate range accruals) hedged via collateralized interdealer trades generate large funding valuation adjustments (FVA). Under multi-currency CSAs, the collateral poster holds a **cheapest-to-deliver (CTD) collateral switching option**, shifting the effective discount curve continuously to the highest-yielding eligible currency/collateral rate.

---

## 10. Complete Worked Solutions to All Practice Questions (34.1–34.7)

> **Conventions.** Questions are paraphrased. Final values are unrounded calculations rounded at the end.

### Question 34.1
**Problem:** Calculate the fixed cash flows and their exact timing for the swap in Business Snapshot 34.1. Apply day counts to target dates, not actual payment dates.

**Solution:** Each cash flow is $\$100{,}000{,}000\times0.02\times\dfrac{\text{days}}{365}$. If a target date is not a business day, payment moves to the *following* business day.

| Target date | Weekday | Actual payment | Days | Cash flow (\$) |
|---|---|---|---:|---:|
| 11 Jul 2021 | Sunday | **12 Jul 2021** | 181 | 991,780.82 |
| 11 Jan 2022 | Tuesday | 11 Jan 2022 | 184 | 1,008,219.18 |
| 11 Jul 2022 | Monday | 11 Jul 2022 | 181 | 991,780.82 |
| 11 Jan 2023 | Wednesday | 11 Jan 2023 | 184 | 1,008,219.18 |
| 11 Jul 2023 | Tuesday | 11 Jul 2023 | 181 | 991,780.82 |
| 11 Jan 2024 | Thursday | 11 Jan 2024 | 184 | 1,008,219.18 |
| 11 Jul 2024 | Thursday | 11 Jul 2024 | **182** | 997,260.27 |
| 11 Jan 2025 | Saturday | **13 Jan 2025** | 184 | 1,008,219.18 |
| 11 Jul 2025 | Friday | 11 Jul 2025 | 181 | 991,780.82 |
| 11 Jan 2026 | Sunday | **12 Jan 2026** | 184 | 1,008,219.18 |

*Notes:* the 182-day period contains 29 February 2024. None of the dates is a U.S. federal holiday. Because day counts use target dates, a delayed payment does **not** change the amount.

---

### Question 34.2
**Problem:** A swap exchanges a fixed rate for twice a floating rate. Can it be valued by assuming that forward rates are realized?

**Solution:** **Yes.** Paying $2R$ on principal $L$ is the same as paying $R$ on principal $2L$. The payment is still *linear* in the rate, and
$$E(2R_i)=2E(R_i)=2F_i$$
The swap is equivalent to one with a fixed-side principal of $L$ and a floating-side principal of $2L$, like Business Snapshot 34.1.

*Where it would fail:* a payment of $R^2$, or of $\max(2R-c,0)$. These are nonlinear and need a volatility.

---

### Question 34.3
**Problem:** Value a 2-year compounding swap on \$100 million with semiannual periods. Fixed is received: 3%, compounded at 3.3%. Floating is paid: risk-free + 10 bp, compounded at risk-free + 20 bp. The risk-free curve is flat at 3% (all semiannual).

**Solution:** The forward rate is 3% for every period.

| | Fixed (receive) | Floating (pay) |
|---|---|---|
| Interest per half-year | $100\times0.03/2=1.50$ | $100\times0.031/2=1.55$ |
| Growth factor | $1+0.033/2=1.0165$ | $1+0.032/2=1.0160$ |

| After (years) | Fixed (\$m) | Floating (\$m) |
|---:|---:|---:|
| 0.5 | 1.50000 | 1.55000 |
| 1.0 | 3.02475 | 3.12480 |
| 1.5 | 4.57466 | 4.72480 |
| 2.0 | **6.15014** | **6.35039** |

$$V=\frac{6.15014-6.35039}{1.015^4}=\frac{-0.20025}{1.06136}=\mathbf{-\$0.189\text{ million}}$$
The swap is worth about $-\$188{,}700$ to the fixed receiver. Because the spread is added to the compounding rate, this is an approximation, but Section 3.3 puts the error in the final payment at about \$5.

---

### Question 34.4
**Problem:** In a 5-year swap on \$100 million, a risk-free floating rate is paid every 3 months in the usual way. In return, the risk-free rate compounded at the risk-free rate is received in one amount at the end. The curve is flat at 2% (quarterly compounding). Find the value.

**Solution:** **Zero.**

*By numbers* (\$ million), assuming forward rates are realized:
$$\text{Receive: }\frac{100(1.005^{20}-1)}{1.005^{20}}=9.494,\qquad\text{Pay: }0.5\times\frac{1-1.005^{-20}}{0.005}=9.494$$

*By argument:* add \$100 million of principal to both sides at year 5. The paying side is a risk-free floating-rate note worth \$100 million. The receiving side is \$100 million rolled over at the risk-free rate, also worth \$100 million.

The result is **exact** and does not depend on the level, shape or volatility of the curve. Compounding at the risk-free rate is fair compensation for waiting.

*It is not free of credit risk:* the payer of quarterly interest is, in effect, lending to the counterparty until year 5.

---

### Question 34.5
**Problem:** Extend the accrual swap analysis to a fixed side that accrues only when the floating rate lies between two levels.

**Solution:** Let the range be $R_{K1}<R_i<R_{K2}$. The fixed payer saves $QL/n_2$ on each day when the rate is **above $R_{K2}$ or below $R_{K1}$**. The position is a regular swap plus **two** series of binaries:

| Binary | Pays when | Value for day $i$ |
|---|---|---|
| Binary call at $R_{K2}$ | $R_i>R_{K2}$ | $\dfrac{QL}{n_2}P(0,s_i)N\left(d_2^*(R_{K2})\right)$ |
| Binary put at $R_{K1}$ | $R_i<R_{K1}$ | $\dfrac{QL}{n_2}P(0,s_i)N\left(-d_2^*(R_{K1})\right)$ |

$$\boxed{\text{Total}=\sum_i\frac{QL}{n_2}P(0,s_i)\left[N\left(d_2^*(R_{K2})\right)+N\left(-d_2^*(R_{K1})\right)\right]},\qquad d_2^*(K)=\frac{\ln(F_i^*/K)-\sigma_i^2t_i/2}{\sigma_i\sqrt{t_i}}$$
where $F_i^*$ is the forward rate after the timing adjustment. In practice each cutoff should have its **own** implied volatility.

*Illustration:* $F=1.8\%$, $\sigma=30\%$, $t=1$, range 1.5% to 2%. The probabilities are 0.308 above, 0.324 below and 0.368 inside, so on that day only about 37% of a regular day's interest is expected to accrue.

---

### Question 34.6
**Problem:** Rates are flat at 2% in the U.S. and 5% in Australia (annual compounding). In a 4-year diff swap, the Australian floating rate is received and 4% is paid, both on USD 10 million, annually. Australian forward rate volatility is 25%, the volatility of the forward exchange rate (AUD per USD) is 15%, and their correlation is 0.3. Find the value.

**Solution:** The rate is measured in AUD ($Y$) and paid in USD ($X$). AUD per USD is $Y$ per $X$, so the correlation is already quoted the right way round. The rate for year $k$ is observed at $k-1$:
$$F_k^{\text{adj}}=0.05\,e^{0.3\times0.25\times0.15\times(k-1)}=0.05\,e^{0.01125(k-1)}$$

| Payment year | Adjusted rate | Net cash flow (\$) | PV at 2% (\$) |
|---:|---:|---:|---:|
| 1 | 5.0000% | 100,000 | 98,039 |
| 2 | 5.0566% | 105,657 | 101,554 |
| 3 | 5.1138% | 111,378 | 104,954 |
| 4 | 5.1716% | 117,163 | 108,240 |
| **Total** | | | **412,787** |

$$V=\mathbf{\$0.413\text{ million}}$$

*Checks:* without the quanto adjustment the value would be \$380,773. With correlation $-0.3$ it would be \$349,584. The Australian zero curve is used only to find forward rates; **discounting uses U.S. rates**.

---

### Question 34.7
**Problem:** Estimate the rate paid by P&G on the 5/30 swap if (a) the CP rate is 6.5% and the Treasury curve is flat at 6%; (b) the CP rate is 7.5% and the Treasury curve is flat at 7% (semiannual compounding).

**Solution:** Treat the 6.25% bond as having 30 years left (60 coupons of 3.125).

| | (a) 6% curve | (b) 7% curve |
|---|---:|---:|
| 30-year bond price | $3.125\times27.6756+100\times0.16973=103.46$ | $3.125\times24.9447+100\times0.12693=90.65$ |
| $98.5\times\text{CMT}/5.78$ | $102.25$ | $119.29$ |
| Difference / 100 | $-0.0121$ | $0.2864$ |
| **Spread** | **0** | **28.64%** |
| CP − 75 bp | 5.75% | 6.75% |
| **Rate paid** | **5.75%** | **35.39%** |

A 1% rise in rates takes P&G's cost from 5.75% to **35.39%**. On \$200 million that is an extra \$59 million a year.

---

### Answer Key at a Glance

| Question | Answer |
|---|---|
| 34.1 | Ten payments: \$991,781 (181 days), \$997,260 (182), \$1,008,219 (184); three move to a Monday |
| 34.2 | Yes; same as doubling the floating principal |
| 34.3 | $-\$0.189$ million |
| 34.4 | Zero, exactly |
| 34.5 | Add a binary call at the upper level and a binary put at the lower level |
| 34.6 | \$0.413 million |
| 34.7 | (a) 5.75%; (b) 35.39% |

---

## 11. Python Toolkit

The block is self-contained (NumPy and SciPy). Running it re-checks the examples, the numerical answers and the main extension results.

```python
import numpy as np
from datetime import date, timedelta
from math import exp, log, sqrt
from scipy.stats import norm
from scipy.optimize import brentq
N = norm.cdf

# ---------- deterministic swaps ----------
def roll(d):                                             # following business day (weekends only)
    while d.weekday() > 4: d += timedelta(1)
    return d

def compounding_leg(L, rate, comp, tau, n):
    """Final payment when interest at `rate` is compounded at `comp` (both per year)."""
    a = 0.0
    for _ in range(n): a = a * (1 + comp * tau) + L * rate * tau
    return a

def par_rate(F, L, tau=1.0):
    """Par fixed rate for forward rates F and a principal schedule L."""
    F, L = np.array(F), np.array(L); P = np.cumprod(1 / (1 + F * tau))
    return (F * L * P).sum() / (L * P).sum()

# ---------- adjusted forward rates ----------
def cms_adjusted(y, n, vy, T, F, tau, vF, rho):
    """n-year annual swap rate observed at T, paid at T+tau: (30.1) plus (30.3)."""
    i = np.arange(1, n + 1); c = np.full(n, y); c[-1] += 1
    G1 = (-i * c * (1 + y) ** (-i - 1.0)).sum(); G2 = (i * (i + 1) * c * (1 + y) ** (-i - 2.0)).sum()
    conv = -0.5 * y**2 * vy**2 * T * G2 / G1
    tim = -y * tau * F * rho * vy * vF * T / (1 + F * tau)
    return conv, tim

def diff_swap(L, Ff, K, rd, vF, vS, rho, n):
    t = np.arange(1, n + 1)                              # rate for year t is observed at t-1
    adj = Ff * np.exp(rho * vF * vS * (t - 1))
    return adj, L * ((adj - K) / (1 + rd) ** t).sum()

# ---------- accrual swaps ----------
def binary(F, K, vol, t, slope=0.0):
    """P(R > K) under lognormal; slope = d(vol)/dK corrects for a skew."""
    d2 = (log(F / K) - vol**2 * t / 2) / (vol * sqrt(t)); d1 = d2 + vol * sqrt(t)
    return N(d2) - F * norm.pdf(d1) * sqrt(t) * slope

def accrual_option(L, Q, F, K, vol, r, years, m=4, slope=0.0, timing=False):
    """Sum of the daily binaries; each is paid at the end of its own period."""
    tot = 0.0
    for i in range(1, 365 * years + 1):
        t = i / 365; s = np.ceil(t * m - 1e-9) / m
        f = F * exp(-vol**2 * F * max(s - t - 1 / 365, 0) * t) if timing else F
        tot += Q * L / 365 * exp(-r * s) * binary(f, K, vol, t, slope)
    return tot

# ---------- Black swaption and a fitted normal short-rate lattice ----------
def swaption(F, K, vol, T, annuity, w=1):
    d1 = (log(F / K) + vol**2 * T / 2) / (vol * sqrt(T)); d2 = d1 - vol * sqrt(T)
    return w * annuity * (F * N(w * d1) - K * N(w * d2))

class Lattice:
    """Binomial Ho-Lee tree fitted to a flat curve (continuous rate rc)."""
    def __init__(s, rc, sig, T, steps):
        s.n, s.dt = steps, T / steps; s.x = sig * sqrt(s.dt); s.a = []; q = np.ones(1)
        for i in range(steps):
            j = 2 * np.arange(i + 1) - i
            a = log((q * np.exp(-j * s.x * s.dt)).sum() / exp(-rc * s.dt * (i + 1))) / s.dt
            s.a.append(a); d = q * np.exp(-(a + j * s.x) * s.dt) / 2
            q = np.append(d, 0) + np.append(0, d)
    def rate(s, i): return s.a[i] + (2 * np.arange(i + 1) - i) * s.x
    def back(s, V, i): return np.exp(-s.rate(i) * s.dt) * (V[1:] + V[:-1]) / 2

def fixed_side(lat, sub, coupon, final, cancel=None, best=None):
    """Value of the fixed side incl. principal 1.  coupon: paid each period.
    cancel[k]: amount that replaces the fixed side if cancelled at date k; best: max or min."""
    K = lat.n // sub; V = np.full(lat.n + 1, final + coupon)
    for i in range(lat.n - 1, -1, -1):
        V = lat.back(V, i)
        if i % sub == 0 and i:
            k = i // sub
            if cancel and k in cancel: V = best(V, cancel[k])
            V = V + coupon
    return V[0]

def bermudan_receiver(lat, sub, c, dates):
    """Option to enter at any k in dates a swap receiving coupon c until the end."""
    B = np.full(lat.n + 1, 1 + c); O = np.zeros(lat.n + 1)
    for i in range(lat.n - 1, -1, -1):
        B = lat.back(B, i); O = lat.back(O, i)
        if i % sub == 0 and i:
            if i // sub in dates: O = np.maximum(O, B - 1)
            B = B + c
    return O[0]

# ---------- P&G / Bankers Trust ----------
def pg_spread(cmt, y30, n=60):
    price = 3.125 * (1 - (1 + y30 / 2) ** -n) / (y30 / 2) + 100 * (1 + y30 / 2) ** -n
    return max(0.0, (98.5 * cmt / 0.0578 - price) / 100), price

# ---------- index amortizing swap ----------
def index_amortizing(rate0, c, base=.05, sig=.01, years=5, lock=8, paths=200_000, amort=True, seed=1):
    """Receive fixed c, pay floating, quarterly. After `lock` quarters the principal falls by a
    fraction that depends on (3-month rate - base). Returns (value per 100, average life)."""
    n = 4 * years; lat = Lattice(4 * log(1 + rate0 / 4), sig, years, n)
    up = np.random.default_rng(seed).integers(0, 2, (paths, n)); up = np.vstack([up, 1 - up])
    L = np.ones(2 * paths); D = np.ones(2 * paths); j = np.zeros(2 * paths); pv = 0.0; life = 0.0
    for k in range(n):
        g = np.exp((lat.a[k] + j * lat.x) * .25)         # growth of 1 over the quarter
        if amort and k >= lock:
            L = L * (1 - np.interp((g - 1) * 4 - base, [-.02, -.01, 0, .01, .02], [.5, .25, .10, .03, 0]))
        D = D / g; pv = pv + L * D * (c / 4 - (g - 1)); life += L.mean() / 4
        j = j + 2 * up[:, k] - 1
    return 100 * pv.mean(), life, 100 * pv.std() / sqrt(2 * paths)

if __name__ == "__main__":
    def check(name, x, target, tol):
        assert abs(x - target) <= tol, (name, x, target)
        print(f"{name:<40}{x:>13.4f}")

    # Sections 2 to 5
    F = [.02, .025, .03, .035, .04]
    check("2.3 amortizing par rate (%)", 100 * par_rate(F, [100, 80, 60, 40, 20]), 2.643, .0005)
    check("2.3 step-up par rate (%)", 100 * par_rate(F, [20, 40, 60, 80, 100]), 3.307, .0005)
    v = (compounding_leg(100, .05, .048, 1, 3) - compounding_leg(100, .04, .039, 1, 3)) / 1.04**3
    check("Example 34.1", v, 2.895, .001)
    adj = [.04 + sum(cms_adjusted(.04, 10, .2, T, .04, 1, .2, .7)) for T in range(5)]
    P = 1.04 ** -np.arange(1.0, 6)
    check("4.5 CMS fair rate (%)", 100 * (adj @ P) / P.sum(), 4.053, .0005)
    check("5.3 equity swap", 100 * (4100 / 4000 - (1 + .04 * 61 / 360)), 1.822, .0005)

    # Section 6
    base = accrual_option(100, .025, .018, .02, .3, .018, 5)
    check("6.4 accrual binaries", base, 3.612, .0005)
    check("6.4 with timing adjustment",
          accrual_option(100, .025, .018, .02, .3, .018, 5, timing=True), 3.608, .0005)
    check("6.4 with skew", accrual_option(100, .025, .018, .02, .3, .018, 5, slope=-4), 4.111, .0005)

    # Section 7
    A = lambda a, b: sum(.5 / 1.025**k for k in range(a, b + 1))
    pay, rec = (100 * swaption(.05, .06, .2, 6, A(13, 20), w) for w in (1, -1))
    check("7.2 swap + payer swaption", A(1, 20) + pay, 9.488, .0006)
    check("7.2 extendable form", A(1, 12) + rec, 9.488, .0006)
    lat = Lattice(2 * log(1.03), .01, 5, 200); dates = range(4, 10)
    check("7.3 Bermudan receiver", 100 * bermudan_receiver(lat, 20, .03, dates), 1.615, .0005)
    check("7.3 cancelable swap, direct",
          100 * (1 - fixed_side(lat, 20, .03, 1, {k: 1 for k in dates}, np.minimum)), 1.615, .0005)

    # Section 8: fixed 3% compounding at 3.3%, 5 years; net of spreads if asked
    lat = Lattice(2 * log(1.015), .01, 5, 200)
    leg = lambda c, rc, k: compounding_leg(1, c, rc, .5, k)
    for spreads, targets in ((0, (.095, 2.307, 2.192)), (1, (-.432, 1.974, 2.512))):
        net = lambda k: 1 + leg(.03, .033, k) - spreads * (leg(.031, .032, k) - leg(.03, .03, k))
        cancel = {k: net(k) for k in range(2, 10)}
        val = lambda *a: 100 * (fixed_side(lat, 20, 0, net(10), *a) - 1)
        check(f"8.4 no cancelation, spreads={spreads}", val(), targets[0], .0006)
        check("8.4 receive fixed, can cancel", val(cancel, np.maximum), targets[1], .0006)
        check("8.4 pay fixed, can cancel", -val(cancel, np.minimum), targets[2], .0006)

    # Section 9
    check("9.1 index amortizing swap at 5%", index_amortizing(.05, .05)[0], -1.31, .02)
    f = np.array([54, 52, 50, 49, 48.0])
    check("9.2 commodity par price", (f @ P) / P.sum(), 50.72, .005)
    be = brentq(lambda y: 98.5 * y / .0578 - pg_spread(y, y)[1], .05, .07)
    check("9.3 breakeven yield (%)", 100 * be, 6.04, .005)

    # Practice questions
    d = [date(y, m, 11) for y in range(2021, 2027) for m in (1, 7)][:11]
    for a, b in zip(d, d[1:]):
        print("  Q34.1", roll(b), (b - a).days, round(1e8 * .02 * (b - a).days / 365, 2))
    v = (compounding_leg(100, .03, .033, .5, 4) - compounding_leg(100, .031, .032, .5, 4)) / 1.015**4
    check("Q34.3", v, -.1887, .00005)
    q = 1.005**20
    check("Q34.4", 100 * (q - 1) / q - .5 * (1 - 1 / q) / .005, 0, 1e-10)
    up, low = binary(.018, .02, .3, 1), 1 - binary(.018, .015, .3, 1)
    check("Q34.5 probability inside the range", 1 - up - low, .368, .0005)
    check("Q34.6", diff_swap(10, .05, .04, .02, .25, .15, .3, 4)[1], .4128, .00005)
    check("Q34.7a (%)", 5.75 + 100 * pg_spread(.06, .06)[0], 5.75, 1e-9)
    check("Q34.7b (%)", 6.75 + 100 * pg_spread(.07, .07)[0], 35.39, .006)
    print("All checks passed.")
```

---

## 12. Formula Sheet, Pitfalls & Mastery Checklist

### 12.1 Formula Sheet

| Topic | Formula |
|---|---|
| Natural floating payment | $P(0,T_{i+1})F_iL\tau$ |
| Par rate, any principal schedule | $K=\sum L_i\tau_iP_iF_i\big/\sum L_i\tau_iP_i$ |
| Compounded amount | $A_n=Lc\tau\,\dfrac{(1+r_c\tau)^n-1}{r_c\tau}$ |
| Exact compounding | $E_{T_n}\left[\prod(1+R_j\tau)\right]=P(0,T_i)/P(0,T_n)$ |
| CMS adjusted rate | $y-\frac12y^2\sigma_y^2T\dfrac{G''}{G'}-\dfrac{y\tau F\rho\sigma_y\sigma_FT}{1+F\tau}$ |
| Diff swap adjusted rate | $F_ie^{\rho\sigma_F\sigma_Wt_i}$, $W$ in rate currency per payment currency |
| Equity swap between dates | $L\left[E/E_0-(1+a)\right]$ to the equity receiver |
| Accrual binary, one day | $\dfrac{QL}{n_2}P(0,s_i)N(d_2^*)$ |
| Skew-corrected probability | $N(d_2)-Fn(d_1)\sqrt t\,\partial\sigma/\partial K$ |
| Cancelable, receive fixed | Receive-fixed swap + payer swaption |
| Cancelable compounding, node test | Compare $V_k$ with $L+A_k$ |
| Commodity swap par price | $\sum q_iF_iP_i\big/\sum q_iP_i$ |

### 12.2 Common Pitfalls
1. **Confusing the interest rate with the compounding rate** in a compounding swap.
2. **Discounting at the reference rate.** Project with its forwards, but discount at OIS.
3. **Thinking that a multiple of a floating rate needs an adjustment.** Linearity is preserved.
4. **Using the payment time instead of the observation time** in the diff swap exponent.
5. **Discounting a diff swap in the currency of the rate.** Use the payment currency.
6. **Using index volatility or forecasts to value an equity swap.** Neither matters.
7. **Leaving out the $-LP$ on the equity leg** between payment dates.
8. **Choosing the wrong swaption.** A receive-fixed swap you can cancel contains a *payer* swaption.
9. **Treating a Bermudan as the best European.** It is worth more than that.
10. **Ignoring the skew** when valuing accrual swaps.
11. **Reading the 5/30 spread in basis points.** It is a decimal: 0.1 means 10%.
12. **Judging risk by notional.** P&G's \$200 million behaved like more than \$5 billion.

### 12.3 Mastery Checklist
Before moving to **Chapter 35 (Energy and Commodity Derivatives)**, make sure you can do each of these without notes:

- [ ] State the three conditions under which "assume forward rates are realized" is exact.
- [ ] Sort ten swap types into forwards, adjusted forwards and options.
- [ ] Explain why an amortizing swap has a lower par rate than a bullet swap when the curve slopes upward.
- [ ] Reproduce Example 34.1.
- [ ] Prove that compounding at the risk-free rate is exact, and explain why an additive spread breaks the proof.
- [ ] Name the adjustment needed for a CMS and for a diff swap, with the correct sign and quotation of the exchange rate.
- [ ] Show by replication that an equity swap is worth zero after each payment, then value it between dates.
- [ ] Decompose an accrual swap into a regular swap and daily binaries, for one cutoff and for two.
- [ ] Show that a cancelable swap and an extendable swap are the same contract.
- [ ] Describe the roll-back procedure for a cancelable compounding swap.
- [ ] Explain why the fixed receiver in an index amortizing swap has negative convexity.
- [ ] Compute the 5/30 spread for any flat yield curve and explain the leverage in it.
