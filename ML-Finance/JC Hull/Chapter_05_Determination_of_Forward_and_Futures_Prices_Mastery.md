# Chapter 5: Determination of Forward and Futures Prices — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 5 (pp. 124–151)

> **Chapter Thesis:** For an **investment asset**, the forward price is pinned down *exactly* by no-arbitrage: it equals the spot price grossed up by the **cost of carry** (financing + storage − income). Owning the asset today and owning it via a forward at $T$ are economically identical, so their costs must match: $F_0 = S_0 e^{cT}$. For a **consumption asset**, holders will not sell inventory to exploit an under-priced forward, so arbitrage only gives an **upper bound**; the gap is measured by the **convenience yield** $y$: $F_0 = S_0 e^{(c-y)T}$. Forward and futures prices are equal when interest rates are deterministic and differ (slightly) when rates are stochastic and correlated with the underlying. Finally, the futures price is generally **not** the expected future spot price—the difference reflects the **systematic risk** of the underlying.

---

## Table of Contents

1. [Big-Picture Foundations: The Replication Logic of Forward Pricing](#1-big-picture-foundations-the-replication-logic-of-forward-pricing)
2. [Section 5.1 — Investment Assets vs. Consumption Assets](#2-section-51--investment-assets-vs-consumption-assets)
3. [Section 5.2 — Short Selling](#3-section-52--short-selling)
4. [Section 5.3 — Assumptions and Notation](#4-section-53--assumptions-and-notation)
5. [Section 5.4 — Forward Price for an Investment Asset (No Income)](#5-section-54--forward-price-for-an-investment-asset-no-income)
6. [Section 5.5 — Known Income](#6-section-55--known-income)
7. [Section 5.6 — Known Yield](#7-section-56--known-yield)
8. [Section 5.7 — Valuing Forward Contracts](#8-section-57--valuing-forward-contracts)
9. [Section 5.8 — Are Forward Prices and Futures Prices Equal?](#9-section-58--are-forward-prices-and-futures-prices-equal)
10. [Section 5.9 — Futures Prices of Stock Indices](#10-section-59--futures-prices-of-stock-indices)
11. [Section 5.10 — Forward and Futures Contracts on Currencies](#11-section-510--forward-and-futures-contracts-on-currencies)
12. [Section 5.11 — Futures on Commodities](#12-section-511--futures-on-commodities)
13. [Section 5.12 — The Cost of Carry](#13-section-512--the-cost-of-carry)
14. [Section 5.13 — Delivery Options](#14-section-513--delivery-options)
15. [Section 5.14 — Futures Prices and Expected Future Spot Prices](#15-section-514--futures-prices-and-expected-future-spot-prices)
16. [Chapter Summary & Master Formula Sheet (Table 5.6)](#16-chapter-summary--master-formula-sheet-table-56)
17. [Advanced Quantitative & Practitioner Extensions](#17-advanced-quantitative--practitioner-extensions)
18. [Complete Worked Solutions to All Practice Questions (5.1–5.27)](#18-complete-worked-solutions-to-all-practice-questions-51527)
19. [Mastery Checklist & Self-Test Synthesis](#19-mastery-checklist--self-test-synthesis)

---

## 1. Big-Picture Foundations: The Replication Logic of Forward Pricing

### 1.1 Why Start with Forwards, Not Futures?
- A **forward** has a single cash flow at $T$: $S_T - K$ (long). No daily settlement.
- A **futures** contract is marked to market daily; its cash flows are a *path-dependent stream* whose reinvestment depends on interest rates prevailing along the way.
- Forwards are therefore easier to price. Fortunately, **forward and futures prices with the same delivery date are usually very close** (exactly equal if rates are deterministic, §5.8), so results for forwards are carried over to futures.

### 1.2 The One Idea That Drives the Whole Chapter
There are two ways to *own one unit of the asset at time $T$*:

| Route | Cost today | Extra cash flows during $[0,T]$ | Position at $T$ |
|---|---|---|---|
| **A. Buy spot & carry** | $S_0$ | Receive income (dividends, coupons, lease), pay storage | 1 unit of asset |
| **B. Long forward + invest $F_0e^{-rT}$** | $F_0 e^{-rT}$ | None | 1 unit of asset (pay $F_0$ from the bond) |

If both routes deliver the same thing at $T$, they must cost the same in present-value terms:
$$\underbrace{S_0 - \text{PV(income)} + \text{PV(storage)}}_{\text{Route A, net}} = \underbrace{F_0 e^{-rT}}_{\text{Route B}}$$
Every formula in Sections 5.4–5.12 is a special case of this identity. The **expected future spot price $E(S_T)$ never appears**—forward pricing is preference-free (risk attitudes are irrelevant) because the payoff is *replicated*, not *forecast*.

### 1.3 The Two Arbitrages
| Mispricing | Name | Trade | Who can do it |
|---|---|---|---|
| $F_0$ **too high** | **Cash-and-carry** | Borrow, buy spot, carry the asset, short forward | Anyone who can borrow and store (works for *all* assets, including consumption assets) |
| $F_0$ **too low** | **Reverse cash-and-carry** | Short (or sell owned) spot, lend proceeds, long forward | Requires shorting **or** holders who own the asset *purely for investment* — fails for consumption assets |

The asymmetry in the right-hand column is the entire reason consumption commodities only get an **inequality** (§5.11).

---

## 2. Section 5.1 — Investment Assets vs. Consumption Assets

### 2.1 Definitions
- **Investment asset:** An asset held *solely for investment* by **at least some** traders. It need not be held *exclusively* for investment.
  - Examples: stocks, bonds, **gold**, **silver** (silver has major industrial uses, yet enough holders own it purely as an investment).
- **Consumption asset:** An asset held *primarily for consumption* (as an input to production or to be used up), not normally held for investment.
  - Examples: copper, crude oil, corn, pork bellies, natural gas, soybeans.

### 2.2 Why the Distinction Matters
- For investment assets, arbitrage arguments determine $F_0$ **exactly** from $S_0$, $r$, income, and storage.
- For consumption assets, arbitrage gives only an **upper bound** on $F_0$.

> **Key test:** The classification is not about the *physical* nature of the asset but about the *behavior of marginal holders*. The question is: *"If the forward were cheap, is there a population of holders who would happily sell spot and buy forward because they only care about the financial exposure?"* If yes → investment asset (equality). If no → consumption asset (inequality).

---

## 3. Section 5.2 — Short Selling

### 3.1 Mechanics
**Shorting** = selling an asset you do not own.
1. Investor instructs broker to short 500 shares of company X.
2. Broker **borrows** the shares from another client (or a securities lender such as a custodian or pension fund) and **sells** them in the market.
3. Later, the investor **closes out** by buying 500 shares and returning them to the lender.
4. Profit if price falls; loss if price rises (loss potentially **unlimited**).

**Recall risk (forced buy-in):** If the lender wants its shares back and the broker cannot borrow replacement shares elsewhere, the investor is **forced to close out**—even at a bad time. When many shorts are forced to buy simultaneously into a rising price, the result is a **short squeeze** (famous cases: Volkswagen, October 2008; GameStop, January 2021).

**Borrowing fee:** Usually a fee is charged for lending the shares. For "general collateral" stocks it is small; for hard-to-borrow ("special") stocks it can be very large.

### 3.2 Income Payments by the Short Seller
The short seller must pay the lender any income (dividends, coupons) that the lender would have received. The broker passes this to the lending client. Economically, the lender must be made whole—it is as if the lender never parted with the security.

### 3.3 Worked Example (Table 5.1)
Short 500 shares in April at \$120; \$1 dividend in May; close out in July at \$100.

| Date | Purchase of shares | Short sale of shares |
|---|---|---|
| **April** | Buy 500 @ \$120: $-\$60{,}000$ | Borrow & sell 500 @ \$120: $+\$60{,}000$ |
| **May** | Receive dividend: $+\$500$ | Pay dividend: $-\$500$ |
| **July** | Sell 500 @ \$100: $+\$50{,}000$ | Buy 500 @ \$100, return shares: $-\$50{,}000$ |
| **Net** | $-\$9{,}500$ | $+\$9{,}500$ |

$$60{,}000 - 500 - 50{,}000 = \$9{,}500$$
**The short-sale cash flows are the exact mirror image of a long purchase** (ignoring borrowing fees).

### 3.4 Margin and Collateral
- The investor maintains a **margin account** (cash or marketable securities) with the broker to guarantee performance if the price rises. Initial margin plus maintenance/variation margin calls, as with futures (Ch. 2).
- **The margin account is not a cost:** interest is usually paid on margin balances, and if the rate offered is unacceptable, Treasury bills can be posted instead.
- The **short-sale proceeds belong to the investor** and normally form part of the initial margin.

### 3.5 Securities Lending, Repo, Rebates & Specialness (Practitioner Detail)
- In institutional practice, the short seller (via its prime broker) posts **cash collateral** (typically 102% of value for domestic equities, 105% cross-border) with the lender.
- The lender reinvests the cash and pays the borrower a **rebate rate** $r_{\text{rebate}}$. The borrowing fee is implicit:
  $$\text{lending fee} \approx r_{\text{cash}} - r_{\text{rebate}}$$
  For a hard-to-borrow stock the rebate can be **negative** (the short pays to post cash).
- In bond markets the equivalent is the **reverse repo**: the short seller borrows the bond against cash, earning the **repo rate**. A bond in high demand trades **"special"**—its repo rate falls well below the general collateral (GC) rate. The **specialness** $= r_{\text{GC}} - r_{\text{repo,special}}$ is the cost of shorting it.
- Implication for this chapter: the "interest the short earns on the proceeds" is **not** the full risk-free rate $r$ but $r - \ell$, where $\ell$ is the lending fee/specialness. This widens the no-arbitrage band (see §17.3).

### 3.6 Regulation of Short Selling
| Date | Rule |
|---|---|
| **1938** | SEC **uptick rule**: shorting allowed only on an uptick (most recent price move was up). |
| **July 2007** | Uptick rule abolished. |
| **Feb 2010** | **"Alternative uptick" rule** (Rule 201): if a stock falls **> 10% in one day**, for that day and the next it may be shorted only at a price **above the best current bid**. |
| **2008** | Temporary short-selling bans in many countries (believed to contribute to volatility). |

### 3.7 Why Short Selling Is *Not* Essential to the Theory
Hull stresses (p. 129) that we do **not** need to be able to short to derive $F_0 = S_0 e^{rT}$. All we need are investors who already hold the asset *purely for investment*. If $F_0$ is too low, they **sell** the asset spot, invest the proceeds, and go long the forward—ending at $T$ with the same asset plus a riskless gain. This "**synthetic short**" by existing holders is what enforces the lower bound.

---

## 4. Section 5.3 — Assumptions and Notation

### 4.1 Assumptions (needed only for *some* key participants, e.g., large dealers)
1. **No transaction costs.**
2. **Same tax rate on all net trading profits.**
3. **Borrow and lend at the same risk-free rate.**
4. **Arbitrage opportunities are exploited as soon as they occur.**

> These need not hold for *all* participants—only for a handful of large derivatives dealers whose eagerness to arbitrage drives prices. Retail investors with higher borrowing costs are irrelevant: the marginal price-setter is the lowest-cost arbitrageur.

### 4.2 Notation
| Symbol | Meaning |
|---|---|
| $T$ | Time until delivery (years) |
| $S_0$ | Spot price of the underlying today |
| $F_0$ | Forward (or futures) price today |
| $r$ | Zero-coupon risk-free rate, **continuously compounded**, for maturity $T$ |
| $K$ | Delivery price in an existing contract (§5.7) |
| $f$ | Value of a long forward today (§5.7) |
| $I$ | PV of known cash income during the contract life (§5.5) |
| $q$ | Average known yield, continuously compounded (§5.6) |
| $U$, $u$ | PV of storage costs; storage cost as proportion of price (§5.11) |
| $y$ | Convenience yield (§5.11) |
| $c$ | Cost of carry (§5.12) |

### 4.3 What "Risk-Free Rate" Means Here
The rate at which money is borrowed/lent with **no credit risk**. As explained in Chapter 4, derivatives markets use **overnight rates** (SOFR, €STR, SONIA) and term rates derived from them (OIS rates) as risk-free rates—not Treasury rates (distorted by regulatory/liquidity demand) and no longer LIBOR.

---

## 5. Section 5.4 — Forward Price for an Investment Asset (No Income)

The simplest case: an investment asset with **no income and no storage costs** (non-dividend-paying stock, zero-coupon bond).

### 5.1 The Numerical Example
3-month forward on a non-dividend-paying stock; $S_0 = \$40$, $r = 5\%$.
$$\text{Loan repayment} = 40e^{0.05 \times 3/12} = \$40.50$$

**Case 1 — Forward price \$43 (too high) → Cash-and-Carry**

| Time | Action | Cash flow |
|---|---|---|
| $t=0$ | Borrow \$40 at 5% for 3 months | $+40.00$ |
| $t=0$ | Buy 1 share | $-40.00$ |
| $t=0$ | Short forward to sell 1 share at \$43 in 3 months | $0$ |
| | **Net at $t=0$** | **$0$** |
| $t=T$ | Deliver share, receive \$43 | $+43.00$ |
| $t=T$ | Repay loan $40e^{0.0125}$ | $-40.50$ |
| | **Net at $t=T$ (riskless profit)** | **$+\$2.50$** |

**Case 2 — Forward price \$39 (too low) → Reverse Cash-and-Carry**

| Time | Action | Cash flow |
|---|---|---|
| $t=0$ | Short 1 share | $+40.00$ |
| $t=0$ | Invest \$40 at 5% for 3 months | $-40.00$ |
| $t=0$ | Long forward to buy 1 share at \$39 | $0$ |
| | **Net at $t=0$** | **$0$** |
| $t=T$ | Receive investment proceeds | $+40.50$ |
| $t=T$ | Pay \$39 under forward, receive share, close short | $-39.00$ |
| | **Net at $t=T$ (riskless profit)** | **$+\$1.50$** |

Arbitrage 1 works whenever $F_0 > 40.50$; arbitrage 2 whenever $F_0 < 40.50$. Hence the only no-arbitrage price is **$F_0 = \$40.50$** (precisely $40.503$).

### 5.2 The General Result
$$\boxed{F_0 = S_0 e^{rT}} \tag{5.1}$$
- If $F_0 > S_0e^{rT}$: buy asset, short forward (cash-and-carry). Profit at $T$: $F_0 - S_0e^{rT}$.
- If $F_0 < S_0e^{rT}$: short (or sell owned) asset, long forward. Profit at $T$: $S_0e^{rT} - F_0$.

**Generalized arbitrage table (symbolic):**

| | $t=0$ | $t=T$ |
|---|---|---|
| **Cash-and-carry** ($F_0 > S_0e^{rT}$): borrow $S_0$, buy asset, short forward | $+S_0 - S_0 + 0 = 0$ | $+F_0 - S_0e^{rT} > 0$ |
| **Reverse** ($F_0 < S_0e^{rT}$): short asset, lend $S_0$, long forward | $+S_0 - S_0 + 0 = 0$ | $+S_0e^{rT} - F_0 > 0$ |

**Footnote 2 (PV argument):** Buy the asset (cost $S_0$) and short a forward. You are certain to receive $F_0$ at $T$. A certain $F_0$ at $T$ is worth $F_0e^{-rT}$ today, so $S_0 = F_0 e^{-rT}$, i.e., $F_0 = S_0 e^{rT}$.

**Intuition:** A long forward and a spot purchase both leave you owning the asset at $T$. The forward price exceeds the spot price **only because of the financing cost** of the spot purchase.

### 5.3 Example 5.1 — Forward on a Zero-Coupon Bond
4-month forward on a zero-coupon bond maturing in 1 year (8 months left at forward maturity); bond price \$930; 4-month rate 6%.
$$F_0 = 930e^{0.06 \times 4/12} = 930e^{0.02} = \$948.79$$
This would be the delivery price in a contract negotiated today. (Note: the relevant rate is the **4-month** rate—the life of the forward—not the 1-year rate.)

### 5.4 Business Snapshot 5.1 — Kidder Peabody's Embarrassing Mistake (1994)
- **Strips:** zero-coupon bonds created by selling each coupon and principal payment of a Treasury bond separately.
- **Joseph Jett's strategy:** buy strips spot, sell them forward.
- By (5.1), forward price > spot price for a no-income asset. Example: 3-month rate 4%, strip spot \$70:
  $$F_0 = 70e^{0.04 \times 3/12} = \$70.70$$
- **The error:** Kidder's system booked the \$0.70 excess of forward over spot as an **immediate profit**. In reality it was merely the **cost of financing** the strip purchase—exactly offset by interest on the funds used to buy it.
- **Rolling forward:** By continually rolling contracts forward (and growing the position), Jett prevented the financing cost from ever "catching up" in the system's accounting.
- **Outcome:** reported profit **≈ \$100 million** (and a big bonus for Jett); true result **≈ \$350 million loss**.
- **Lesson:** A forward premium over spot is *not* profit—it's carry. Any P&L system must charge positions for funding. "Even large financial institutions can get relatively simple things wrong."

### 5.5 What If Short Sales Are Not Possible?
If $F_0 < S_0 e^{rT}$, an investor who **owns** the asset can:
1. Sell the asset for $S_0$.
2. Invest the proceeds at $r$ for time $T$.
3. Enter a long forward to buy 1 unit.

At $T$: cash has grown to $S_0e^{rT}$; repurchase the asset for $F_0$. Gain relative to just holding: $S_0e^{rT} - F_0 > 0$. Because, *by definition*, an investment asset has some pure-investment holders, this enforces the lower bound even without shorting.

---

## 6. Section 5.5 — Known Income

Now the asset provides a **perfectly predictable cash income**: stocks with known dividends, coupon-bearing bonds.

### 6.1 Numerical Example
9-month forward on a coupon bond; $S_0 = \$900$; coupon \$40 after 4 months; 4-month rate 3%, 9-month rate 4% (continuous).

PV of the coupon:
$$I = 40e^{-0.03 \times 4/12} = \$39.60$$
Remaining borrowing: $900 - 39.60 = \$860.40$, repaid at 9 months:
$$860.40e^{0.04 \times 0.75} = \$886.60$$

**Case 1 — Forward \$910 (too high) → Cash-and-Carry (Table 5.3, left)**

| Time | Action | Cash flow |
|---|---|---|
| $t=0$ | Borrow \$39.60 for 4 months at 3% | $+39.60$ |
| $t=0$ | Borrow \$860.40 for 9 months at 4% | $+860.40$ |
| $t=0$ | Buy bond | $-900.00$ |
| $t=0$ | Short forward at \$910 | $0$ |
| | **Net $t=0$** | **$0$** |
| 4 months | Receive \$40 coupon | $+40.00$ |
| 4 months | Repay first loan $39.60e^{0.01}$ | $-40.00$ |
| | **Net at 4 months** | **$0$** |
| 9 months | Deliver bond for \$910 | $+910.00$ |
| 9 months | Repay second loan | $-886.60$ |
| | **Profit** | **$+\$23.40$** |

**Case 2 — Forward \$870 (too low) → Reverse Cash-and-Carry (Table 5.3, right)**

| Time | Action | Cash flow |
|---|---|---|
| $t=0$ | Short bond | $+900.00$ |
| $t=0$ | Invest \$39.60 for 4 months, \$860.40 for 9 months | $-900.00$ |
| $t=0$ | Long forward at \$870 | $0$ |
| 4 months | Receive \$40 from 4-month investment; pay \$40 coupon to bond lender | $0$ |
| 9 months | Receive \$886.60 from 9-month investment | $+886.60$ |
| 9 months | Pay \$870, take bond, close short | $-870.00$ |
| | **Profit** | **$+\$16.60$** |

So the no-arbitrage forward price is **\$886.60**. (Footnote 3: if shorting is impossible, existing bondholders sell and buy forward, improving their position by \$16.60.)

### 6.2 The General Result
$$\boxed{F_0 = (S_0 - I)e^{rT}} \tag{5.2}$$
Check: $F_0 = (900 - 39.60)e^{0.04 \times 0.75} = \$886.60$ ✓.

**Symbolic arbitrage table:**

| | $t=0$ | Income dates | $t=T$ |
|---|---|---|---|
| **Cash-and-carry** ($F_0 > (S_0-I)e^{rT}$): borrow $S_0$ (part $I$ repaid by income), buy asset, short forward | $0$ | income repays the $I$-loan: $0$ | $F_0 - (S_0-I)e^{rT} > 0$ |
| **Reverse** ($F_0 < (S_0-I)e^{rT}$): short asset, lend $S_0$, long forward | $0$ | investment of $I$ pays the income owed: $0$ | $(S_0-I)e^{rT} - F_0 > 0$ |

**Footnote 4 (PV argument):** Buy asset + short forward. Cost $S_0$. Inflows: income worth $I$ plus $F_0$ at $T$ worth $F_0e^{-rT}$. So $S_0 = I + F_0e^{-rT}$ ⟹ $F_0 = (S_0 - I)e^{rT}$.

**Intuition:** Income received by the spot holder (but not by the forward holder) *reduces* the forward price: the forward buyer forgoes the income, so pays less.

### 6.3 Example 5.2 — Stock with Discrete Dividends
10-month forward; $S_0 = \$50$; $r = 8\%$ flat; dividends \$0.75 at 3, 6, 9 months.
$$I = 0.75e^{-0.08 \times 3/12} + 0.75e^{-0.08 \times 6/12} + 0.75e^{-0.08 \times 9/12} = 0.7351 + 0.7206 + 0.7064 = 2.162$$
$$F_0 = (50 - 2.162)e^{0.08 \times 10/12} = \$51.14$$
- If $F_0 < 51.14$: short stock, buy forwards.
- If $F_0 > 51.14$: buy stock, short forwards.

---

## 7. Section 5.6 — Known Yield

### 7.1 Yield vs. Cash Income
A **known yield** means income is known *as a percentage of the asset price at the time it is paid*, not as a dollar amount. A 5% yield might be:
- once a year, 5% of price (5% annual compounding), or
- twice a year, 2.5% of price (5% semiannual compounding).

Yields are normally converted to **continuous compounding** using the Chapter 4 formula:
$$R_c = m \ln\!\left(1 + \frac{R_m}{m}\right), \qquad R_m = m\left(e^{R_c/m} - 1\right)$$

### 7.2 Derivation
Define $q$ = average yield (continuous) during $[0,T]$. If income is **reinvested in the asset**, the number of units grows at rate $q$: 1 unit at time 0 becomes $e^{qT}$ units at $T$.

Strategy:
- Borrow $S_0$ to buy 1 unit at time zero.
- Reinvest all income in more units; hold $e^{qT}$ units at $T$.
- Short a forward to sell $e^{qT}$ units at $F_0$ each.

At $T$: receive $e^{qT}F_0$, repay $S_0e^{rT}$. Zero investment and no risk ⟹ zero profit:
$$S_0 e^{rT} = e^{qT}F_0 \quad\Longrightarrow\quad \boxed{F_0 = S_0 e^{(r-q)T}} \tag{5.3}$$

**Full arbitrage proof:**

| Case | $t=0$ | During life | $t=T$ |
|---|---|---|---|
| $F_0 > S_0e^{(r-q)T}$: borrow $S_0$, buy 1 unit, short forward on $e^{qT}$ units | $0$ | reinvest income in asset (self-financing) | $e^{qT}F_0 - S_0e^{rT} > 0$ |
| $F_0 < S_0e^{(r-q)T}$: short 1 unit, lend $S_0$, long forward on $e^{qT}$ units | $0$ | pay yield by shorting extra units (short grows to $e^{qT}$ units) | $S_0e^{rT} - e^{qT}F_0 > 0$ (forward delivers exactly $e^{qT}$ units to close short) |

**Equivalence with (5.2):** a continuous yield is like having income with PV $I = S_0(1 - e^{-qT})$, since $S_0 - I = S_0e^{-qT}$.

### 7.3 Example 5.3
6-month forward; income = 2% of price once during the 6 months; $r = 10\%$; $S_0 = \$25$.
- Yield: 4% per annum with **semiannual** compounding.
- Continuous: $q = 2\ln(1.02) = 0.0396$ (3.96%).
$$F_0 = 25e^{(0.10 - 0.0396) \times 0.5} = \$25.77$$

---

## 8. Section 5.7 — Valuing Forward Contracts

### 8.1 $F_0$ vs. $K$ vs. $f$
| Variable | What it is | Behavior over time |
|---|---|---|
| $K$ | Delivery price fixed in the contract | **Constant** (part of contract definition) |
| $F_0$ | Forward price for a *new* contract with the same delivery date negotiated **today** | Changes with market conditions |
| $f$ | **Value** today of an existing long forward | $0$ at inception (since $K = F_0$ then); later positive or negative |

Valuing contracts daily = **marking to market**.

### 8.2 The General Valuation Result
$$\boxed{f = (F_0 - K)e^{-rT}} \tag{5.4}$$
This holds for **all** long forwards—investment **and** consumption assets.

**Proof (replication):** Form today a portfolio of
- (a) the existing long forward to buy at $K$, and
- (b) a new short forward to sell at $F_0$ (worth zero, since $F_0$ is today's forward price).

Payoff at $T$: $(S_T - K) + (F_0 - S_T) = F_0 - K$, **known today**. So the portfolio is riskless and worth $(F_0 - K)e^{-rT}$. Since (b) is worth 0, (a) is worth $(F_0-K)e^{-rT}$.
Short forward: $f_{\text{short}} = (K - F_0)e^{-rT}$.

**Interpretation:** Value a forward by *assuming the spot price at maturity equals today's forward price* $F_0$, then discounting. (Analogous to valuing an FRA by assuming forward rates are realized, Section 4.9.)

### 8.3 Specializations

| Asset | Forward price $F_0$ | Long forward value $f$ |
|---|---|---|
| No income | $S_0e^{rT}$ | $S_0 - Ke^{-rT}$ (5.5) |
| Known income, PV $I$ | $(S_0-I)e^{rT}$ | $S_0 - I - Ke^{-rT}$ (5.6) |
| Known yield $q$ | $S_0e^{(r-q)T}$ | $S_0e^{-qT} - Ke^{-rT}$ (5.7) |

Derivation of (5.5): $f = (S_0e^{rT} - K)e^{-rT} = S_0 - Ke^{-rT}$. Similarly for (5.6), (5.7).

**Direct intuition for (5.5):** A long forward = "own the asset at $T$, owe $K$ at $T$." Owning the asset at $T$ (with no income forgone) is worth $S_0$ today; owing $K$ at $T$ is worth $-Ke^{-rT}$.

### 8.4 Example 5.4
Long forward on non-dividend-paying stock; 6 months left; $r = 10\%$; $S_0 = \$25$; $K = \$24$.
$$F_0 = 25e^{0.1 \times 0.5} = \$26.28, \qquad f = (26.28 - 24)e^{-0.1 \times 0.5} = \$2.17$$
Check via (5.5): $25 - 24e^{-0.05} = 2.17$ ✓.

### 8.5 Gains on Forwards vs. Futures
- **Futures:** gain = (change in futures price) × position size, realized **almost immediately** (daily settlement).
- **Forward:** gain = **present value** of (change in forward price) × position size (by (5.4)).

### 8.6 Business Snapshot 5.2 — A Systems Error?
- Forward trader: long forward to buy £1,000,000 at 1.5000 in 3 months.
- Futures trader: long $16 \times 62{,}500 = £1{,}000{,}000$ of 3-month sterling futures at 1.5000.
- Minutes later both prices rise to **1.5040**.
- System: futures P&L $= 1{,}000{,}000 \times 0.0040 = \$4{,}000$; forward P&L $= \$3{,}900$.
- **Valid complaint? No.** Closing out the forward (short at 1.5040) locks in \$4,000 **in 3 months**, worth today $4{,}000e^{-rT} \approx \$3{,}900$ (consistent with $r \approx 10\%$: $4{,}000e^{-0.10\times0.25} = \$3{,}901$). The futures gain is received now via daily settlement.
- **Consolation:** symmetric for losses—if prices fell to 1.4960, the futures trader loses \$4,000 but the forward trader only \$3,900.

---

## 9. Section 5.8 — Are Forward Prices and Futures Prices Equal?

### 9.1 Main Results
1. **Constant (or deterministic) short rate ⟹ forward price = futures price** for the same delivery date (Technical Note 24; Cox, Ingersoll & Ross, 1981).
2. **Stochastic rates ⟹ they differ in theory**, with the sign determined by the correlation between the asset price and interest rates.

### 9.2 Proof for a Constant Interest Rate (Technical Note 24 / CIR rolling-futures argument)
Let the futures contract last $n$ days. Let $F_i$ be the futures price at the end of day $i$ ($F_n = S_T$), and $\delta$ the constant risk-free rate per day.

**Strategy A (rolling, tailed futures):**
- At the end of day 0 (inception), take a long position in $e^{\delta}$ futures contracts.
- At the end of day 1, increase to $e^{2\delta}$; …; at the end of day $i-1$, hold $e^{i\delta}$ contracts.
- Gain on day $i$: $(F_i - F_{i-1})e^{i\delta}$. Invest it at the risk-free rate to day $n$: it grows to $(F_i - F_{i-1})e^{i\delta}e^{(n-i)\delta} = (F_i - F_{i-1})e^{n\delta}$.
- Total value at day $n$:
$$\sum_{i=1}^{n}(F_i - F_{i-1})e^{n\delta} = (F_n - F_0)e^{n\delta} = (S_T - F_0)e^{rT}$$
- Also invest $F_0$ in a risk-free bond at time 0 → grows to $F_0e^{rT}$.
- **Total terminal value: $S_T e^{rT}$**, for an initial outlay of $F_0$ (futures cost nothing to enter).

**Strategy B (forward):**
- Invest $G_0$ (the forward price) in a risk-free bond and go long $e^{rT}$ forward contracts.
- Terminal value: $G_0e^{rT} + (S_T - G_0)e^{rT} = S_T e^{rT}$, for an initial outlay of $G_0$.

Both strategies pay $S_Te^{rT}$ at $T$. By no-arbitrage their costs must be equal:
$$\boxed{F_0 = G_0} \quad\text{(futures = forward when } r \text{ is constant)}$$
The argument extends to any **known function of time** $r(t)$ (the position sizes become $\exp(\int_0^{t_i} r\,ds)$ factors).

### 9.3 Stochastic Rates: Correlation Intuition
Suppose $S$ is **strongly positively correlated** with interest rates:
- When $S$ rises, the long futures holder gains *immediately* (daily settlement), and rates have probably risen too → gains are **reinvested at higher rates**.
- When $S$ falls, the holder loses immediately, and rates have probably fallen → losses are **financed at lower rates**.
- The forward holder is unaffected by this reinvestment/financing effect.

⟹ Long futures is slightly **more attractive** than long forward ⟹ **futures price > forward price** (positive correlation). With **negative correlation**, **forward price > futures price**.

### 9.4 Practical Considerations
- For contracts lasting a few months, theoretical differences are usually negligible.
- Real-world factors not in the models: **taxes, transaction costs, margin requirements, counterparty default risk** (lower for futures because of the clearing house), and **liquidity** (futures often easier to trade).
- Hull's convention: **$F_0$ denotes both forward and futures prices** in this book.
- **Major exception: interest-rate futures** (e.g., SOFR/Eurodollar futures), where the correlation between the underlying and rates is near perfect and maturities are long → **convexity adjustment** (Section 6.3).

> A formal measure-theoretic proof of the divergence is given in §17.1.

---

## 10. Section 5.9 — Futures Prices of Stock Indices

### 10.1 The Pricing Formula
A stock index can usually be viewed as the price of an **investment asset paying dividends** (the underlying portfolio). Treating dividends as a **known yield** $q$:
$$\boxed{F_0 = S_0 e^{(r-q)T}} \tag{5.8}$$
- The futures price grows at rate $r - q$ with maturity.
- Table 3.3: S&P 500 settlement prices *declining* about 0.5% per six months (≈1% per year) ⟹ the market anticipated $q$ about **1% above** $r$ during the first year (low-rate 2020 environment).

### 10.2 Example 5.5
3-month index futures; $q = 1\%$; $S_0 = 1{,}300$; $r = 5\%$.
$$F_0 = 1{,}300e^{(0.05 - 0.01) \times 0.25} = 1{,}313.07$$

### 10.3 Practical Dividend-Yield Estimation
- Dividend yields vary week by week (e.g., a large share of NYSE dividends are paid in the first week of February, May, August, and November).
- $q$ should be the **average annualized dividend yield during the contract's life**, using dividends whose **ex-dividend dates** fall within the life of the contract.

### 10.4 Index Arbitrage
| Condition | Trade | Typical arbitrageur |
|---|---|---|
| $F_0 > S_0e^{(r-q)T}$ | Buy the stocks (spot), short futures | Bank or corporation holding short-term money-market investments (synthetically switches T-bills into stocks + short futures = higher riskless yield) |
| $F_0 < S_0e^{(r-q)T}$ | Short/sell the stocks, long futures | **Pension fund that owns an indexed portfolio** (sells stocks, buys futures, invests cash—a "synthetic short" by an existing holder) |

- For broad indices, arbitrageurs often trade a **representative sample** of stocks that closely tracks the index.
- Implemented via **program trading** (computer-generated baskets of orders).

### 10.5 Business Snapshot 5.3 — The CME Nikkei 225 Futures Contract (Quanto)
- $S$ = Nikkei 225 index, the value of a portfolio of 225 Japanese stocks **in yen**.
- The CME contract pays $5S$ **dollars**—it treats a yen number as if it were dollars.
- We **cannot** invest in a portfolio always worth $5S$ dollars. Achievable portfolios: one worth $5S$ **yen**, or one worth $5QS$ **dollars** ($Q$ = USD value of 1 yen).
- ⟹ "$5S$ dollars" is **not the price of an investment asset** ⟹ equation (5.8) **does not apply**.
- This is a **quanto**: underlying measured in one currency, payoff in another (Chapter 30). The correct price involves a correlation adjustment $-\rho\sigma_S\sigma_Q$ in the drift (derived in §17.2).

### 10.6 Business Snapshot 5.4 — Index Arbitrage in October 1987
- Index arbitrage requires trading the futures *and* the stock basket very quickly at quoted prices—normally possible via program trading, and (5.8) holds well.
- **Black Monday, October 19, 1987:** market fell > 20%; record 604 million NYSE shares; systems overloaded, order execution delayed up to **two hours**.
- At the close: S&P 500 = **225.06** (down 57.88, from 282.94 ⟹ −20.5%); December futures = **201.50** (down 80.75). Futures stood about **10.5% below** the index—an enormous discount—because arbitrage was impossible.
- **October 20:** NYSE temporarily restricted program trading → linkage remained broken; at one point December futures were **18% below** the index.
- After a few days, normal conditions returned and arbitrage restored (5.8).
- **Lesson:** Arbitrage relations are only as strong as the *ability to execute* both legs. Stale index quotes (stocks not trading) also exaggerated the apparent discount.

---

## 11. Section 5.10 — Forward and Futures Contracts on Currencies

### 11.1 Conventions
- Domestic currency = USD (U.S. investor's perspective). Underlying asset = **one unit of the foreign currency**.
- $S_0$ = spot price **in USD of one unit of foreign currency**; $F_0$ = forward/futures price in USD per unit of foreign currency.
- *Caution:* Market quotes for most currencies (other than GBP, EUR, AUD, NZD) are **units of currency per USD**—the reciprocal. Futures (CME) are always quoted USD per unit of foreign currency (JPY: USD per 100 yen).
- $r$ = domestic (USD) risk-free rate for maturity $T$; $r_f$ = foreign risk-free rate for maturity $T$.

### 11.2 Covered Interest Rate Parity
$$\boxed{F_0 = S_0 e^{(r - r_f)T}} \tag{5.9}$$

**Proof via Figure 5.1 (two ways to convert 1,000 units of foreign currency into USD at $T$):**
1. Invest at $r_f$ for $T$ years → $1{,}000e^{r_fT}$ foreign units; sell forward → $1{,}000e^{r_fT}F_0$ USD.
2. Convert spot → $1{,}000S_0$ USD; invest at $r$ → $1{,}000S_0e^{rT}$ USD.

No arbitrage ⟹ $1{,}000e^{r_fT}F_0 = 1{,}000S_0e^{rT}$ ⟹ $F_0 = S_0e^{(r-r_f)T}$.

**Symbolic borrowing/lending arbitrage table:**

| Case | $t=0$ | $t=T$ |
|---|---|---|
| $F_0 < S_0e^{(r-r_f)T}$ (forward FX too cheap): borrow 1 FC at $r_f$, convert to $S_0$ USD, invest at $r$; long forward on $e^{r_fT}$ FC | $0$ | Receive $S_0e^{rT}$ USD; pay $e^{r_fT}F_0$ USD for $e^{r_fT}$ FC; repay FC loan. Profit $= S_0e^{rT} - F_0e^{r_fT} > 0$ |
| $F_0 > S_0e^{(r-r_f)T}$ (forward FX too rich): borrow $S_0$ USD at $r$, buy 1 FC, invest at $r_f$; short forward on $e^{r_fT}$ FC | $0$ | Sell $e^{r_fT}$ FC for $F_0e^{r_fT}$ USD; repay $S_0e^{rT}$. Profit $= F_0e^{r_fT} - S_0e^{rT} > 0$ |

### 11.3 Example 5.6 — USD/AUD
2-year rates: AUD 3%, USD 1%; spot 0.7500 USD per AUD.
$$F_0 = 0.7500e^{(0.01 - 0.03) \times 2} = 0.7206$$

**(a) Forward = 0.7000 (too low):**
1. Borrow 1,000 AUD at 3% for 2 years → convert to 750 USD → invest at 1%.
2. Long forward to buy $1{,}000e^{0.06} = 1{,}061.84$ AUD at 0.7000 → costs $1{,}061.84 \times 0.7000 = 743.29$ USD.

At $T$: $750e^{0.02} = 765.15$ USD; pay 743.29 USD for 1,061.84 AUD, exactly repaying the AUD loan. **Profit $= 765.15 - 743.29 = 21.87$ USD** (per 1,000 AUD; scale to 100 million AUD!).

**(b) Forward = 0.7600 (too high):**
1. Borrow 1,000 USD at 1% → convert to $1{,}000/0.75 = 1{,}333.33$ AUD → invest at 3%.
2. Short forward to sell $1{,}333.33e^{0.06} = 1{,}415.79$ AUD at 0.76 → $1{,}075.99$ USD.

At $T$: owe $1{,}000e^{0.02} = 1{,}020.20$ USD. **Profit $= 1{,}075.99 - 1{,}020.20 = 55.79$ USD.**

### 11.4 Table 5.4 & Example 5.7 — Reading the Futures Curve (May 21, 2020)
- For every currency listed (AUD, GBP, CAD, EUR, JPY, CHF), short-term rates were **below** USD rates → $r > r_f$ → futures prices **increase with maturity**.
- **Example 5.7 (euro):** prior settlements 1.09915 (Jun), 1.10120 (Sep), 1.10350 (Dec). Each quarter ≈ +0.2% ⟹ ≈ $4 \times 0.2\% = 0.8\%$ per year ⟹ euro short rates ≈ **0.8% below** USD rates.
- **Bitcoin futures** (launched December 2017, 5 BTC per contract, cash-settled on the last Friday of the month): ~\$9,000 per BTC on May 21, 2020.

### 11.5 A Foreign Currency as an Asset with a Known Yield
Equation (5.9) is equation (5.3) with $q \to r_f$. This is no coincidence: interest earned on foreign currency is paid **in the foreign currency**, so its USD value is proportional to the exchange rate. To a U.S. investor, holding £ with a 5% sterling rate is holding an asset that yields 5% *of its own (USD) value*—a **known yield**.

---

## 12. Section 5.11 — Futures on Commodities

### 12.1 Investment Commodities: Income and Storage Costs
- Gold and silver are investment assets. Gold producers' hedging (Business Snapshot 3.1) creates demand to **borrow gold**; central banks lend it and charge the **gold lease rate**. So gold/silver can provide **income** (a yield = lease rate).
- Like all commodities, they also incur **storage costs** (vaulting, insurance).

With no storage/income: $F_0 = S_0e^{rT}$ (5.10).

**Storage costs as negative income.** If $U$ = PV of all storage costs, **net of income**, during the contract life:
$$\boxed{F_0 = (S_0 + U)e^{rT}} \tag{5.11}$$

**Arbitrage logic:** Route A (buy spot and carry) now costs $S_0 + U$ in PV terms, since you must also pay for storage. Route B costs $F_0e^{-rT}$. Equate.

### 12.2 Example 5.8
1-year futures; no income; storage \$2/unit paid at year-end; $S_0 = \$450$; $r = 7\%$.
$$U = 2e^{-0.07} = 1.865, \qquad F_0 = (450 + 1.865)e^{0.07} = \$484.63$$
- $F_0 > 484.63$: buy asset, pay storage, short futures.
- $F_0 < 484.63$: existing owners sell the asset (saving storage), invest proceeds, buy futures.

### 12.3 Proportional Storage Costs
If storage costs (net of income) are proportional to price at rate $u$ per annum (negative yield):
$$\boxed{F_0 = S_0 e^{(r+u)T}} \tag{5.12}$$
For gold with lease rate $\ell$ and proportional storage $u$: $F_0 = S_0e^{(r - \ell + u)T}$. *(Illustration: $S_0 = 2{,}000$, $r = 5\%$, $\ell = 0.5\%$, $u = 0.1\%$, $T = 1$ ⟹ $F_0 = 2{,}000e^{0.046} = 2{,}094.15$.)*

### 12.4 Consumption Commodities: Only an Upper Bound
Footnote 7: we assume the same delivery location for spot and futures.

**Case 1: $F_0 > (S_0 + U)e^{rT}$ (5.13) — Cash-and-carry works for any commodity**

| Time | Action | Cash flow |
|---|---|---|
| $t=0$ | Borrow $S_0 + U$ at $r$ | $+(S_0+U)$ |
| $t=0$ | Buy 1 unit; prepay (PV of) storage | $-(S_0+U)$ |
| $t=0$ | Short futures (treated as forward) | $0$ |
| $t=T$ | Deliver, receive $F_0$; repay loan | $F_0 - (S_0+U)e^{rT} > 0$ |

As arbitrageurs do this, $S_0$ rises and $F_0$ falls ⟹ (5.13) cannot persist.

**Case 2: $F_0 < (S_0 + U)e^{rT}$ (5.14)**
- *Investment commodity:* pure investors sell the commodity, save storage costs, invest proceeds, go long futures → riskless gain $(S_0+U)e^{rT} - F_0$ relative to holding. ⟹ (5.14) cannot persist ⟹ **equality**.
- *Consumption commodity:* owners (refiners, millers, smelters) hold inventory **to use it**. A futures contract can't be fed into a refinery or consumed. They will **not** sell spot and buy futures. ⟹ nothing eliminates (5.14).

$$\boxed{F_0 \le (S_0 + U)e^{rT}} \tag{5.15}$$
$$\boxed{F_0 \le S_0e^{(r+u)T}} \tag{5.16}$$

### 12.5 Convenience Yield
Owning the *physical* commodity provides benefits not available to futures holders: keeping a production process running, profiting from temporary local shortages. This benefit is the **convenience yield** $y$, defined by:
$$F_0 e^{yT} = (S_0 + U)e^{rT} \qquad\text{(dollar storage costs)}$$
$$F_0 e^{yT} = S_0e^{(r+u)T} \;\Longleftrightarrow\; \boxed{F_0 = S_0e^{(r+u-y)T}} \tag{5.17}$$

Properties:
- $y$ simply **measures how far the LHS falls below the RHS** in (5.15)/(5.16)—it is backed out (implied) from observed prices, like implied volatility.
- **For investment assets, $y = 0$**; otherwise arbitrage exists.
- **Table 2.2 (soybeans, May 21, 2020):** futures prices fell from January 2021 to May 2021 maturities ⟹ $y > r + u$ over that period.
- $y$ reflects expectations about **future availability**: **low inventories → shortages more likely → high $y$** (backwardated curve); **high inventories → low $y$** (contango toward full carry).

*(Illustration: for the oil of Practice Question 5.25, full carry is \$55.56; if the 1-year futures traded at \$52, the implied convenience yield would be $y = \ln(55.56/52) = 6.63\%$ per annum.)*

---

## 13. Section 5.12 — The Cost of Carry

**Cost of carry** $c$ = storage cost + interest paid to finance the asset − income earned on the asset.

| Asset | Cost of carry $c$ |
|---|---|
| Non-dividend-paying stock | $r$ |
| Stock index (dividend yield $q$) | $r - q$ |
| Foreign currency | $r - r_f$ |
| Commodity with income yield $q$ and storage rate $u$ | $r - q + u$ |
| Gold (lease rate $\ell$, storage $u$) | $r - \ell + u$ |

Investment asset:
$$\boxed{F_0 = S_0e^{cT}} \tag{5.18}$$
Consumption asset ($y$ = convenience yield):
$$\boxed{F_0 = S_0e^{(c-y)T}} \tag{5.19}$$

### 13.1 Unified Summary Across Asset Classes
| Underlying | Type | Carry inputs | Forward/futures price | Arbitrage enforces |
|---|---|---|---|---|
| Non-dividend stock, zero-coupon bond | Investment | $r$ | $S_0e^{rT}$ | Equality |
| Stock with known dividends, coupon bond | Investment | $r$, $I$ | $(S_0 - I)e^{rT}$ | Equality |
| Stock index | Investment | $r$, $q$ | $S_0e^{(r-q)T}$ | Equality |
| Currency | Investment | $r$, $r_f$ | $S_0e^{(r-r_f)T}$ | Equality |
| Gold, silver | Investment | $r$, $U$ or $u$ (net of lease) | $(S_0+U)e^{rT}$ or $S_0e^{(r+u)T}$ | Equality |
| Oil, copper, grains | Consumption | $r$, $U$/$u$, $y$ | $S_0e^{(r+u-y)T}$ | **Upper bound only** |

**Shape of the curve:** $c - y > 0$ ⟹ futures rise with maturity (**contango** in the spot-vs-futures sense); $c - y < 0$ ⟹ futures fall with maturity (**backwardation** in that sense).

---

## 14. Section 5.13 — Delivery Options

A forward typically specifies a single delivery day; a futures contract often lets the **short** choose **when** (within a delivery period, with a few days' notice), and also **what grade** and **where** to deliver.

### 14.1 Timing Option and the Choice of $T$
Which $T$ should be used in the pricing formula—beginning, middle, or end of the delivery period? Even though most futures are closed out, the theoretical price depends on when delivery *would* occur.

- **Futures price increasing with maturity** ⟹ by (5.19), $c > y$: benefits of holding the asset (convenience yield net of storage, plus income) are **less than the risk-free rate**. The short should deliver **as early as possible**—interest earned on the cash received outweighs the benefits of holding the asset. ⟹ price using **the beginning** of the delivery period.
- **Futures price decreasing with maturity** ($c < y$) ⟹ short delivers **as late as possible** ⟹ price using **the end** of the delivery period.

### 14.2 Other Delivery Options Held by the Short
| Option | Description | Example |
|---|---|---|
| **Quality (grade) option** | Choose which grade to deliver (with conversion factors/premiums/discounts) | Treasury bond futures: **cheapest-to-deliver** bond (Ch. 6) |
| **Location option** | Choose delivery location | Grain delivery points; metals warehouses |
| **Timing option** | Choose the day within the delivery month | Most physical futures |
| **Wild card option** | Futures settle at 2:00 pm but delivery notice can be given until 8:00 pm using the settlement price | Treasury bond futures (Ch. 6) |

### 14.3 Effect on the Futures Price
All these options are held by the **short** and have nonnegative value. The long must be compensated for granting them, so:
$$F_0^{\text{with options}} = F_0^{\text{no options}} - (\text{value of delivery options, expressed in forward terms}) \le F_0^{\text{no options}}$$
**Delivery options depress the futures price.** (Quantified in Ch. 6 for Treasury bond futures; see also §17.6.)

---

## 15. Section 5.14 — Futures Prices and Expected Future Spot Prices

### 15.1 The Question
The **expected spot price** $E(S_T)$ = the market's average opinion of $S_T$. In June, September corn futures = 450 cents. Is $E(S_T)$ below, equal to, or above 450?
- Futures converge to spot at maturity (Figure 2.1).
- If $E(S_T) < 450$: the market expects futures to **fall** → shorts expect to gain.
- If $E(S_T) > 450$: the market expects futures to **rise** → longs expect to gain.

### 15.2 Keynes and Hicks (1930, 1939)
- If **hedgers are net short** and **speculators net long**, then **$F_0 < E(S_T)$**: speculators require compensation (positive expected profit) for bearing risk; hedgers accept an expected loss as the price of risk reduction.
- If **hedgers are net long** and speculators net short, **$F_0 > E(S_T)$**.

### 15.3 The Modern Risk-Return (CAPM) Approach
- **Nonsystematic risk** can be diversified away → no compensation required.
- **Systematic risk** (correlation with the market) cannot → investors demand $k > r$ for positive systematic risk, and accept $k < r$ for negative systematic risk. Under CAPM, $k = r + \beta\,[E(R_M) - r]$.

**The risk in a futures position.** A speculator goes long futures and simultaneously invests $F_0e^{-rT}$ risk-free; at $T$ the bond pays $F_0$, which buys the asset under the futures, and the asset is sold for $S_T$:

| Time | Cash flow |
|---|---|
| Today | $-F_0e^{-rT}$ |
| End of futures | $+S_T$ |

This is in essence an **investment in the underlying asset**. Discounting the expected payoff at the required return $k$ and setting NPV = 0:
$$-F_0e^{-rT} + E(S_T)e^{-kT} = 0 \quad\Longrightarrow\quad \boxed{F_0 = E(S_T)e^{(r-k)T}} \tag{5.20}$$

### 15.4 Table 5.5 — Relationship Between $F_0$ and $E(S_T)$
| Underlying asset | $k$ vs. $r$ | $F_0$ vs. $E(S_T)$ |
|---|---|---|
| No systematic risk ($\beta = 0$) | $k = r$ | $F_0 = E(S_T)$ (unbiased predictor) |
| Positive systematic risk ($\beta > 0$) | $k > r$ | $F_0 < E(S_T)$ |
| Negative systematic risk ($\beta < 0$) | $k < r$ | $F_0 > E(S_T)$ |

*(Illustration: $E(S_T) = 100$, $r = 4\%$, $k = 10\%$, $T = 1$ ⟹ $F_0 = 100e^{-0.06} = 94.18$—the futures price understates the expected spot price by about 5.8%.)*

**Stock index example:** investors expect more than $r$ on stocks. Dividends provide $q$, so the expected index growth exceeds $r - q$. Since $F_0 = S_0e^{(r-q)T}$, the futures price **understates** the expected future index level.

### 15.5 Normal Backwardation and Contango
| Term | Strict (Hull) meaning | Loose (market) meaning |
|---|---|---|
| **Normal backwardation** | $F_0 < E(S_T)$ | $F_0 < S_0$ (curve downward-sloping) |
| **Contango** | $F_0 > E(S_T)$ | $F_0 > S_0$ (curve upward-sloping) |

> **Exam trap:** Always clarify whether "backwardation" refers to expected spot (Keynes/Hicks) or current spot (trader usage).

---

## 16. Chapter Summary & Master Formula Sheet (Table 5.6)

| Asset (investment) | Forward/futures price | Value of long forward with delivery price $K$ |
|---|---|---|
| No income | $S_0e^{rT}$ | $S_0 - Ke^{-rT}$ |
| Known income, PV $I$ | $(S_0 - I)e^{rT}$ | $S_0 - I - Ke^{-rT}$ |
| Known yield $q$ | $S_0e^{(r-q)T}$ | $S_0e^{-qT} - Ke^{-rT}$ |

Plus:
- General valuation: $f = (F_0 - K)e^{-rT}$ (any asset).
- Currencies: $F_0 = S_0e^{(r-r_f)T}$; index: $F_0 = S_0e^{(r-q)T}$.
- Commodities (investment): $F_0 = (S_0 + U)e^{rT} = S_0e^{(r+u)T}$; (consumption): $F_0 \le (S_0+U)e^{rT}$, $F_0 = S_0e^{(r+u-y)T}$.
- Cost of carry: $F_0 = S_0e^{cT}$ (investment), $F_0 = S_0e^{(c-y)T}$ (consumption).
- Expected spot: $F_0 = E(S_T)e^{(r-k)T}$.
- Forward = futures when rates are deterministic; positive correlation of $S$ with $r$ ⟹ futures > forward.

**Further reading (Hull):** Cox, Ingersoll & Ross (1981, *JFE* 9: 321–46); Jarrow & Oldfield (1981, *JFE* 9: 373–82); Richard & Sundaresan (1981, *JFE* 9: 347–72); Routledge, Seppi & Spatt (2000, *J. Finance* 55: 1297–1338).

---

## 17. Advanced Quantitative & Practitioner Extensions

### 17.1 Formal Proof of Forward vs. Futures Price Divergence (CIR 1981 / Technical Note 24)

**Setup.** Let $r_t$ be a stochastic short rate, $B_t = e^{\int_0^t r_s\,ds}$ the money-market account, and $\mathbb{Q}$ the risk-neutral measure with $B$ as numeraire (so every traded price divided by $B$ is a $\mathbb{Q}$-martingale). Write $D_T = 1/B_T$ and $P(0,T) = \mathbb{E}_{\mathbb{Q}}[D_T]$ for the zero-coupon bond price.

**Forward price $G_0$.** A forward entered today costs nothing, so
$$0 = \mathbb{E}_{\mathbb{Q}}\!\left[D_T(S_T - G_0)\right] \;\Longrightarrow\; G_0 = \frac{\mathbb{E}_{\mathbb{Q}}[D_T S_T]}{P(0,T)} = \mathbb{E}_{\mathbb{Q}^T}[S_T],$$
where $\mathbb{Q}^T$ is the **$T$-forward measure** (numeraire $P(t,T)$, Radon–Nikodym density $d\mathbb{Q}^T/d\mathbb{Q} = D_T/P(0,T)$). For a no-income investment asset, $\mathbb{E}_{\mathbb{Q}}[D_TS_T] = S_0$, so $G_0 = S_0/P(0,T)$, which reduces to $S_0e^{rT}$ when rates are deterministic.

**Futures price $F_0$.** Entering or holding a futures position costs nothing at each resettlement, and gains $dF_t$ are credited to the money-market account. The value of any self-financing futures strategy, $\int_0^t D_u\,\theta_u\,dF_u$, must be a $\mathbb{Q}$-martingale **starting at zero** for every bounded $\theta$. This forces $F_t$ itself to be a $\mathbb{Q}$-martingale. With $F_T = S_T$ (convergence):
$$F_0 = \mathbb{E}_{\mathbb{Q}}[S_T].$$

**The divergence (money-market-measure form).**
$$F_0 - G_0 = \mathbb{E}_{\mathbb{Q}}[S_T] - \frac{\mathbb{E}_{\mathbb{Q}}[S_TD_T]}{\mathbb{E}_{\mathbb{Q}}[D_T]} = \boxed{-\,\frac{\operatorname{Cov}_{\mathbb{Q}}\!\left(S_T,\; e^{-\int_0^T r_s\,ds}\right)}{P(0,T)}}$$

**The divergence (forward-measure form).** Since $d\mathbb{Q}/d\mathbb{Q}^T = P(0,T)B_T$ and $\mathbb{E}_{\mathbb{Q}^T}[B_T] = 1/P(0,T)$:
$$F_0 = \mathbb{E}_{\mathbb{Q}^T}\!\left[S_T\,P(0,T)B_T\right] = G_0 + P(0,T)\operatorname{Cov}_{\mathbb{Q}^T}(S_T, B_T)$$
$$\boxed{F_0 - G_0 = \frac{\operatorname{Cov}_{\mathbb{Q}^T}\!\left(S_T,\; e^{\int_0^T r_s\,ds}\right)}{\mathbb{E}_{\mathbb{Q}^T}\!\left[e^{\int_0^T r_s\,ds}\right]}}$$
Both forms are exact. *(The analogous expression with $\mathbb{Q}$-moments of $B_T$ instead of $\mathbb{Q}^T$-moments holds only to first order in rate variance.)*

**Reading the sign.**
- $S_T$ positively correlated with rates ⟹ $\operatorname{Cov}(S_T, B_T) > 0$, $\operatorname{Cov}(S_T, D_T) < 0$ ⟹ **$F_0 > G_0$** (futures > forward)—exactly Hull's §5.8 intuition.
- Negative correlation ⟹ $F_0 < G_0$.
- Deterministic rates ⟹ $B_T$ is a constant ⟹ covariance zero ⟹ $F_0 = G_0$ (recovering Technical Note 24).

**Gaussian closed form.** If $\ln S_T$ and $\int_0^T r_s\,ds$ are jointly normal under $\mathbb{Q}$, let $X = \ln S_T$, $Y = -\int_0^Tr_s\,ds$. Then $F_0 = e^{\mu_X + \sigma_X^2/2}$ and $G_0 = \mathbb{E}[e^{X+Y}]/\mathbb{E}[e^Y] = e^{\mu_X+\sigma_X^2/2+\operatorname{Cov}(X,Y)}$, so
$$\frac{F_0}{G_0} = \exp\!\left[\operatorname{Cov}_{\mathbb{Q}}\!\left(\ln S_T,\; \int_0^T r_s\,ds\right)\right].$$
With Ho–Lee-type rates $dr = \theta(t)dt + \sigma_r dW_2$ and $d\ln S = (\cdots)dt + \sigma_S dW_1$, $dW_1dW_2 = \rho\,dt$:
$$\operatorname{Cov}\!\left(\sigma_SW_{1,T},\; \sigma_r\!\int_0^T W_{2,t}\,dt\right) = \rho\sigma_S\sigma_r\int_0^T t\,dt = \tfrac12\rho\sigma_S\sigma_rT^2.$$
**Numerical illustration** ($\rho = 0.3$, $\sigma_S = 20\%$, $\sigma_r = 1\%$ normal vol):

| $T$ | $\tfrac12\rho\sigma_S\sigma_rT^2$ | $F_0/G_0 - 1$ |
|---|---|---|
| 0.25 yr | 0.0000188 | **0.19 bp** |
| 1 yr | 0.0003 | **3.0 bp** |
| 5 yr | 0.0075 | **75.3 bp** |

The effect grows with $T^2$: negligible for a few months (Hull's point), material for multi-year contracts, and large for **interest-rate futures** where $\rho \approx 1$ by construction (→ the convexity adjustment of Section 6.3).

### 17.2 Quanto Adjustment for the CME Nikkei 225 USD Futures (Business Snapshot 5.3)
**Setup.** $S$ = Nikkei (yen), dividend yield $q$; $Q$ = USD value of 1 yen; $r_\$$, $r_¥$ constant. Under the **yen** risk-neutral measure: $dS/S = (r_¥ - q)\,dt + \sigma_S\,dW_S$. Under the **USD** risk-neutral measure $\mathbb{Q}^\$$: $dQ/Q = (r_\$ - r_¥)\,dt + \sigma_Q\,dW_Q$ (a yen deposit is a USD-traded asset worth $Qe^{r_¥t}$, which must earn $r_\$$), with $dW_S\,dW_Q = \rho\,dt$.

**Change of numeraire via Itô.** The USD value of a yen-denominated Nikkei portfolio, $QS$, is a USD-traded asset with yield $q$, so under $\mathbb{Q}^\$$ its drift must be $r_\$ - q$. By Itô's product rule,
$$\frac{d(QS)}{QS} = \left(\mu_S^\$ + \mu_Q^\$ + \rho\sigma_S\sigma_Q\right)dt + \cdots$$
Setting the drift equal to $r_\$ - q$ with $\mu_Q^\$ = r_\$ - r_¥$:
$$\boxed{\mu_S^\$ = r_¥ - q - \rho\,\sigma_S\,\sigma_Q}$$
(Equivalently, Girsanov: $dW_S^{\$} = dW_S^{¥} - \rho\sigma_Q\,dt$.)

**Quanto futures price.** The CME contract pays $5S_T$ **dollars** with daily settlement in USD. With deterministic USD rates, futures = forward = $\mathbb{E}^{\$}[S_T]$:
$$\boxed{F_0^{\text{quanto}} = S_0\,e^{(r_¥ - q - \rho\sigma_S\sigma_Q)T}} \qquad\text{vs.}\qquad F_0^{\text{yen}} = S_0e^{(r_¥ - q)T}.$$

**Numerical illustration:** $S_0 = 30{,}000$, $r_¥ = 0.1\%$, $q = 1.8\%$, $\sigma_S = 20\%$, $\sigma_Q = 10\%$, $T = 0.5$.
- Ordinary (yen-settled) futures: $30{,}000e^{-0.017 \times 0.5} = 29{,}746.08$.
- Quanto with $\rho = +0.3$: $30{,}000e^{(-0.017 - 0.006)\times0.5} = 29{,}656.98$ (lower).
- Quanto with $\rho = -0.3$ (more realistic: a weaker yen—falling $Q$—tends to coincide with a rising Nikkei): $30{,}000e^{(-0.017 + 0.006)\times0.5} = 29{,}835.45$ (higher).

**Intuition.** A USD investor who wants exposure to $S$ in dollars must hedge by holding yen assets; when $\rho > 0$ the hedge is worth more in exactly the states where the payoff is high, which creates a drag that lowers the fair quanto level. Chapter 30 develops this fully.

### 17.3 Repo Rates, Specialness, Haircuts & the No-Arbitrage Band
Relax Hull's assumptions 1 and 3. Let:
- $r_b$ = rate at which the arbitrageur **finances** a long position (repo rate on the asset, or blended rate with haircut),
- $r_l$ = rate earned on cash (e.g., on short-sale collateral),
- $\ell$ = securities-lending fee / repo **specialness** (reduces the rebate earned by a short),
- $\tau$ = proportional transaction cost on the spot trade.

**Haircuts.** If a repo lender advances only $(1-h)$ of the asset's value, the remaining fraction $h$ is financed at the unsecured rate $r_u$:
$$r_b = (1-h)\,r_{\text{repo}} + h\,r_u.$$

**Upper bound (cash-and-carry):** buy at $S_0(1+\tau)$ financed at $r_b$, short forward ⟹ no arbitrage requires
$$F_0 \le F^+ = S_0(1+\tau)e^{r_bT}.$$
**Lower bound (reverse cash-and-carry):** short at $S_0(1-\tau)$, earn the rebate $r_l - \ell$ ⟹
$$F_0 \ge F^- = S_0(1-\tau)e^{(r_l - \ell)T}.$$
$$\boxed{F_0 \in [F^-,\, F^+]}$$
(With income/storage, replace $S_0$ by $S_0 - I$ or $S_0 + U$ as appropriate. For a holder who already owns the asset, the fee $\ell$ disappears from the lower bound—the lowest-cost arbitrageur sets each bound.)

**Numerical illustration:** $S_0 = 100$, $T = 0.5$, $r_b = 5.5\%$, $r_l = 4.5\%$, $\ell = 0.5\%$, $\tau = 0.2\%$:
$$F^+ = 100(1.002)e^{0.0275} = 102.99, \qquad F^- = 100(0.998)e^{0.02} = 101.82,$$
versus the frictionless $100e^{0.05\times0.5} = 102.53$. The band is **1.18 wide**; any $F_0$ inside it is arbitrage-free.

**Implied repo rate.** Desks invert the carry formula: $r_{\text{imp}} = \frac1T\ln(F_0/S_0)$ (adjusted for income). If $S_0 = 100$, $F_0 = 102.80$, $T = 0.5$: $r_{\text{imp}} = 2\ln(1.028) = 5.52\%$. If the actual term repo is below 5.52%, cash-and-carry is profitable (this is how Treasury basis trades are screened, Ch. 6).

**Specialness and the "special" forward.** A bond trading special (repo $\ll$ GC) costs less to finance for longs, so its cash-and-carry forward price is lower: $F_0 = (S_0 - I)e^{r_{\text{repo,special}}T}$. The forward embeds the repo rate of *that* security, not a generic $r$.

### 17.4 Stochastic Convenience Yield & the Samuelson Effect
**Theory of storage (Kaldor, Working, Brennan).** Convenience yield is a decreasing, convex function of inventories: when stocks are scarce, the marginal value of having physical inventory soars. Routledge, Seppi & Spatt (2000) derive equilibrium forward curves with a stock-out constraint.

**Gibson–Schwartz (1990) two-factor model** (risk-neutral):
$$\frac{dS}{S} = (r - \delta)\,dt + \sigma_1\,dz_1, \qquad d\delta = \kappa(\hat\alpha - \delta)\,dt + \sigma_2\,dz_2, \qquad dz_1dz_2 = \rho\,dt,$$
where $\delta$ is the (net) convenience yield, mean-reverting at speed $\kappa$. The futures price is log-affine:
$$\ln F(S,\delta,\tau) = \ln S - \delta\,\frac{1 - e^{-\kappa\tau}}{\kappa} + A(\tau),$$
so the **instantaneous volatility of a $\tau$-maturity futures price** is
$$\sigma_F^2(\tau) = \sigma_1^2 + \sigma_2^2B(\tau)^2 - 2\rho\sigma_1\sigma_2B(\tau), \qquad B(\tau) = \frac{1-e^{-\kappa\tau}}{\kappa}.$$
With $\rho > 0$ (spot and convenience yield rise together during shortages), $\sigma_F(\tau)$ **declines with maturity**.

*Illustration* ($\sigma_1 = 35\%$, $\sigma_2 = 30\%$, $\rho = 0.8$, $\kappa = 1.2$): $\sigma_F = 32.8\%$ (0.1 yr), $26.8\%$ (0.5 yr), $23.5\%$ (1 yr), $21.3\%$ (3 yr).

**Samuelson (1965) effect.** Futures volatility increases as maturity approaches. Short-dated futures react fully to supply/demand shocks; long-dated futures barely move because shocks to inventory (and hence to $y$) are expected to mean-revert. In the one-factor Schwartz (1997) mean-reverting log-spot model, $\sigma_F(\tau) = \sigma e^{-\kappa\tau}$: with $\sigma = 40\%$, $\kappa = 1.5$, this is $27.5\%$ (3 months), $18.9\%$ (6 months), $8.9\%$ (1 year), $2.0\%$ (2 years).

**Practical consequences:** (i) hedging long-dated exposures with stacked short-dated futures creates **basis/roll risk** (cf. Metallgesellschaft, Ch. 3); (ii) commodity options must be priced with maturity-dependent volatility (the Black model of Ch. 18 applied to each futures contract); (iii) backwardated curves (high $y$) coincide with high spot volatility.

### 17.5 Covered Interest Parity Deviations & the Cross-Currency Basis
Before 2008, CIP (5.9) held to within a few basis points using LIBOR. Since 2008—and persistently, not just in crises—it fails for major currencies.

**Definition (USD per unit of foreign currency convention).** The **synthetic USD rate** obtained by borrowing foreign currency and swapping it into USD is $r_f + \frac1T\ln(F_0/S_0)$. Define the **cross-currency basis**
$$x = r_\$ - \left[r_f + \tfrac1T\ln(F_0/S_0)\right] \quad\Longleftrightarrow\quad F_0 = S_0\,e^{(r_\$ - r_f - x)T}.$$
CIP ⟺ $x = 0$. For EUR, JPY, CHF vs USD the basis has been **negative** (tens of basis points, more at quarter-ends and in crises): synthetic dollars are **more expensive** than direct dollars, and the forward price of the foreign currency is **above** the CIP value.

**Numerical illustration:** $S_0 = 1.10$ USD/EUR, $r_\$ = 5\%$, $r_€ = 3\%$, $T = 0.25$, $x = -30$ bp.
- CIP forward: $1.10e^{0.02\times0.25} = 1.105514$.
- Market forward: $1.10e^{0.023\times0.25} = 1.106343$.
- "Arbitrage": borrow \$1.1M at 5%, buy €1M, invest at 3%, sell €$1{,}000{,}000e^{0.0075}$ forward at 1.106343 ⟹ profit **\$835.69** in 3 months (≈ 30 bp p.a. on notional).

**Why it isn't arbitraged away (Du, Tepper & Verdelhan, 2018; Borio et al., BIS):**
1. **Balance-sheet costs:** the trade expands the bank's balance sheet; under the **leverage ratio** (Basel III / U.S. SLR), even riskless assets consume capital. If ~5% capital at a 10% hurdle return is required, the cost is ~50 bp p.a. (≈ \$1,375 on \$1.1M for 3 months) — **more than** the \$825–836 earned.
2. **Quarter-end window dressing:** non-U.S. banks shrink balance sheets at reporting dates → basis spikes at quarter-ends.
3. **Hedging demand imbalances:** Japanese and European institutional investors buying USD assets on an FX-hedged basis create persistent demand for synthetic dollars.
4. **Counterparty and funding risk:** in 2008 the "risk-free" legs were not risk-free (LIBOR embedded bank credit risk); USD funding dried up → central-bank swap lines.
5. **Which "$r$"?** Using OIS/SOFR vs. LIBOR/IBOR changes measured deviations—Hull's $r$ must be a genuinely risk-free rate.

**Lesson:** Hull's assumption 3 (borrow and lend freely at the risk-free rate) is precisely what fails; CIP becomes a **band** whose width is the shadow cost of balance sheet.

### 17.6 Optionality in Delivery: Window Forwards (Q5.26) & Historical-Rate Rollovers (Q5.27)

**(a) Window forwards as American/Bermudan timing options.** A forward letting the company choose delivery at any $\tau \in [T_1, T_2]$ gives the company a **timing option**—the same economics as the short's timing option in futures (§5.13), but now held by the client.

For a company **buying** foreign currency at $K$, the PV of delivering at $\tau$ (decided now) is $(F_0(\tau) - K)e^{-r\tau}$. With deterministic rates, the drift of the discounted payoff $e^{-rt}(S_t - K)$ under $\mathbb{Q}$ is
$$\frac{d}{dt}\mathbb{E}\!\left[e^{-rt}(S_t - K)\right] = e^{-rt}\left(rK - r_fS_t\right),$$
so waiting is valuable when $S_t < (r/r_f)K$ and early delivery is valuable when $S_t > (r/r_f)K$. The optimal delivery date **depends on the future path of $S$** ⟹ genuine American-style optionality that must be priced on a lattice (Ch. 13/21), not just by picking the worst point on today's forward curve.

*Illustration:* $S_0 = 1.10$, $r = 5\%$, $r_f = 3\%$, window $[0.5, 1.0]$: $F_0(0.5) = 1.1111$, $F_0(0.75) = 1.1166$, $F_0(1.0) = 1.1222$.
- Company **buying** EUR: bank quotes at least **1.1222** (worst-case date $T_2$) **plus** a premium for the residual optionality (early-delivery boundary $(r/r_f)K = 1.870$ is far away here, so the premium is small).
- Company **selling** EUR: bank quotes at most **1.1111** (worst case $T_1$) minus a premium.
- If the curve could change slope (e.g., $r - r_f$ might change sign) before or during the window, the premium rises.

**(b) Historical-rate rollovers (off-market forwards).** When a contract is "rolled" at a non-market rate, the bank embeds the realized loss in the new delivery price—effectively **lending** the loss to the company (derivation in Q5.27):
$$K_2 = F_0(T_1, T_2) - (S_1 - K_1)e^{r(T_2-T_1)}, \qquad F_0(T_1,T_2) = S_1e^{(r - r_f)(T_2 - T_1)}.$$
*Illustration:* $K_1 = 1.30$, $S_1 = 1.35$, $T_2 - T_1 = 0.5$, $r = 4\%$, $r_f = 2\%$: $F_0 = 1.363568$, loss carried $= 0.05e^{0.02} = 0.051010$, $K_2 = 1.312558$.

Practitioner issues:
- **Credit:** the bank now has an uncollateralized loan of $S_1 - K_1$ to the company → credit charge (CVA, Ch. 9), possibly widening $K_2$ further.
- **Disclosure/governance:** rolling at historical rates **conceals realized losses**; many banks and regulators restrict or prohibit historical-rate rollovers for this reason (they have featured in corporate FX-loss scandals).
- **Accounting & tax:** an off-market forward has non-zero initial fair value, which must be recognized under fair-value accounting (IFRS 9 / ASC 815); deferring a realized loss or gain via a rollover may be challenged for tax purposes.

---

## 18. Complete Worked Solutions to All Practice Questions (5.1–5.27)

### Question 5.1
**Problem:** What is the difference between the forward price and the value of a forward contract?

**Solution:**
- The **forward price** $F_0$ is the delivery price that would make a forward contract negotiated **today** worth exactly zero. It is a *price level* (e.g., \$40.50), quoted for each maturity, and changes continuously with market conditions.
- The **value of a forward contract** $f$ is the mark-to-market worth of an *existing* contract with delivery price $K$:
  $$f = (F_0 - K)e^{-rT}\ \text{(long)}.$$
- At inception $K = F_0$, so $f = 0$. Later $K$ is fixed while $F_0$ moves, so $f$ becomes positive or negative.
- Example: if a contract was struck at $K = 24$ and today's forward price for the same date is $F_0 = 26.28$ with 6 months to go at 10%, the forward price is \$26.28 but the contract is worth $f = \$2.17$ (Example 5.4).

---

### Question 5.2
**Problem:** 6-month forward on a non-dividend-paying stock; $S_0 = \$30$; $r = 5\%$ (continuous). Forward price?

**Solution:**
$$F_0 = S_0e^{rT} = 30e^{0.05\times0.5} = 30e^{0.025} = \mathbf{\$30.76}$$

---

### Question 5.3
**Problem:** Index = 350; $r = 4\%$; $q = 3\%$ (continuous). 4-month futures price?

**Solution:**
$$F_0 = S_0e^{(r-q)T} = 350e^{(0.04-0.03)\times 4/12} = 350e^{0.003333} = \mathbf{351.17}$$

---

### Question 5.4
**Problem:** Why can the futures price of gold be calculated from its spot price and other observable variables whereas the futures price of copper cannot?

**Solution:**
- **Gold is an investment asset:** a large population of holders (central banks, ETFs, investors) hold it *purely for investment*. Both arbitrages work:
  - If $F_0 > (S_0+U)e^{rT}$ (net of lease income): buy gold, store it, short futures.
  - If $F_0 < (S_0+U)e^{rT}$: investors **sell** gold, save storage, invest proceeds, buy futures—ending with the same gold exposure plus a riskless gain.
  
  Hence $F_0 = (S_0+U)e^{rT}$ exactly.
- **Copper is a consumption asset:** it is held mainly by manufacturers who need it as an input. If futures are cheap, they do **not** sell physical copper and buy futures, because a futures contract cannot be used in production (and they value the ability to avoid shortages). Only the cash-and-carry side works, giving the **inequality** $F_0 \le (S_0+U)e^{rT}$. The gap is the unobservable **convenience yield** $y$, so the futures price cannot be pinned down from observable variables alone.

---

### Question 5.5
**Problem:** Explain why a foreign currency can be treated as an asset providing a known yield.

**Solution:**
A holder of foreign currency can invest it to earn the foreign risk-free rate $r_f$. That interest is paid **in the foreign currency**, so its domestic value is proportional to the exchange rate at the time—i.e., the income is a fixed *percentage* of the asset's (domestic-currency) value. That is exactly the definition of a known yield. Hence the asset "one unit of foreign currency" has yield $q = r_f$, and (5.3) becomes interest rate parity $F_0 = S_0e^{(r-r_f)T}$.

---

### Question 5.6
**Problem:** Is the futures price of a stock index greater than or less than the expected future value of the index? Explain.

**Solution:**
**Less than.** From (5.20), $F_0 = E(S_T)e^{(r-k)T}$, where $k$ is the required return on the index portfolio. Stock indices have **positive systematic risk** ($\beta = 1$ for the market), so $k > r$ ⟹ $F_0 < E(S_T)$.

Alternatively: the expected total return on the index is $k > r$; dividends supply $q$, so the expected growth of the index is $k - q > r - q$. Since $F_0 = S_0e^{(r-q)T}$ grows at only $r - q$, it **understates** $E(S_T) = S_0e^{(k-q)T}$. The difference is the equity risk premium.

---

### Question 5.7
**Problem:** 1-year long forward on a non-dividend-paying stock; $S_0 = \$40$; $r = 5\%$.
(a) Forward price and initial value? (b) Six months later, $S = \$45$, $r = 5\%$: forward price and contract value?

**Solution:**
**(a)**
$$F_0 = 40e^{0.05\times1} = \mathbf{\$42.05}, \qquad f = \mathbf{0}\ \text{(delivery price } K = 42.05 \text{ set equal to the forward price)}.$$
**(b)** Six months remain ($T = 0.5$).
$$F_0 = 45e^{0.05\times0.5} = \mathbf{\$46.14}$$
$$f = S_0 - Ke^{-rT} = 45 - 42.05e^{-0.025} = \mathbf{\$3.99}$$
Check with (5.4): $(46.14 - 42.05)e^{-0.025} = 3.99$ ✓.

---

### Question 5.8
**Problem:** $r = 7\%$; dividend yield $3.2\%$; index = 150. 6-month futures price?

**Solution:**
$$F_0 = 150e^{(0.07 - 0.032)\times0.5} = 150e^{0.019} = \mathbf{152.88}$$

---

### Question 5.9
**Problem:** $r = 4\%$. Dividend yield 5% p.a. in February, May, August, November; 2% p.a. in other months. Index on July 31 = 1,300. Futures price for December 31 delivery?

**Solution:**
The contract covers August, September, October, November, December (5 months):

| Month | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|
| Yield | 5% | 2% | 2% | 5% | 2% |

Average yield: $q = \frac{5+2+2+5+2}{5} = 3.2\%$.
$$F_0 = 1{,}300e^{(0.04 - 0.032)\times 5/12} = 1{,}300e^{0.003333} = \mathbf{1{,}304.34}$$

---

### Question 5.10
**Problem:** $r = 6\%$; $q = 4\%$; index = 400; 4-month futures = 405. Arbitrage?

**Solution:**
Theoretical futures price:
$$F_0^* = 400e^{(0.06-0.04)\times4/12} = 400e^{0.006667} = 402.68$$
The actual futures price (405) is **too high** by $405 - 402.68 = 2.32$ index points.

**Arbitrage (index cash-and-carry):**
1. Borrow and buy the stocks underlying the index (cost 400 per unit), reinvesting dividends in the index (so 1 unit grows to $e^{0.04/3}$ units).
2. Short the 4-month futures at 405 (on $e^{qT}$ units).

At maturity, deliver/sell the stocks at the futures price and repay the loan. Profit per index unit ≈ **2.32** (in 4-month money), i.e., $405e^{qT} - 400e^{rT}$. In practice, done through program trading of the index basket.

---

### Question 5.11
**Problem:** Estimate the difference between short-term interest rates in Japan and the United States on May 21, 2020, from Table 5.4.

**Solution:**
Yen futures (USD per 100 yen), prior settlement: June 0.93070, September 0.93200. Futures rise by
$$\frac{0.93200}{0.93070} - 1 = 0.14\% \text{ over 3 months} \;\Longrightarrow\; \approx 4\ln\!\left(\frac{0.93200}{0.93070}\right) = 0.56\% \text{ per year.}$$
By (5.9), $F$ grows with maturity at $r - r_f$, so **Japanese short-term rates were about 0.56% per annum below U.S. rates**. (Using last-trade prices 0.92970 and 0.93125 gives ≈ 0.67%; either way, roughly 0.5–0.7% lower.)

---

### Question 5.12
**Problem:** 2-month rates: Switzerland 1%, U.S. 2% (continuous). Spot CHF = \$1.0500; 2-month futures = \$1.0500. Arbitrage?

**Solution:**
Theoretical futures price:
$$F_0^* = 1.0500e^{(0.02 - 0.01)\times2/12} = \$1.05175$$
The actual futures price (\$1.0500) is **too low** ⟹ buy CHF futures, and create a synthetic short CHF position:
1. Borrow 1 CHF at 1% for 2 months (owe $e^{0.01/6} = 1.001668$ CHF).
2. Convert to \$1.0500 spot; invest at 2% → $1.05e^{0.02/6} = \$1.053506$.
3. Long futures to buy 1.001668 CHF at \$1.0500 → cost \$1.051751.

At maturity: receive \$1.053506, pay \$1.051751 for the CHF needed to repay the loan. **Riskless profit ≈ \$0.00175 per CHF borrowed** (\$1,754 per CHF 1 million).

---

### Question 5.13
**Problem:** Silver spot \$25/oz; storage \$0.24/oz/yr payable quarterly in advance; $r = 5\%$ all maturities. 9-month futures price?

**Solution:**
Quarterly storage = \$0.06, paid at $t = 0$, 0.25, 0.5 (three payments cover the 9 months).
$$U = 0.06 + 0.06e^{-0.05\times0.25} + 0.06e^{-0.05\times0.5} = 0.06 + 0.05925 + 0.05852 = 0.1778$$
$$F_0 = (S_0 + U)e^{rT} = (25 + 0.1778)e^{0.05\times0.75} = \mathbf{\$26.14}$$

---

### Question 5.14
**Problem:** $F_1$, $F_2$ futures (treated as forwards) on the same commodity, maturities $t_1 < t_2$, constant $r$, no storage costs. Prove $F_2 \le F_1e^{r(t_2 - t_1)}$.

**Solution:**
Suppose, for contradiction, that $F_2 > F_1e^{r(t_2-t_1)}$. Consider:
- **Today:** go **long** the $t_1$ contract at $F_1$ and **short** the $t_2$ contract at $F_2$. Cost: 0.
- **At $t_1$:** borrow $F_1$ at rate $r$ for $(t_2 - t_1)$; pay $F_1$ and take delivery of 1 unit of the commodity. Hold it (no storage cost).
- **At $t_2$:** deliver the unit under the short contract, receive $F_2$; repay $F_1e^{r(t_2-t_1)}$.

Profit at $t_2$: $F_2 - F_1e^{r(t_2-t_1)} > 0$ with zero investment and no risk—an arbitrage. Hence
$$\boxed{F_2 \le F_1e^{r(t_2-t_1)}}.$$
**Why only an inequality?** The reverse trade (short the $t_1$ contract, long the $t_2$ contract) requires *delivering* a commodity at $t_1$ that you don't own—possible only by borrowing it or by holders willing to give up their inventory, which fails for consumption commodities (convenience yield). For an investment asset with no income/storage costs, equality would hold.

---

### Question 5.15
**Problem:** A known future foreign-currency **outflow** hedged with a forward has no FX risk; with futures, daily settlement leaves some risk. Explain, and say whether futures or forward is better if the foreign currency (a) falls rapidly, (b) rises rapidly, (c) first rises then falls back, (d) first falls then rises back. Assume forward price = futures price.

**Solution:**
The company must **buy** foreign currency later, so it takes a **long** position. With a forward, the total cost is locked in at $F_0$ (single settlement at $T$). With futures, the gains/losses arrive *daily* and must be **invested or financed** until $T$; the hedge's final value therefore depends on the *path* of the exchange rate and interest earned/paid — this is the residual risk.

| Scenario | Path of long futures P&L | Better choice |
|---|---|---|
| **(a)** FC falls rapidly | Early, large losses → financed at interest until $T$ → extra cost | **Forward** |
| **(b)** FC rises rapidly | Early, large gains → earn interest until $T$ → extra benefit | **Futures** |
| **(c)** Rises then falls back to start | Gains first (earn interest), then reversed; net settlement ≈ 0 but interest earned on interim gains | **Futures** (slightly) |
| **(d)** Falls then rises back to start | Losses first (pay interest to finance), then reversed; net ≈ 0 but interest cost incurred | **Forward** (slightly) |

---

### Question 5.16
**Problem:** It is sometimes argued that a forward exchange rate is an unbiased predictor of future exchange rates. Under what circumstances is this so?

**Solution:**
From (5.20), $F_0 = E(S_T)e^{(r-k)T}$. The forward rate is unbiased, $F_0 = E(S_T)$, if and only if $k = r$—i.e., the foreign currency has **zero systematic risk** (its return is uncorrelated with the return on the overall market/wealth portfolio). If the foreign currency has positive systematic risk ($k > r$), the forward rate *understates* the expected future spot rate; with negative systematic risk it *overstates* it. (Empirically, forward rates are poor predictors—"forward premium puzzle"—suggesting time-varying risk premia.)

---

### Question 5.17
**Problem:** Show that the growth rate in an index futures price equals the excess return on the underlying portfolio over the risk-free rate. Assume $r$ and $q$ constant.

**Solution:**
At time $t$, with maturity $T$:
$$F_t = S_te^{(r-q)(T-t)}.$$
Over a short interval $dt$ (with $T$ fixed), the proportional change is
$$\frac{dF_t}{F_t} = \frac{dS_t}{S_t} - (r - q)\,dt.$$
Let $\mu$ be the expected **total** return on the portfolio (capital gain + dividends). The expected capital gain is $(\mu - q)\,dt$. Therefore
$$\mathbb{E}\!\left[\frac{dF_t}{F_t}\right] = (\mu - q)\,dt - (r - q)\,dt = (\mu - r)\,dt.$$
So the expected growth rate of the futures price equals $\mu - r$, **the excess return of the index portfolio over the risk-free rate**. (Indeed, realized: $\ln(F_{t+\Delta}/F_t) = \ln(S_{t+\Delta}/S_t) + q\Delta - r\Delta$ = realized total log-return minus $r\Delta$.) This is why a long futures position plus cash is equivalent to holding the index.

---

### Question 5.18
**Problem:** Explain the expected price of a commodity on a future date. Crude oil futures decline with maturity at 2% per year. Speculators tend to be short, hedgers long. What does Keynes–Hicks imply about the expected future price of oil?

**Solution:**
- **Expected price:** the market's average (consensus) opinion today about the spot price on that date, $E(S_T)$—a *forecast*, which is in general different from the futures price because the futures price also embeds risk compensation.
- **Keynes–Hicks:** speculators must be compensated for risk—they expect a profit on average. Speculators are **short**, so they profit if futures fall toward the spot at maturity ⟹ $F_0 > E(S_T)$. Hedgers (long) accept an expected loss.
- **Implication:** for each maturity, the expected future spot price is **below** the futures price. Since futures decline at 2% per year with maturity, the expected future price of oil declines **at more than 2% per year** relative to today's price: $E(S_T) < F_0(T) = F_0(0)e^{-0.02T}$.

---

### Question 5.19
**Problem:** The Value Line Index (before March 9, 1988) used the **geometric average** of daily price changes of 1,600+ equally weighted stocks. Does (5.8) correctly relate futures and cash prices? If not, does it overstate or understate the futures price?

**Solution:**
**No.** Equation (5.8) requires the index to be the value of a tradable portfolio (an investment asset). A geometric-average index is **not** the value of any portfolio: by the AM–GM inequality, the geometric average of price relatives is always ≤ the arithmetic average, so the index grows **more slowly** than the value of an equally weighted portfolio of the same stocks (by roughly $\tfrac12\sigma^2$ of the cross-sectional dispersion per period). Because the index tends to grow less than the cost-of-carry rate $r - q$ that (5.8) assumes, arbitrageurs cannot hold a portfolio that tracks it, and the true futures price is **lower** than $S_0e^{(r-q)T}$. Hence **(5.8) overstates the futures price.**

---

### Question 5.20
**Problem:** A U.S. company hedges AUD exposure at time $t$ with CME futures maturing at $T > t$; $r$ (USD) and $r_f$ (AUD) constant.
(a) Show the optimal hedge ratio is $e^{(r_f - r)(T-t)}$, ignoring daily settlement.
(b) Show that when $t$ is 1 day the optimal hedge ratio is almost exactly $S_0/F_0$.
(c) Show the company can account for daily settlement on a longer hedge by keeping the hedge ratio equal to spot/futures.

**Solution:**
**(a)** By interest rate parity, at time $t$ the futures price for maturity $T$ is
$$F_t = S_te^{(r - r_f)(T-t)}.$$
The exposure changes by $\Delta S_t$ per AUD; the futures price changes by $\Delta F_t = e^{(r-r_f)(T-t)}\Delta S_t$ (perfectly correlated, deterministic factor). To neutralize, choose $h$ with $h\,\Delta F_t = \Delta S_t$:
$$h^* = \frac{\Delta S_t}{\Delta F_t} = e^{(r_f - r)(T-t)}.$$
(In Chapter 3 terms, $\rho = 1$ and $\sigma_S/\sigma_F = e^{(r_f-r)(T-t)}$.)

**(b)** If $t$ = 1 day ≈ 0, then $h^* \approx e^{(r_f - r)T}$. Since $F_0 = S_0e^{(r-r_f)T}$,
$$h^* \approx e^{-(r-r_f)T} = \frac{S_0}{F_0}.$$

**(c)** With daily settlement, a hedge lasting many days can be viewed as a sequence of one-day hedges. For the day starting at time $\tau$, the optimal ratio from (b) is $S_\tau/F_\tau$ (the futures position's gain is realized at the end of that day, matching the 1-day horizon). So the company should **rebalance daily** so the hedge ratio always equals current spot ÷ current futures price. This is the **tailing the hedge** adjustment of Chapter 3 ($N^* = h^*V_A/V_F$).

---

### Question 5.21
**Problem:** What is the cost of carry for (a) a non-dividend-paying stock, (b) a stock index, (c) a commodity with storage costs, (d) a foreign currency?

**Solution:**
| Asset | Cost of carry $c$ |
|---|---|
| (a) Non-dividend-paying stock | $r$ |
| (b) Stock index | $r - q$ ($q$ = dividend yield) |
| (c) Commodity with storage costs | $r + u$ ($u$ = storage cost as proportion of price; $r - q + u$ if it also yields $q$, e.g., lease income) |
| (d) Foreign currency | $r - r_f$ |

---

### Question 5.22
**Problem:** Spot CHF = 1.0404 \$/CHF; $r_{\$} = 0.25\%$, $r_{\text{CHF}} = 0\%$ (continuous). 3-month forward = 1.0300. Arbitrage? What if forward = 1.0500?

**Solution:**
Theoretical 3-month forward:
$$F_0^* = 1.0404e^{(0.0025 - 0)\times0.25} = 1.04105$$

**Forward 1.0300 (too low) → buy CHF forward, synthetic short CHF:**
1. Borrow CHF 1 at 0% (repay CHF 1).
2. Sell for \$1.0404 spot; invest at 0.25% → $1.0404e^{0.000625} = \$1.04105$.
3. Long forward to buy CHF 1 at \$1.0300.

At 3 months: receive \$1.04105, pay \$1.0300 for CHF 1, repay CHF loan. **Profit ≈ \$0.01105 per CHF** (\$11,050 per CHF 1 million).

**Forward 1.0500 (too high) → sell CHF forward, synthetic long CHF:**
1. Borrow \$1.0404 at 0.25% (owe \$1.04105).
2. Buy CHF 1 spot; invest at 0% (still CHF 1).
3. Short forward to sell CHF 1 at \$1.0500.

At 3 months: receive \$1.0500, repay \$1.04105. **Profit ≈ \$0.00895 per CHF** (\$8,950 per CHF 1 million).

---

### Question 5.23
**Problem:** Index = 1,200. 3-month: $r = 3\%$, $q = 1.2\%$. 6-month: $r = 3.5\%$, $q = 1\%$. Futures prices?

**Solution:**
$$F_{0.25} = 1{,}200e^{(0.03 - 0.012)\times0.25} = 1{,}200e^{0.0045} = \mathbf{1{,}205.41}$$
$$F_{0.5} = 1{,}200e^{(0.035 - 0.010)\times0.5} = 1{,}200e^{0.0125} = \mathbf{1{,}215.09}$$
(Each maturity uses its own zero rate and average dividend yield.)

---

### Question 5.24
**Problem:** Spot = 1.2000 \$/€; 6-month forward = 1.1950; 6-month USD rate = 1% (continuous). Estimate the 6-month euro rate.

**Solution:**
From $F_0 = S_0e^{(r-r_f)T}$:
$$r_f = r - \frac{1}{T}\ln\frac{F_0}{S_0} = 0.01 - \frac{1}{0.5}\ln\frac{1.1950}{1.2000} = 0.01 + 0.008351 = \mathbf{1.835\%}$$
per annum (continuous). The forward is below spot, so the euro rate exceeds the USD rate.

---

### Question 5.25
**Problem:** Oil spot \$50/bbl; storage \$3/bbl for one year payable at year-end; $r = 5\%$. Upper bound for the 1-year futures price?

**Solution:**
Oil is a consumption asset, so only the cash-and-carry bound applies:
$$U = 3e^{-0.05} = 2.854, \qquad F_0 \le (S_0 + U)e^{rT} = (50 + 2.854)e^{0.05} = 50e^{0.05} + 3 = \mathbf{\$55.56}$$
If $F_0 > 55.56$: borrow \$50, buy oil, store it (pay \$3 at year-end), short futures → riskless profit. No lower bound exists because users won't sell physical inventory to buy futures (convenience yield).

---

### Question 5.26
**Problem:** A company uncertain about the exact date it will pay or receive a foreign currency wants a forward specifying a **period** during which delivery can be made, with the company choosing the exact date. As the bank, how would you price it?

**Solution:**
The company holds a **timing option**; the bank must assume the company will choose the date that is **worst for the bank** and price accordingly.

1. **Compute the forward curve** across the window $[T_1, T_2]$: $F_0(\tau) = S_0e^{(r - r_f)\tau}$.
2. **Company buys foreign currency (bank sells):** the company prefers the date where the forward price is **highest** (it is buying at a fixed $K$ an asset worth most then). Bank quotes $K = \max_{\tau\in[T_1,T_2]} F_0(\tau)$:
   - $r > r_f$ (upward curve): use $F_0(T_2)$.
   - $r < r_f$ (downward curve): use $F_0(T_1)$.
3. **Company sells foreign currency (bank buys):** bank quotes $K = \min_{\tau} F_0(\tau)$: $F_0(T_1)$ if $r > r_f$, $F_0(T_2)$ if $r < r_f$.
4. **Add a premium for residual optionality:** rates can change during the life of the contract (the slope can flip), and the optimal delivery date depends on the future path of $S$ (see §17.6), so a precise price requires an American-style valuation on a lattice. Credit and operational costs are also charged.

*Example:* $S_0 = 1.10$ \$/€, $r = 5\%$, $r_f = 3\%$, window 6–12 months: $F_0(0.5) = 1.1111$, $F_0(1) = 1.1222$. A company buying € would be quoted ≈ **1.1222** (+ premium); a company selling € ≈ **1.1111** (− premium).

---

### Question 5.27
**Problem:** A company has a forward to **sell** foreign currency for $K_1$ at $T_1$. At $T_1$ the exchange rate is $S_1 \,(> K_1)$. The company asks to roll forward to $T_2\,(> T_1)$ rather than settle; the bank agrees to a new delivery price $K_2$. How should $K_2$ be calculated?

**Solution:**
**Value at $T_1$ of the original contract to the company:** it must sell at $K_1$ currency worth $S_1$, so it has a loss of $S_1 - K_1 > 0$ (per unit), owed to the bank now.

**Fair roll:** the new contract (sell at $K_2$ at $T_2$) must have a value to the company, at $T_1$, equal to $-(S_1 - K_1)$, so the bank is indifferent between settlement and rolling. With $F_1 = S_1e^{(r - r_f)(T_2 - T_1)}$ the forward price at $T_1$ for delivery at $T_2$, the value of a short forward at $K_2$ is $(K_2 - F_1)e^{-r(T_2-T_1)}$:
$$(K_2 - F_1)e^{-r(T_2 - T_1)} = -(S_1 - K_1)$$
$$\boxed{K_2 = S_1e^{(r - r_f)(T_2 - T_1)} - (S_1 - K_1)e^{r(T_2 - T_1)}}$$
Interpretation: $K_2$ is the market forward rate **minus the rolled-up loss** (the bank effectively lends the company $S_1 - K_1$ at rate $r$ until $T_2$). In practice the bank charges a higher rate than $r$ (to reflect the company's credit risk), lowering $K_2$ further.

*Numerical illustration:* $K_1 = 1.30$, $S_1 = 1.35$, $T_2 - T_1 = 0.5$, $r = 4\%$, $r_f = 2\%$:
$$F_1 = 1.35e^{0.01} = 1.363568, \quad K_2 = 1.363568 - 0.05e^{0.02} = 1.363568 - 0.051010 = \mathbf{1.312558}.$$
Check: $(1.312558 - 1.363568)e^{-0.02} = -0.0500$ ✓. (Such **historical-rate rollovers** can hide losses and are restricted by many banks/regulators—see §17.6.)

---

## 19. Mastery Checklist & Self-Test Synthesis

Before moving to **Chapter 6 (Interest Rate Futures)**, make sure you can do all of the following from first principles:

1. **Classification:** Explain why gold/silver are investment assets but copper/oil/corn are consumption assets, and why this single distinction converts an *equality* into an *inequality*.
2. **Arbitrage tables:** Write out the full $t=0$ / income-date / $t=T$ cash-flow tables for cash-and-carry and reverse cash-and-carry in each case (no income, known income $I$, known yield $q$, currency, storage $U$/$u$)—and show that both legs net to zero at $t=0$.
3. **Short selling:** Describe borrowing, recall/squeeze risk, payment of dividends to the lender, margin, rebates/specialness, and the uptick/alternative-uptick rules—and explain why existing pure-investment holders make shorting unnecessary for the theory.
4. **Valuation:** Distinguish $F_0$, $K$, $f$; derive $f = (F_0 - K)e^{-rT}$ by the offsetting-forward argument; explain Business Snapshot 5.2 (\$4,000 vs. \$3,900).
5. **Forwards vs. futures:** Reproduce the rolling-futures proof for constant $r$; state the sign of the difference under correlated stochastic rates; derive $F_0 - G_0 = \operatorname{Cov}_{\mathbb{Q}^T}(S_T, B_T)/\mathbb{E}_{\mathbb{Q}^T}[B_T]$.
6. **Indices & quantos:** Price index futures with an average dividend yield; explain index arbitrage, October 1987, and why CME's Nikkei contract isn't an investment-asset forward (quanto drift $-\rho\sigma_S\sigma_Q$).
7. **Currencies:** Prove covered interest parity; execute both arbitrages of Example 5.6; read rate differentials off a futures curve; explain modern CIP deviations (cross-currency basis, balance-sheet costs).
8. **Commodities:** Compute $U$ for discrete storage payments; back out convenience yield; link $y$ to inventories, backwardation, and the Samuelson effect.
9. **Cost of carry & delivery options:** Tabulate $c$ for every asset class; decide whether the short delivers early or late from the slope of the futures curve; explain why delivery options depress futures prices.
10. **Expected spot prices:** Derive $F_0 = E(S_T)e^{(r-k)T}$; fill in Table 5.5; distinguish Keynes–Hicks normal backwardation/contango (vs. $E(S_T)$) from trader usage (vs. $S_0$).
11. **Kidder Peabody:** Explain why a forward premium over spot is financing cost, not profit—and how rolling hid the cost.
