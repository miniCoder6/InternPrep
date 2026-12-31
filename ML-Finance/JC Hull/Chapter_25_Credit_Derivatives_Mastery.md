# Chapter 25: Credit Derivatives — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 25 (pp. 587–613)

> **Chapter Thesis:** Credit derivatives separate the *credit risk* of a borrower from the *funding* of its debt. A single-name CDS needs only one curve, the risk-neutral survival probability $S(t)$, and is priced by setting the premium leg equal to the protection leg. A basket or CDO tranche also needs the **joint** distribution of defaults, and that is where the one-factor Gaussian copula, implied correlation and all of their problems enter.

---

## Table of Contents

1. [Big Picture, Notation & Equation Map](#1-big-picture-notation--equation-map)
2. [Section 25.1 — Credit Default Swaps](#2-section-251--credit-default-swaps)
3. [Section 25.2 — Valuation of Credit Default Swaps](#3-section-252--valuation-of-credit-default-swaps)
4. [Section 25.3 — Credit Indices](#4-section-253--credit-indices)
5. [Section 25.4 — The Use of Fixed Coupons](#5-section-254--the-use-of-fixed-coupons)
6. [Section 25.5 — CDS Forwards and Options](#6-section-255--cds-forwards-and-options)
7. [Section 25.6 — Basket Credit Default Swaps](#7-section-256--basket-credit-default-swaps)
8. [Section 25.7 — Total Return Swaps](#8-section-257--total-return-swaps)
9. [Section 25.8 — Collateralized Debt Obligations](#9-section-258--collateralized-debt-obligations)
10. [Section 25.9 — Role of Correlation in a Basket CDS and CDO](#10-section-259--role-of-correlation-in-a-basket-cds-and-cdo)
11. [Section 25.10 — Valuation of a Synthetic CDO](#11-section-2510--valuation-of-a-synthetic-cdo)
12. [Section 25.11 — Alternatives to the Standard Market Model](#12-section-2511--alternatives-to-the-standard-market-model)
13. [Advanced Quantitative Extensions & Practitioner Topics](#13-advanced-quantitative-extensions--practitioner-topics)
14. [Complete Worked Solutions to All Practice Questions (25.1–25.30)](#14-complete-worked-solutions-to-all-practice-questions-2512530)
15. [Python Toolkit](#15-python-toolkit)
16. [Formula Sheet, Pitfalls & Mastery Checklist](#16-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture, Notation & Equation Map

### 1.1 The Market in Three Numbers

| Date | Notional principal outstanding | What was happening |
|---|---|---|
| 2000 | about $\$800$ billion | Early OTC market, started in the late 1990s |
| 2007 | about $\$50$ trillion | Peak, at the start of the financial crisis |
| December 2019 | about $\$7.5$ trillion | After the crisis, following a long decline |

Banks have historically been the biggest **buyers** of protection and insurance companies the biggest **sellers**.

### 1.2 Product Map

```
                              CREDIT DERIVATIVES
                                      |
             +------------------------+------------------------+
             |                                                 |
        SINGLE-NAME                                       MULTI-NAME
   (needs one survival curve)                   (needs the JOINT default law,
             |                                   except for the index itself)
   +---------+----------+                                      |
   |         |          |                  +---------+---------+----------+
  CDS     Binary     Forward CDS /       Index     kth-to-   Cash      Synthetic CDO /
          CDS        CDS option          (CDX,     default   CDO       standard tranche
                                          iTraxx)  basket
             \_________ Total return swap: single bond or whole portfolio _________/
```

### 1.3 Notation

| Symbol | Meaning |
|---|---|
| $\lambda$ | Risk-neutral hazard rate (default intensity) |
| $S(t)=e^{-\lambda t}$ | **Survival** probability to time $t$ |
| $Q(t)=1-S(t)$ | Cumulative **default** probability. This is Hull's use of $Q$ in eq. (25.6); many papers use $Q$ for survival |
| $R$ | Recovery rate, as a fraction of face value |
| $r$, $v(t)=e^{-rt}$ | Risk-free rate and discount factor |
| $s$, $c$ | CDS spread and fixed coupon |
| $A,\ B,\ C$ | PV of regular payments and accrual payments per unit of spread, and PV of payoffs |
| $\rho$, $F$ | Copula correlation and common factor |
| $a_L,\ a_H$ | Tranche attachment and detachment points |
| $N(\cdot)$ | Cumulative standard normal distribution |

### 1.4 Concordance: What Hull's Numbers Refer To
The 11th edition numbers its Chapter 25 equations only from Section 25.10 onward. The bond-spread relationship and the single-name CDS formulas are unnumbered in the book.

| Hull reference | Content | In this guide |
|---|---|---|
| Tables 25.1–25.4 | 5-year CDS valuation at $\lambda=2\%$ | [3.1](#31-the-worked-example-tables-251254) |
| Table 25.5 | **Binary** CDS payoff | [3.5](#35-binary-cds-table-255) |
| Table 25.6 | iTraxx Europe tranche quotes, 2007–2009 | [9.4](#94-standard-tranches-and-table-256) |
| Table 25.7 | Workings for the CDO tranche in Example 25.2 | [11.4](#114-example-252-the-36-itraxx-tranche-table-257) |
| Table 25.8 | Compound and base correlations | [11.6](#116-implied-correlation-compound-and-base-table-258) |
| Figures 25.1, 25.2, 25.3 | CDS; total return swap; PV of expected loss on the $0$–$X\%$ tranche | 2.1, 8.1, 11.7 |
| Eqs. (25.1)–(25.4) | Tranche legs $A$, $C$, $B$ and breakeven spread | 11.1 |
| Eqs. (25.5)–(25.7) | Conditional default probability, $Q(t)$, binomial | 11.2 |
| Eqs. (25.8)–(25.12) | Conditional tranche principal and legs, Gaussian quadrature | 11.3 |

> **Precision note.** All results below were computed at full precision, then rounded. Hull's intermediate table entries are rounded to four decimals, so adding them up by hand can differ in the last digit.

---

## 2. Section 25.1 — Credit Default Swaps

### 2.1 Mechanics (Figure 25.1)

```
                    90 basis points per year (quarterly, in arrears)
   +--------------------+ -----------------------------------> +--------------------+
   | Protection BUYER   |                                       | Protection SELLER  |
   | (short credit)     | <----------------------------------- | (long credit)      |
   +--------------------+   (1 - R) x notional, only if the     +--------------------+
                            reference entity has a credit event
```

- **Reference entity:** the company or country whose default is insured.
- **Credit event:** a default by the reference entity, as defined in the contract.
- **Notional principal:** the total face value of bonds that can be sold to the seller for par.
- **CDS spread:** the total paid per year as a percentage of notional.

**Hull's example.** A 5-year CDS starts on March 20, 2020, with notional $\$100$ million and a spread of $90$ bp paid quarterly in arrears.

| Event | Cash flow |
|---|---|
| No default: June 20, 2020 and every quarter to March 20, 2025 | Buyer pays $0.00225\times\$100{,}000{,}000=\mathbf{\$225{,}000}$ (slightly different in practice because of day counts) |
| Credit event May 20, 2023: final accrual (2 months) | Buyer pays about $0.0090\times\frac{2}{12}\times\$100\text{m}=\mathbf{\$150{,}000}$ |
| Credit event: payoff, with the bond worth $\$35$ per $\$100$ | Seller pays $(1-0.35)\times\$100\text{m}=\mathbf{\$65\text{ million}}$ |

**Payoff formula.** With notional $L$ and recovery rate $R$:
$$\boxed{\text{CDS payoff}=L(1-R)}$$

**Reading a dealer quote.** A quote of bid $250$, ask $260$ bp means the dealer *buys* protection at $250$ bp and *sells* protection at $260$ bp.

### 2.2 Dates and Maturities
- Contracts usually mature on **March 20, June 20, September 20 or December 20**. Five years is the most popular maturity; 1, 2, 3, 7 and 10 years also trade.
- Hull's example: 5-year protection requested on November 18, 2021 would probably last until December 20, 2026. The first payment, on December 20, 2021, covers November 18 to December 20.
- If the first standard date is less than one month away, the first payment is typically made on the *second* standard date (Hull's footnote 3).

> **Practitioner note.** That stub-period description is the traditional convention. Since the 2009 standardization, contracts pay a **full first coupon** and the seller rebates the accrued part up front. See [13.2](#132-the-isda-standard-model-clean-versus-dirty-upfront-and-cs01).

### 2.3 Credit Events

| Event | Meaning | Comments |
|---|---|---|
| **Failure to pay** | A payment is missed when due (beyond any grace period and threshold) | Core event everywhere |
| **Bankruptcy** | Insolvency or a formal filing | Core event for corporations |
| **Restructuring** | Terms of the debt are changed to the detriment of holders | Sometimes excluded in North America, as Hull notes |

Restructuring is troublesome because the bonds do not all collapse to one recovery value. Long-dated, low-coupon bonds can trade far below short-dated ones, so the buyer's delivery option becomes very valuable. Sovereign contracts also typically cover repudiation or moratorium.

### 2.4 Physical versus Cash Settlement, and the ISDA Auction

| | Physical settlement | Cash settlement (now usual) |
|---|---|---|
| **Buyer delivers** | Eligible bonds with face value $L$ | Nothing |
| **Seller pays** | $L$ in cash | $L(1-R)$, with $R$ set by auction |
| **Problem** | If CDS notional exceeds the bonds outstanding, there is a scramble for bonds (a *squeeze*) | Needs a credible price for defaulted debt |

**How the auction works (industry practice beyond the text):**
1. **First stage.** Dealers submit two-way prices for deliverable bonds. Crossing quotes are removed and the best half of the rest are averaged to give the *initial market midpoint*. Dealers also submit physical settlement requests, which net to an **open interest** to buy or sell bonds.
2. **Second stage.** A Dutch auction fills that open interest with limit orders. The clearing price is the **final price**, and it settles every contract covered by the auction.
3. **Replication.** A buyer who holds bonds can request physical settlement and sell them at the final price $R$. The bond proceeds $R$ plus the CDS payoff $1-R$ come to par, exactly as with physical settlement.

> **Lehman, September 2008 (Business Snapshot 25.2).** There were about $\$400$ billion of CDS contracts against $\$155$ billion of debt, so universal physical settlement was impossible. The payout was $91.375\%$ of principal, which means the auction set $R=100\%-91.375\%=\mathbf{8.625\%}$.

### 2.5 The Cheapest-to-Deliver Bond Option
Usually several bonds of the same seniority are deliverable, and they need not trade at the same price after default. Hull gives two reasons:
1. The claim in default is typically face value **plus accrued interest**, so bonds with high accrued interest tend to be worth more.
2. The market may expect some bondholders to fare better than others in a reorganization.

The buyer delivers the cheapest one, so with deliverable recoveries $R_1,\dots,R_m$:
$$\text{Payoff}=L\left(1-\min_i R_i\right)\ \ge\ L(1-R_j)\quad\text{for the bond } j \text{ the investor owns}$$
**Example.** With deliverables at $35$, $38$ and $42$, the holder of the $42$ bond loses $58$ but receives $65$. The option is worth $7$ points in that scenario. It pushes CDS spreads up relative to bond spreads.

### 2.6 CDS Spreads and Bond Yields
Buy a 5-year par bond yielding $7\%$ and buy 5-year protection at $200$ bp:
$$\underbrace{7\%}_{\text{bond yield}}-\underbrace{2\%}_{\text{CDS}}=\mathbf{5\%}\ \text{(approximately risk-free)}$$
If the bond defaults, it is exchanged for par, which can then be invested at the risk-free rate. The arbitrage argument is therefore:
$$\boxed{s\approx y-r}$$

| Situation | Trade |
|---|---|
| $y-r$ markedly **more** than $s$ | Buy the bond, buy protection: earn more than the risk-free rate |
| $y-r$ markedly **less** than $s$ | Short the bond, sell protection: borrow at less than the risk-free rate |

$$\text{CDS–bond basis}=\text{CDS spread}-\text{Bond yield spread}$$
The bond yield spread has traditionally been measured against the LIBOR/swap rate. The basis should be near zero. In fact it tended to be positive before 2007 and negative in 2007–2009, and since then its sign has depended on the reference entity. Section [13.3](#133-the-cdsbond-basis) explains why.

**Why the relationship is only approximate:** the bond may not trade at par; the CDS excludes the bond's accrued coupon; par recovered early must be reinvested at an uncertain rate; the protection seller may itself default; and both the bond purchase and any short sale must be financed.

### 2.7 Business Snapshots

**25.1 — Who Bears the Credit Risk?** After regulatory capital, the average return on loans is often unattractive to banks. They moved credit risk off their balance sheets with asset-backed securities and credit derivatives. The institution bearing the risk is therefore often not the one that did the credit checks. The crisis that began in 2007 showed that this is not always good for the health of the financial system.

**25.2 — The CDS Market.** Four points matter:

| Point | Explanation |
|---|---|
| **Not quite insurance** | The buyer does not have to own the underlying asset, so CDS volume can exceed the debt outstanding |
| **Systemic risk** | One failure can cascade through CDS counterparties. AIG sold protection on AAA-rated mortgage tranches and had to be bailed out |
| **Transparency** | CDSs kept trading in 2007–2008 because they are simple, while many securitization products stopped |
| **Asymmetric information** | A bank that lends to and advises a company may know more about its default risk than others do. That is not true of interest rates or FX |

---

## 3. Section 25.2 — Valuation of Credit Default Swaps

### 3.1 The Worked Example (Tables 25.1–25.4)

**Inputs:** 5 years, $\lambda=2\%$, $r=5\%$ (continuous), $R=40\%$, annual payments in arrears, defaults only at mid-year, notional $\$1$.

**Table 25.1: survival and unconditional default probabilities**
$$S(t)=e^{-0.02t},\qquad q_i=S(t_{i-1})-S(t_i)$$

| Year | Survival to year end | Default during year |
|---:|---:|---:|
| 1 | 0.9802 | 0.0198 |
| 2 | 0.9608 | 0.0194 |
| 3 | 0.9418 | 0.0190 |
| 4 | 0.9231 | 0.0186 |
| 5 | 0.9048 | 0.0183 |

> **Conditional versus unconditional.** The probability of default *during year 3 seen today* is $0.9608-0.9418=0.0190$. The probability *conditional on surviving to year 2* is $1-e^{-0.02}=0.0198$, the same every year. CDS valuation uses the unconditional figures.

**Table 25.2: PV of regular payments** (payment $s$ at each year end if the company survives)

| Time | Survival | Expected payment | Discount factor | PV |
|---:|---:|---:|---:|---:|
| 1 | 0.9802 | $0.9802s$ | 0.9512 | $0.9324s$ |
| 2 | 0.9608 | $0.9608s$ | 0.9048 | $0.8694s$ |
| 3 | 0.9418 | $0.9418s$ | 0.8607 | $0.8106s$ |
| 4 | 0.9231 | $0.9231s$ | 0.8187 | $0.7558s$ |
| 5 | 0.9048 | $0.9048s$ | 0.7788 | $0.7047s$ |
| **Total** | | | | $\mathbf{4.0728s}$ |

**Table 25.3: PV of expected payoff** (payoff $1-R=0.6$ at mid-year)

| Time | Default prob. | Expected payoff | Discount factor | PV |
|---:|---:|---:|---:|---:|
| 0.5 | 0.0198 | 0.0119 | 0.9753 | 0.0116 |
| 1.5 | 0.0194 | 0.0116 | 0.9277 | 0.0108 |
| 2.5 | 0.0190 | 0.0114 | 0.8825 | 0.0101 |
| 3.5 | 0.0186 | 0.0112 | 0.8395 | 0.0094 |
| 4.5 | 0.0183 | 0.0110 | 0.7985 | 0.0088 |
| **Total** | | | | **0.0506** |

**Table 25.4: PV of accrual payment** (half a year's spread, $0.5s$, owed at default)

| Time | Default prob. | Expected accrual | Discount factor | PV |
|---:|---:|---:|---:|---:|
| 0.5 | 0.0198 | $0.0099s$ | 0.9753 | $0.0097s$ |
| 1.5 | 0.0194 | $0.0097s$ | 0.9277 | $0.0090s$ |
| 2.5 | 0.0190 | $0.0095s$ | 0.8825 | $0.0084s$ |
| 3.5 | 0.0186 | $0.0093s$ | 0.8395 | $0.0078s$ |
| 4.5 | 0.0183 | $0.0091s$ | 0.7985 | $0.0073s$ |
| **Total** | | | | $\mathbf{0.0422s}$ |

**Breakeven spread:**
$$(4.0728+0.0422)s=4.1150s=0.0506\quad\Longrightarrow\quad s=\mathbf{0.0123}=\mathbf{123\text{ bp per year}}$$

### 3.2 The General Formula
With payment dates $t_1,\dots,t_n$ and defaults at interval midpoints $\bar t_i=\tfrac12(t_{i-1}+t_i)$:
$$A=\sum_{i}(t_i-t_{i-1})S(t_i)v(t_i),\qquad B=\sum_i\tfrac12(t_i-t_{i-1})\left[S(t_{i-1})-S(t_i)\right]v(\bar t_i)$$
$$C=(1-R)\sum_i\left[S(t_{i-1})-S(t_i)\right]v(\bar t_i),\qquad \boxed{s=\frac{C}{A+B}}$$

> **Watch the sign.** The two premium legs are *added together* and set equal to the payoff leg. The contract is worth $C-s(A+B)$ to the buyer, and that is zero at the par spread.

**Quick check with the credit triangle:** $s\approx(1-R)\lambda=0.6\times2\%=120$ bp. The answer is $123$ bp rather than $120$ because annual payments in arrears are worth less to the seller than a continuous premium. The gap closes as payments become more frequent:

| Payments per year | 1 | 2 | 4 | 12 | 365 |
|---|---:|---:|---:|---:|---:|
| Spread (bp) | 123.00 | 121.50 | 120.75 | 120.25 | 120.01 |

### 3.3 Marking to Market
Suppose the same contract had been negotiated earlier at $150$ bp:

| | PV |
|---|---:|
| Payments: $4.1150\times0.0150$ | 0.0617 |
| Payoff | 0.0506 |
| **Value to the seller** | $\mathbf{+0.0111}$ |
| **Value to the buyer** | $\mathbf{-0.0111}$ |

**Shortcut.** Since $C=s_{\text{mkt}}(A+B)$, the value to a buyer paying $s_0$ is
$$V_{\text{buyer}}=(s_{\text{mkt}}-s_0)\times(A+B)=(0.0123-0.0150)\times4.1150=-0.0111$$
The factor $A+B$ is the **risky annuity**, also called risky duration or RPV01.

### 3.4 Implying Hazard Rates from CDS Spreads
Default probabilities must be **risk-neutral**. They can come from bond prices (Chapter 24) or be implied from CDS quotes, just as volatilities are implied from option prices. If the 5-year spread is $100$ bp instead of $123$ bp, solving $s(\lambda)=0.0100$ numerically gives
$$\lambda=\mathbf{1.63\%}\text{ per year}$$

**Bootstrapping a term structure.** With quotes at several maturities, use a piecewise-constant hazard rate and solve one maturity at a time. Each step keeps the earlier hazard rates fixed. The example uses $R=40\%$, $r=4\%$ and quarterly payments:

| Maturity (years) | Quote (bp) | Average hazard $s/(1-R)$ | Bootstrapped hazard for the new segment | Survival to maturity |
|---:|---:|---:|---:|---:|
| 1 | 50 | 0.833% | 0.829% | 0.9917 |
| 3 | 80 | 1.333% | 1.596% | 0.9606 |
| 5 | 110 | 1.833% | 2.691% | 0.9102 |
| 7 | 125 | 2.083% | 2.854% | 0.8597 |
| 10 | 135 | 2.250% | 2.781% | 0.7909 |

The *forward* hazard rate rises much faster than the average, in the same way that forward rates exceed zero rates on an upward-sloping curve. If the quotes fall too steeply with maturity, a segment's hazard rate goes negative. That signals an arbitrage or a data error.

### 3.5 Binary CDS (Table 25.5)
A binary CDS pays a fixed $\$1$ instead of $1-R$. Only the payoff leg changes:

| Time | 0.5 | 1.5 | 2.5 | 3.5 | 4.5 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Default probability | 0.0198 | 0.0194 | 0.0190 | 0.0186 | 0.0183 | |
| PV of $\$1$ payoff | 0.0193 | 0.0180 | 0.0168 | 0.0157 | 0.0146 | **0.0844** |

$$4.1150s=0.0844\quad\Longrightarrow\quad s=0.0205=\mathbf{205\text{ bp}}$$
The regular spread is $(1-R)$ times this: $0.6\times205=123$ bp.

### 3.6 How Important Is the Recovery Rate?
Not very, **provided the same $R$ is used to imply the hazard rate and to value the contract**. Implied default probabilities are proportional to $1/(1-R)$ and payoffs to $1-R$, so the two effects nearly cancel. The table calibrates to a $100$ bp market spread and then values an old $150$ bp contract for the buyer:

| $R$ | Implied $\lambda$ | Value of 150 bp contract to buyer |
|---:|---:|---:|
| 20% | 1.219% | $-0.02096$ |
| 40% | 1.626% | $-0.02076$ |
| 60% | 2.439% | $-0.02036$ |

The hazard rate doubles, but the value moves by only $3\%$. The argument **fails for binary CDSs**, whose payoff does not depend on $R$. Hence a pair of regular and binary spreads identifies both $R$ and $\lambda$ (see Question 25.25). It also fails for distressed names quoted up front, where recovery matters directly.

---

## 4. Section 25.3 — Credit Indices

### 4.1 The Two Main Indices

| | **CDX NA IG** | **iTraxx Europe** |
|---|---|---|
| Portfolio | 125 investment-grade companies in North America | 125 investment-grade names in Europe |
| Updated ("rolled") | March 20 and September 20 | March 20 and September 20 |
| Series defined September 20, 2020 | Series 35 (updated 34 times) | Series 34 (updated 33 times) |

At each roll, companies that are no longer investment grade are dropped. Existing series keep their original portfolios, so liquidity moves to the new *on-the-run* series. Index maturities are usually June 20 and December 20, so a "5-year" contract actually lasts between $4\tfrac34$ and $5\tfrac14$ years. Contracts of 3, 7 and 10 years also trade.

### 4.2 Trading the Index
CDX NA IG is quoted at bid $65$, ask $66$ bp. A trader wants $\$800{,}000$ of protection on each of 125 names (total $\$100$ million):

| Action | Annual cash flow |
|---|---:|
| **Buy** protection at the ask | $0.0066\times\$800{,}000\times125=\mathbf{\$660{,}000}$ paid |
| **Sell** protection at the bid | $0.0065\times\$800{,}000\times125=\mathbf{\$650{,}000}$ received |
| After one default | Buyer receives the usual payoff; annual payment falls by $\$660{,}000/125=\mathbf{\$5{,}280}$ |

### 4.3 Why the Index Is Slightly Below the Average Spread
The index pays a **single** spread $s_{\text{idx}}$ on every surviving name. Equating total payment and payoff legs gives the *intrinsic* spread:
$$s_{\text{idx}}\sum_i(A_i+B_i)=\sum_iC_i\quad\Longrightarrow\quad\boxed{s_{\text{idx}}=\frac{\sum_i s_i\,(A_i+B_i)}{\sum_i(A_i+B_i)}}$$
It is an average weighted by risky annuity. High-spread names are expected to default sooner, so they have shorter annuities and carry **less weight**.

**Hull's footnote 6, quantified.** Two names have spreads of $1{,}000$ and $10$ bp. Hull says protection costs "slightly less than 505 bp". With $r=5\%$, $R=40\%$ and quarterly payments over 5 years:

| Name | Implied $\lambda$ | Risky annuity $A+B$ |
|---|---:|---:|
| 1,000 bp | 16.57% | 3.041 |
| 10 bp | 0.166% | 4.379 |

$$s_{\text{idx}}=\frac{1000\times3.041+10\times4.379}{3.041+4.379}\approx\mathbf{416\text{ bp}}$$
For such an extreme pair the effect is large, not slight. For a typical investment-grade portfolio it is only a basis point or two: the mixed 125-name portfolio in [13.4](#134-exact-loss-distributions-the-andersensideniusbasu-recursion) averages $52.4$ bp, while its intrinsic index spread is $50.8$ bp.

**Index basis (skew).** The traded index can differ from its intrinsic value because the index is more liquid. Another source is contract definitions. Hull notes that whether restructuring counts as a default may differ between the CDX NA IG index and the underlying single-name contracts, so always check the documentation. Trading the index against all 125 constituents to capture this gap is called *index arbitrage*.

---

## 5. Section 25.4 — The Use of Fixed Coupons

### 5.1 The Procedure
For each underlying and maturity, a **coupon** $c$ and **recovery rate** are specified. The quoted spread $s$ is only a way of expressing a price:
1. Assume four payments per year, in arrears.
2. Imply a hazard rate from the quoted spread.
3. Calculate the "duration" $D$ of the payments. This is $A+B$, and it is not the duration of Chapter 4.
4. Calculate the price:
$$\boxed{P=100-100\times D\times(s-c)}$$

The protection buyer pays $100-P$ per $\$100$ of remaining notional up front, or receives money if this is negative. The buyer then pays the coupon $c$ on the remaining notional.

| | $s>c$ | $s=c$ | $s<c$ |
|---|---|---|---|
| Price $P$ | Below 100 | 100 | Above 100 |
| Upfront | Buyer pays seller | None | Seller pays buyer |

### 5.2 Example 25.1: iTraxx Europe
Quote $34$ bp, coupon $40$ bp (both actual/360), exactly 5 years, $r=4\%$ flat, $R=40\%$.

| Step | Calculation | Result |
|---|---|---:|
| Convert index to actual/actual | $0.34\%\times365/360$ | 0.345% |
| Convert coupon to actual/actual | $0.40\%\times365/360$ | 0.406% |
| Implied hazard rate | Solve for $\lambda$ | 0.5717% |
| Duration $D=A+B$ | $4.4442+0.0032$ | 4.447 |
| Price | $100-100\times4.447\times(0.00345-0.00406)$ | **100.27** |

For protection of $\$1$ million per name:
- **Initially:** the seller pays the buyer $\$1{,}000{,}000\times125\times0.0027=\mathbf{\$337{,}500}$.
- **Afterwards:** the buyer pays at an annual rate of $\$1{,}000{,}000\times0.00406\times n$, where $n$ is the number of names that have not defaulted.
- **On each default:** the usual payoff is made, with an accrual payment at $0.406\%$ per year on $\$1$ million.

### 5.3 Why the Market Standardized (the 2009 "Big Bang" and "Small Bang")
Hull describes the mechanics without the history. The 2009 reforms, first in North America (April) and then in Europe (June), introduced:

| Change | Purpose |
|---|---|
| Fixed coupons: typically **100 bp** for investment grade and **500 bp** for high yield. Europe added others, such as 25 and 1,000 bp | Offsetting trades have identical coupons, so they cancel exactly |
| Full first coupon, with accrued interest rebated | All contracts with the same maturity are fungible |
| Auction settlement written into the standard contract | Certain, uniform settlement |
| Determinations Committees | One binding decision on whether a credit event has occurred |
| Common look-back dates for credit events | Removes gaps between offsetting trades |

**The benefit in one example.** Before 2009, a dealer who bought protection at $90$ bp and later sold it at $140$ bp was left with a $50$ bp annuity that disappeared on default. With fixed coupons, both trades carry the same coupon. The profit is locked in at once as the difference between two upfront payments, and the trades can be compressed or cleared.

---

## 6. Section 25.5 — CDS Forwards and Options

### 6.1 Definitions

| Contract | Terms | If the reference entity defaults before $T$ |
|---|---|---|
| **Forward CDS** | *Obligation* to buy or sell a particular CDS at time $T$ | Ceases to exist |
| **CDS call (payer)** | *Right to buy* protection at strike $K$; exercised if the spread at $T$ exceeds $K$ | Usually ceases to exist |
| **CDS put (receiver)** | *Right to sell* protection at strike $K$; exercised if the spread at $T$ is below $K$ | Usually ceases to exist |

Hull's example is 5-year protection starting in 1 year at $280$ bp. Option premiums are paid up front.

### 6.2 The Forward CDS Spread
Only defaults between $T$ and $T_n$ matter, and every payment requires survival past $T$:
$$F=\frac{(1-R)\int_T^{T_n}v(t)\,(-dS(t))}{\mathcal A(T,T_n)},\qquad \mathcal A(T,T_n)=A(T,T_n)+B(T,T_n)$$
Equivalently, $F=\dfrac{C(0,T_n)-C(0,T)}{\mathcal A(0,T_n)-\mathcal A(0,T)}$. Here $\mathcal A(T,T_n)$ is the forward risky annuity **as seen today**, including the chance of default before $T$.

### 6.3 Black's Model for CDS Options
Use $\mathcal A(T,T_n)$ as numeraire. Under the associated *survival measure* the spread is a martingale with mean $F$. If it is lognormal with volatility $\sigma$ (Hull–White 2003; Schönbucher):
$$\text{Payer}=\mathcal A\left[F\,N(d_1)-K\,N(d_2)\right],\qquad \text{Receiver}=\mathcal A\left[K\,N(-d_2)-F\,N(-d_1)\right]$$
$$d_1=\frac{\ln(F/K)+\sigma^2T/2}{\sigma\sqrt T},\qquad d_2=d_1-\sigma\sqrt T$$

**Worked example.** $T=1$, 5-year CDS, $\lambda=5\%$, $R=40\%$, $r=4\%$, quarterly payments, $K=280$ bp, $\sigma=50\%$.

| Quantity | Value |
|---|---:|
| Forward risky annuity $\mathcal A(1,6)$ | 3.6616 |
| Forward spread $F$ | 301.5 bp |
| $d_1,\ d_2$ | 0.3979, $-0.1021$ |
| **Knock-out payer** | **2.518%** of notional |
| **Knock-out receiver** | **1.731%** of notional |
| Parity check: $\mathcal A(F-K)$ | 0.787% = 2.518% − 1.731% ✓ |

### 6.4 Knock-Out versus Non-Knock-Out
A **knock-out** option disappears if the name defaults before $T$. A **non-knock-out** payer lets the holder claim the default payoff after all. It adds **front-end protection (FEP)**:
$$\text{FEP}=(1-R)\int_0^Tv(t)\,(-dS(t))=2.869\%\quad\Longrightarrow\quad\text{Non-knock-out payer}=2.518\%+2.869\%=\mathbf{5.386\%}$$
A receiver option gains nothing from FEP, since nobody would exercise the right to sell protection on a defaulted name.

**Index options.** An index does not knock out when one name defaults. The payer buyer who exercises receives the index *including losses already incurred*. The usual approximation is to raise the forward to $F^{\text{adj}}=F+\text{FEP}/\mathcal A$ and then apply Black's formula. That shortcut breaks down in the rare state where every name defaults, which more careful models treat separately.

---

## 7. Section 25.6 — Basket Credit Default Swaps

| Type | Pays when |
|---|---|
| **Add-up basket** | *Any* reference entity defaults (each default pays). Equivalent to a portfolio of single-name CDSs |
| **First-to-default** | The first default occurs |
| **Second-to-default** | The second default occurs |
| **$k$th-to-default** | The $k$th default occurs |

Payoffs are calculated as for a regular CDS. After the relevant default there is a settlement, the swap terminates, and no further payments are made by either party. The buyer keeps paying the spread on the full notional until the $k$th default.

**Who needs a correlation model?** An add-up basket does not: its value is the sum of single-name values. For $n$ names with equal notional and recovery, buying all $n$ of the $k$th-to-default contracts gives the same *payoffs* as the add-up basket:
$$\sum_{k=1}^n C_k=\sum_{i=1}^nC_i^{\text{single}}\quad\text{for every correlation}$$
Correlation only **redistributes** a fixed total of expected loss among the $k$'s. Exactly the same is true of CDO tranches.

**Example 25.3's basket under different correlations** (10 names, $\lambda=2\%$, $R=40\%$, $r=5\%$, 5 years, annual payments; spreads in bp):

| $\rho$ | 1st | 2nd | 3rd | 5th | 10th |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 1,223 | 323 | 74 | 1.5 | 0.0 |
| 0.1 | 1,072 | 334 | 108 | 8.3 | 0.0 |
| **0.3** | **826** | **328** | **153** | 34.8 | 0.1 |
| 0.5 | 626 | 303 | 175 | 65.7 | 1.7 |
| 0.7 | 450 | 263 | 180 | 94.4 | 9.4 |
| 0.9 | 274 | 202 | 164 | 118.2 | 38.7 |
| 0.99 | 167 | 148 | 132 | 119.6 | 89.0 |
| 1 (limit) | 123 | 123 | 123 | 123 | 123 |

- The **first-to-default** spread falls steadily with correlation.
- The **tenth-to-default** spread rises steadily.
- **Middle** contracts are not monotonic. The third-to-default rises to about $180$ bp and then falls back. This is the basket version of the mezzanine tranche problem in [11.8](#118-why-compound-correlation-fails-for-mezzanine-tranches).

---

## 8. Section 25.7 — Total Return Swaps

### 8.1 Mechanics (Figure 25.2)

```
   +--------------------+   Total return on bond (coupons + change in value)   +--------------------+
   | Total return PAYER | ---------------------------------------------------> | Total return       |
   | (often a bank that |                                                      | RECEIVER           |
   |  owns the bond)    | <--------------------------------------------------- | (wants the asset)  |
   +--------------------+        Floating rate + 25 basis points               +--------------------+
```

**Hull's 5-year, $\$100$ million example:**

| Event | Cash flow |
|---|---|
| Coupon dates | Payer passes on the coupons; receiver pays floating $+25$ bp |
| Bond up $10\%$ at the end | Payer pays $\$10$ million |
| Bond down $15\%$ at the end | Receiver pays $\$15$ million |
| Bond defaults | Swap usually terminates; receiver pays $\$100$ million minus the bond's market value |

Adding the notional to both sides at maturity shows that the payer delivers the cash flows of the corporate bond and the receiver delivers those of a floating-rate bond paying floating $+25$ bp.

### 8.2 Three Uses
1. **Credit transfer:** a payer that owns the bond passes its credit risk (and its price risk) to the receiver.
2. **Synthetic short:** a payer that does not own the bond has a short position in it.
3. **Financing:** the receiver wants exposure to $\$100$ million of bonds without paying for them. The bank buys the bonds and swaps the return. The receiver is in the same position as if it had borrowed at floating $+25$ bp to buy them.

### 8.3 Why the Bank Prefers a TRS to a Secured Loan
With a loan, the bond is collateral, and a defaulting borrower may tie the lender up in legal proceedings. In the TRS **the payer already owns the bond**. The economics are close to a repo, which is also designed to minimize credit risk when securities are financed.

**What the 25 bp pays for.** The payer loses only if the receiver defaults *at a time when the bond price has fallen*. The spread depends on:
- the credit quality of the receiver,
- the credit quality of the bond issuer, and
- the **correlation** between them, which is *wrong-way risk* in the language of Chapter 9.

A first approximation to the required spread is the payer's expected exposure $\mathbb E[\max(P_0-P_t,0)]$, conditional on receiver default, multiplied by the receiver's default intensity and loss given default. Collateral reduces it sharply.

### 8.4 Variations
Settlement can be physical, with the payer handing over the asset for the notional. Value changes can also be settled periodically rather than at the end.

| | CDS | Total return swap |
|---|---|---|
| Transfers default risk | Yes | Yes |
| Transfers spread and interest rate risk | Not directly; no cash flow until default | Yes, through the price |
| Cash flows | Premium against contingent payoff | Coupons and value change against floating |
| Natural use | Hedging or taking credit risk | Leveraged or off-balance-sheet financing |

> **Practitioner note.** The March 2021 collapse of Archegos Capital involved equity total return swaps with several banks. Each bank held the hedge shares but could not see the positions financed by the others. The risk was the one Hull describes: the receiver failed just as the reference assets fell.

---

## 9. Section 25.8 — Collateralized Debt Obligations

### 9.1 Cash CDO versus Synthetic CDO

```
 CASH CDO                                     SYNTHETIC CDO
 Bonds -> SPV -> Senior notes                 Originator SELLS CDS protection on n names
                 Mezzanine notes                 receives CDS spreads, pays default losses
                 Equity notes                 -> spreads and losses are passed to tranches
 Investors pay cash to fund the bonds         No funding needed; principal posted as collateral
```

The link is that a long corporate bond position has similar risk to **selling** CDS protection, i.e. to a *short* position in a CDS.

| | Cash CDO | Synthetic CDO |
|---|---|---|
| Underlying | Bonds or loans actually bought | Portfolio of CDSs sold |
| Funding | Investors pay the principal at the start | No initial investment in principle, but principal is almost always posted as collateral |
| Cash flow rules | Complicated waterfall for interest and principal | Straightforward loss allocation |
| Time to assemble | Slow | Fast |

### 9.2 Hull's Three-Tranche Example
$\$100$ million principal:

| Tranche | Covers losses | Principal | Spread on outstanding principal | Initial income per year |
|---|---|---:|---:|---:|
| Equity | 0–5% | $\$5$m | 1,000 bp | $\$500{,}000$ |
| Mezzanine | 5–20% | $\$15$m | 100 bp | $\$150{,}000$ |
| Senior | 20–100% | $\$80$m | 10 bp | $\$80{,}000$ |

**Loss sequence:**

| Event | Cumulative loss | Equity left | Mezzanine left | Senior left |
|---|---:|---:|---:|---:|
| Start | $\$0$ | $\$5$m | $\$15$m | $\$80$m |
| Payouts of $\$2$m after 1 year | $\$2$m | $\mathbf{\$3}$**m** | $\$15$m | $\$80$m |
| Further payouts of $\$4$m | $\$6$m | $\mathbf{\$0}$ | $\mathbf{\$14}$**m** | $\$80$m |

After the first loss, equity earns $1{,}000$ bp on $\$3$ million, or $\$300{,}000$ per year.

### 9.3 A Tranche Is a Call Spread on the Portfolio Loss
With $L_t$ the portfolio loss as a fraction of principal, the loss absorbed by tranche $[a_L,a_H]$ is
$$\boxed{L_t^{[a_L,a_H]}=\max(L_t-a_L,0)-\max(L_t-a_H,0)}$$

- **Equity** $[0,a_H]$: $\min(L_t,a_H)$, a **concave** function of the loss.
- **Senior** $[a_L,1]$: $\max(L_t-a_L,0)$, a **convex** function of the loss.
- **Mezzanine:** long one call and short another, so neither concave nor convex.

This one observation explains nearly all of Sections 25.9 and 25.10.

### 9.4 Standard Tranches and Table 25.6
In **single-tranche trading**, one tranche is traded with no underlying portfolio being created and no other tranche being sold. A reference portfolio simply defines the cash flows. The seller then manages the risk by *delta hedging* with the index or single names.

| Index | Standard tranches |
|---|---|
| **iTraxx Europe** | 0–3, 3–6, 6–9, 9–12, 12–22, 22–100% |
| **CDX NA IG** | 0–3, 3–7, 7–10, 10–15, 15–30, 30–100% |

**Table 25.6: 5-year iTraxx Europe mid quotes.** The 0–3% column is the upfront percentage paid *in addition to* $500$ bp per year. The others are in basis points per year.

| Date | 0–3% | 3–6% | 6–9% | 9–12% | 12–22% | Index |
|---|---:|---:|---:|---:|---:|---:|
| January 31, 2007 | 10.34% | 41.59 | 11.95 | 5.60 | 2.00 | 23 |
| January 31, 2008 | 30.98% | 316.90 | 212.40 | 140.00 | 73.60 | 77 |
| January 30, 2009 | 64.28% | 1,185.63 | 606.69 | 315.63 | 97.13 | 165 |

From 2007 to 2009 the index rose about $7$ times, while the 12–22% tranche rose about $49$ times. The market repriced *systemic* risk far more than *average* default risk. Hull adds that sellers were short of liquidity and more risk averse, so risk premiums rose along with assessed default probabilities.

---

## 10. Section 25.9 — Role of Correlation in a Basket CDS and CDO

### 10.1 Hull's 100-Name Example
Each name has a $2\%$ risk-neutral probability of default within 5 years.

| Copula correlation | $P(\ge1\text{ default})$ | $P(\ge10\text{ defaults})$ |
|---:|---:|---:|
| **0** (binomial) | $1-0.98^{100}=\mathbf{86.74\%}$ | $\mathbf{0.0034\%}$ |
| 0.2 | 61.72% | 3.07% |
| 0.5 | 35.53% | 5.76% |
| 0.9 | 9.42% | 4.21% |
| **1** (all or none) | **2%** | **2%** |

With zero correlation a first-to-default CDS is valuable and a tenth-to-default is worth almost nothing. With perfect correlation they are equally likely to pay.

> **Subtle point.** $P(\ge10)$ is not monotonic. It starts near zero, overshoots $2\%$, and falls back to $2\%$ in the limit. "Higher correlation raises senior risk" is reliable for *very* senior positions, not for everything above the first loss.

### 10.2 Direction of the Effects

| Position (value to protection **buyer**) | As correlation rises | Why |
|---|---|---|
| First-to-default | Falls | Defaults cluster, so "at least one" is less likely |
| Equity tranche | Falls | Concave in loss: more scenarios with no losses at all |
| Mezzanine tranche | **Ambiguous** | Call spread |
| Senior tranche | Rises | Convex in loss: more scenarios with extreme losses |
| Index / add-up basket | Unchanged | Expected loss depends only on individual default probabilities |

**Reason.** Raising $\rho$ makes the portfolio loss more spread out while leaving its mean unchanged (a mean-preserving spread). By Jensen-type arguments, expected values of convex functions rise and those of concave functions fall. So **selling equity protection is a long correlation position**, and buying it is a short correlation position.

### 10.3 Tranche Spreads versus Correlation
Portfolio of Example 25.2: 125 names, index $50$ bp, $R=40\%$, $r=3.5\%$, 5 years, quarterly payments. Entries are breakeven running spreads in bp.

| $\rho$ | 0–3% | 3–6% | 6–9% | 9–12% | 12–22% | 22–100% |
|---:|---:|---:|---:|---:|---:|---:|
| ≈0 | 2,435 | 136 | 0.5 | 0.0 | 0.0 | 0.0 |
| 0.05 | 2,141 | 254 | 23 | 1.6 | 0.0 | 0.0 |
| **0.15** | **1,714** | **348** | **98** | **30** | 4.1 | 0.0 |
| 0.30 | 1,271 | 374 | 169 | 86 | 26 | 0.5 |
| 0.50 | 856 | 343 | 202 | 132 | 64 | 3.6 |
| 0.70 | 542 | 279 | 195 | 148 | 92 | 10 |
| 0.90 | 271 | 186 | 153 | 132 | 104 | 23 |

Equity falls in every row and the two most senior tranches rise in every row. The 3–6%, 6–9% and 9–12% tranches rise and then fall. At $\rho=0.15$ the principal-weighted payoffs add up to the index payoff leg exactly ($C=0.02238$), as they must.

**Hull's limiting case.** With perfect correlation **and zero recovery**, either nothing is lost or everything is, so all tranches are equally risky. With $R=40\%$ the loss is $0$ or $60\%$. Tranches lying entirely below $60\%$ are wiped out together and share one spread, but the 22–100% tranche loses only $38/78$ of its principal.

---

## 11. Section 25.10 — Valuation of a Synthetic CDO

### 11.1 Cash Flow Equations (25.1)–(25.4)
Let $E_j$ be the expected tranche principal at $t_j$, starting from $E_0=1$. Losses in each interval occur at its midpoint $\bar t_j=0.5t_{j-1}+0.5t_j$.
$$A=\sum_{j=1}^m(t_j-t_{j-1})E_j\,v(t_j)\tag{25.1}$$
$$C=\sum_{j=1}^m(E_{j-1}-E_j)\,v(\bar t_j)\tag{25.2}$$
$$B=\sum_{j=1}^m0.5(t_j-t_{j-1})(E_{j-1}-E_j)\,v(\bar t_j)\tag{25.3}$$
$$\boxed{s=\frac{C}{A+B}}\tag{25.4}$$

- Value to the protection buyer: $C-sA-sB$.
- With a fixed running spread $s^*$, such as $500$ bp on equity, the upfront payment is $C-s^*(A+B)$ as a fraction of principal.

The formulas are those of a CDS with **expected tranche principal in place of survival probability**. The entire modelling problem is to find $E_j$.

### 11.2 The One-Factor Gaussian Copula, Equations (25.5)–(25.7)
Section 24.8 maps each time to default to a normal variable $x_i=\sqrt\rho\,F+\sqrt{1-\rho}\,Z_i$, with $F,Z_i$ independent $N(0,1)$. Company $i$ defaults by $t$ when $x_i<N^{-1}[Q(t)]$.

**Derivation.** Fix $F$. Then
$$\Pr\left(x_i<N^{-1}[Q(t)]\mid F\right)=\Pr\left(Z_i<\frac{N^{-1}[Q(t)]-\sqrt\rho\,F}{\sqrt{1-\rho}}\right)$$
$$\boxed{Q(t\mid F)=N\left(\frac{N^{-1}[Q(t)]-\sqrt\rho\,F}{\sqrt{1-\rho}}\right)}\tag{25.5}$$
$$Q(t)=1-e^{-\lambda t}\tag{25.6}$$

> **Sign convention.** $Q$ is a **default** probability, so a *low* $F$ is a bad economy. If $\tilde S(t)$ denotes survival, the matching formula is $\tilde S(t\mid F)=N\!\left(\dfrac{N^{-1}[\tilde S(t)]+\sqrt\rho\,F}{\sqrt{1-\rho}}\right)$, with a **plus** sign. Using the minus sign with survival probabilities just reverses the meaning of $F$. It gives the same prices, because $F$ is symmetric, but mixing the two within one calculation is a common bug.

**Conditional on $F$, defaults are independent.** For a homogeneous portfolio they are binomial:
$$P(k,t\mid F)=\frac{n!}{(n-k)!\,k!}\,Q(t\mid F)^k\left[1-Q(t\mid F)\right]^{n-k}\tag{25.7}$$

### 11.3 Tranche Principal and Quadrature, Equations (25.8)–(25.12)
Each default costs $(1-R)/n$ of the portfolio. Define
$$n_L=\frac{a_Ln}{1-R},\qquad n_H=\frac{a_Hn}{1-R},\qquad m(x)=\text{smallest integer greater than }x$$
The tranche principal after $k$ defaults is $1$ if $k<m(n_L)$, $0$ if $k\ge m(n_H)$, and $\dfrac{a_H-k(1-R)/n}{a_H-a_L}$ in between. So
$$E_j(F)=\sum_{k=0}^{m(n_L)-1}P(k,t_j\mid F)+\sum_{k=m(n_L)}^{m(n_H)-1}P(k,t_j\mid F)\,\frac{a_H-k(1-R)/n}{a_H-a_L}\tag{25.8}$$
$A(F)$, $B(F)$ and $C(F)$ follow by putting $E_j(F)$ in (25.1)–(25.3); these are Hull's (25.9)–(25.11). Finally integrate over $F$ by Gaussian quadrature:
$$\int_{-\infty}^\infty\frac{1}{\sqrt{2\pi}}e^{-F^2/2}g(F)\,dF\approx\sum_{k=1}^Mw_kg(F_k)\tag{25.12}$$

**Getting $w_k,F_k$ in practice.** Standard Gauss–Hermite routines use the weight $e^{-x^2}$. With nodes $x_k$ and weights $h_k$, set $F_k=\sqrt2\,x_k$ and $w_k=h_k/\sqrt\pi$. In DerivaGem, $M$ is **twice** the "number of integration points".

### 11.4 Example 25.2: the 3–6% iTraxx Tranche (Table 25.7)
**Inputs:** $\rho=0.15$, $R=40\%$, $a_L=0.03$, $a_H=0.06$, $n=125$, $r=3.5\%$, quarterly payments, 5 years, index $50$ bp.

**Step 1. Hazard rate.** Solving the CDS formula for a $50$ bp spread gives $\lambda=0.8297\%$ (Hull: $0.83\%$).

**Step 2. Tranche boundaries.** $n_L=0.03\times125/0.6=6.25$ and $n_H=12.5$. The tranche is untouched up to 6 defaults and gone at 13.

**Step 3. Condition on the factor.** Values recomputed with $M=60$:

| | $F=0.2020$ | $F=-0.2020$ | $F=-0.6060$ | $F=-1.0104$ |
|---|---:|---:|---:|---:|
| Weight $w_k$ | 0.1579 | 0.1579 | 0.1342 | 0.0969 |
| 5-year conditional PD | 2.41% | 3.55% | 5.09% | 7.13% |
| $E_{19}(F)$ | 0.9953 | 0.9687 | 0.8636 | 0.6134 |
| $E_{20}(F)$ | 0.9936 | 0.9600 | 0.8364 | 0.5648 |
| $A(F)$ | 4.5624 | 4.5345 | 4.4080 | 4.0361 |
| $B(F)$ | 0.0007 | 0.0043 | 0.0178 | 0.0478 |
| $C(F)$ | 0.0055 | 0.0346 | 0.1423 | 0.3823 |

Every entry matches Hull's Table 25.7.

**Step 4. Integrate and divide:**
$$A=4.2846,\quad B=0.0187,\quad C=0.1496\quad\Longrightarrow\quad s=\frac{0.1496}{4.2846+0.0187}=0.0348=\mathbf{348\text{ bp}}$$

**Quadrature accuracy** (spreads in bp):

| $M$ | 3–6% | 6–9% | 9–12% |
|---:|---:|---:|---:|
| 10 | 348.01 | 96.28 | 31.00 |
| 20 | 347.50 | 98.52 | 30.15 |
| 60 | 347.57 | 98.35 | 30.23 |
| 200 | 347.57 | 98.35 | 30.23 |

$M=20$ is fine at moderate correlation. At very high correlation $Q(t\mid F)$ becomes almost a step function, and a coarse grid can create false roots when correlation is implied (see [11.8](#118-why-compound-correlation-fails-for-mezzanine-tranches)).

### 11.5 Example 25.3: a Third-to-Default CDS
Ten names, $\lambda=2\%$, $\rho=0.3$, $R=40\%$, $r=5\%$, annual payments.

The probability that the $k$th default falls in $(t_{j-1},t_j]$, given $F$, is the increase in $P(\ge k\text{ defaults})$:
$$\sum_{q=k}^nP(q,t_j\mid F)-\sum_{q=k}^nP(q,t_{j-1}\mid F)$$

**For $F=-1.0104$:**

| Year | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Unconditional PD | 0.0198 | 0.0392 | 0.0582 | 0.0769 | 0.0952 |
| Conditional PD | 0.0361 | 0.0746 | 0.1122 | 0.1484 | 0.1830 |
| $P(\ge3\text{ defaults})$ | 0.0047 | 0.0335 | 0.0928 | 0.1757 | 0.2717 |
| 3rd default in the year | 0.0047 | 0.0289 | 0.0593 | 0.0829 | 0.0960 |

| | PV of payoffs | PV of payments | PV of accruals |
|---|---:|---:|---:|
| Conditional on $F=-1.0104$ | 0.1379 | $3.8443s$ | $0.1149s$ |
| **Integrated over $F$** | **0.0629** | $\mathbf{4.0580s}$ | $\mathbf{0.0524s}$ |

$$s=\frac{0.0629}{4.0580+0.0524}=0.0153=\mathbf{153\text{ bp}}$$

### 11.6 Implied Correlation: Compound and Base (Table 25.8)
With $R$ fixed at $40\%$, $\rho$ is the only free parameter, like volatility in Black–Scholes–Merton.

| | **Compound (tranche) correlation** | **Base correlation** |
|---|---|---|
| Defined for | Each tranche $[a_{q-1},a_q]$ | Each first-loss tranche $[0,a_q]$ |
| Matches | That tranche's own market quote | The cumulative expected loss up to $a_q$ |
| Typical shape | Smile | Upward-sloping skew |

**Hull's four steps for base correlation:**
1. Find the compound correlation of every tranche.
2. Use it to get $C_q$, the PV of expected loss as a fraction of tranche principal.
3. Accumulate, as a fraction of the total portfolio: $\displaystyle\sum_{p=1}^qC_p(a_p-a_{p-1})$.
4. Divide by $a_q$ and find the $\rho$ at which the $[0,a_q]$ tranche has that $C$-value.

**Table 25.8 reproduced** (January 31, 2007; $r=3\%$, $R=40\%$, index $23$ bp, so $\lambda=0.382\%$):

| Tranche | Compound correlation | $C_q$ | Cumulative PV of loss (% of portfolio) | Base tranche | Base correlation |
|---|---:|---:|---:|---|---:|
| 0–3% | **17.7%** | 0.29629 | 0.8889% | 0–3% | **17.7%** |
| 3–6% | **7.8%** | 0.01914 | 0.9463% | 0–6% | **28.4%** |
| 6–9% | **14.0%** | 0.00552 | 0.9628% | 0–9% | **36.5%** |
| 9–12% | **18.2%** | 0.00259 | 0.9706% | 0–12% | **43.2%** |
| 12–22% | **23.3%** | 0.00093 | 0.9799% | 0–22% | **60.5%** |

All ten correlations agree with Hull's table.

**Interpretation.** If the model were right, every number in each column would be the same. The compound *smile* and the base *skew* show that the market puts more probability on very large losses than a Gaussian copula fitted to the equity tranche does.

**Alternative: direct bootstrapping.** Step 1 can be skipped. Write the $[a_{q-1},a_q]$ tranche as a difference of two base tranches, with the lower one already known:
$$\underbrace{a_qC_{0,q}-a_{q-1}C_{0,q-1}}_{\text{payoff leg}}=s_q\left[a_q(A+B)_{0,q}-a_{q-1}(A+B)_{0,q-1}\right]$$
and solve for $\rho_q$. This works even when no compound correlation exists. On the 2007 data the two methods agree within $0.02$ percentage points.

### 11.7 Nonstandard Tranches and Figure 25.3
Figure 25.3 plots the PV of expected loss on the $0$–$X\%$ tranche, as a percentage of total principal, against $X$. The points used here are $0.889\%$, $0.946\%$, $0.963\%$, $0.971\%$ and $0.980\%$ at $X=3,6,9,12,22$. The curve ends at the full portfolio value, $1.054\%$, at $X=100$.

**No-arbitrage shape.** The curve must be **increasing** (losses cannot be negative) and **concave**, that is, increasing at a decreasing rate (a thin senior slice cannot lose more than a thin junior slice).

**Pricing a 4–8% tranche on January 31, 2007:**

| Method | Loss 0–4% | Loss 0–8% | Difference | $C$ of 4–8% | Compound $\rho$ | Spread |
|---|---:|---:|---:|---:|---:|---:|
| Interpolate **base correlations** linearly (21.3%, 33.8%) | 0.9230% | 0.9602% | 0.0371% | 0.00928 | 10.3% | 20.1 bp |
| Interpolate **expected losses** (monotone cubic) | 0.9178% | 0.9589% | 0.0411% | 0.01027 | 10.9% | **22.3 bp** |

The two answers differ by about $10\%$. Hull recommends the second, because interpolating losses directly lets you enforce the no-arbitrage shape. Section [13.5](#135-base-correlation-interpolation-and-arbitrage) shows how badly the first can fail.

### 11.8 Why Compound Correlation Fails for Mezzanine Tranches
A mezzanine tranche is a call spread on the loss, so its spread is **not monotonic** in $\rho$. That causes two different failures.

**January 31, 2008** (index $77$ bp, $r=5\%$), model spreads in bp from a fine integration grid:

| $\rho$ | ≈0 | 0.05 | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 0.9 | 0.95 | 0.99 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3–6% | 603 | 680 | **694** | 676 | 589 | 480 | 353 | 276 | 227 | 169 | 128 |
| 6–9% | 19 | 120 | 197 | 281 | **334** | 322 | 273 | 231 | 200 | 160 | 128 |

1. **Two solutions.** The 6–9% market quote of $212.40$ bp is matched at $\rho=\mathbf{11.4\%}$ **and** at $\rho=\mathbf{93.2\%}$. The two imply very different hedges.
2. **No solution.** No correlation gives a 3–6% spread above $694$ bp or below $128$ bp. A quote outside that range has no compound correlation at all.
3. **Misleading solutions.** The 3–6% quote of $316.90$ bp does have a unique solution, but it is about $\mathbf{85\%}$, next to $11\%$ for the neighbouring tranche. No sensible economic story fits that jump.

> **Numerical warning.** With only $M=20$ nodes, the 2007 3–6% tranche appears to have a second root near $95.5\%$. On a fine grid there is none below $99.9\%$. Always recheck high-correlation roots with more nodes.

**Why base correlation is better behaved.** The loss on $[0,a]$, $\min(L,a)$, is concave, so its expected value **falls steadily** as $\rho$ rises. There is at most one solution. Base correlation has its own problems: a solution may still not exist, and interpolation can create arbitrage.

---

## 12. Section 25.11 — Alternatives to the Standard Market Model

### 12.1 Overview

| Model | What changes | Main benefit | Main cost |
|---|---|---|---|
| **Heterogeneous** | Each name has its own $Q_i(t)$, $\rho_i$, $R_i$ | Correct single-name deltas | Binomial (25.7) no longer applies; needs a recursion |
| **Other copulas** | Student $t$, Clayton, Archimedean, Marshall–Olkin; Hull–White **double $t$** | Fatter joint tails; double $t$ with 4 degrees of freedom fits well | Extra computation |
| **More factors** | Several common factors | Industry or regional clustering | Multi-dimensional integration, much slower |
| **Random recovery and factor loadings** | $\rho$ and $R$ depend on $F$ | Much better fit to quotes | More parameters |
| **Implied copula** | Distribution of hazard rates taken from quotes | Can fit all tranches closely | Static; not unique |
| **Dynamic models** | The loss evolves through time | Needed for options on tranches and forward tranches | Hard to calibrate |

### 12.2 Heterogeneous Model
Conditional independence survives, so for each $F$ the default count is a sum of independent, *non-identical* Bernoulli variables. Andersen et al. (2003) and Hull and White (2004) give fast numerical procedures. See [13.4](#134-exact-loss-distributions-the-andersensideniusbasu-recursion).

### 12.3 Other Copulas: Why the Tail Matters
For $\rho<1$ the Gaussian copula has **zero tail dependence**:
$$\lim_{u\to0}\Pr(U_2<u\mid U_1<u)=0$$
Extreme joint events become independent in the limit, whereas a Student $t$ copula with $\nu$ degrees of freedom has positive tail dependence:
$$2\,t_{\nu+1}\left(-\sqrt{\frac{(\nu+1)(1-\rho)}{1+\rho}}\right)$$
In the **double $t$** copula, $F$ and the $Z_i$ in (24.7) both have rescaled $t$ distributions with 4 degrees of freedom. Large negative values of $F$ then become more likely, and this raises senior tranche spreads.

### 12.4 Random Recovery and Factor Loadings (Andersen–Sidenius)
**Random factor loadings.** Let the loading depend on the factor, $x_i=a(F)F+bZ_i+m$, with $a(F)$ larger when $F$ is low, and choose $b$ and $m$ so that $x_i$ keeps zero mean and unit variance. Correlation is then high exactly when the default rate is high, for which Hull cites empirical evidence. This produces a base correlation skew naturally.

**Random recovery.** Let $R(F)$ increase with $F$, so recoveries are low when defaults are frequent. To stay calibrated to single-name CDSs, expected loss must be preserved at each $t$:
$$(1-\bar R)\,Q(t)=\mathbb E\left[(1-R(F))\,Q(t\mid F)\right]$$
There is also a hard constraint behind this idea. With a fixed $R=40\%$ the portfolio can never lose more than $60\%$, so any tranche attaching above $60\%$ must be worth **exactly zero**. When such super-senior protection traded at positive spreads during the crisis, a fixed $40\%$ recovery could not be reconciled with the market.

### 12.5 Stochastic Correlation
A simple version makes $\rho$ itself random: with probability $\pi_j$ the copula correlation is $\rho_j$. Each name's default probability is unaffected, so tranche legs are just **weighted averages** over the $\rho_j$:
$$A=\sum_j\pi_jA(\rho_j),\qquad B=\sum_j\pi_jB(\rho_j),\qquad C=\sum_j\pi_jC(\rho_j)$$
Fitting the January 2007 quotes on a grid of correlations gives:

| Correlation state | 0% | 10% | 20% | 99% |
|---|---:|---:|---:|---:|
| Probability | 48.7% | 13.7% | 28.1% | 9.6% |

| | 0–3% upfront | 3–6% | 6–9% | 9–12% | 12–22% |
|---|---:|---:|---:|---:|---:|
| Market | 10.34% | 41.59 | 11.95 | 5.60 | 2.00 |
| Mixture model | 10.35% | 41.78 | 11.85 | 6.21 | 4.31 |

A mixture of "mostly idiosyncratic" and "occasionally everything moves together" captures most of the smile. The remaining miss at 12–22% has an instructive cause, explained in 12.7.

### 12.6 The Implied Copula (Hull–White, the "Perfect Copula")
Do not specify a copula at all. Assume that an average hazard rate $\lambda_j$ applies to all companies over the life of the deal, with unknown probability $\pi_j$. Conditional on $\lambda_j$, defaults are independent, so all legs can be computed. Then choose $\pi_j\ge0$, $\sum_j\pi_j=1$, so that every quote is matched:
$$\sum_j\pi_j\left[C_q(\lambda_j)-s_q\left(A_q(\lambda_j)+B_q(\lambda_j)\right)\right]=0\quad\text{for each tranche }q\text{ and the index}$$
This is linear in $\pi$. It is the credit counterpart of extracting a risk-neutral distribution from option prices (Chapter 20). There are usually more $\lambda_j$ than quotes, so Hull and White add a smoothness condition to pick one solution.

**Illustrative fit to January 31, 2007** (36 hazard rates from $0.05\%$ to $60\%$, non-negative least squares with a light smoothness penalty):

| Hazard rate | Probability | Reading |
|---:|---:|---|
| 0.25% | 38.1% | Good economy |
| 0.31% | 56.5% | Good economy |
| 1.28% | 4.7% | Recession |
| 2.9–3.5% | 0.6% | Severe recession |
| 60% (top of the grid) | 0.1% | Systemic collapse |

| | 0–3% upfront | 3–6% | 6–9% | 9–12% | 12–22% | Index |
|---|---:|---:|---:|---:|---:|---:|
| Market | 10.34% | 41.59 | 11.95 | 5.60 | 2.00 | 23 |
| Implied copula | 10.35% | 41.61 | 11.98 | 5.61 | 2.35 | 22.2 |

The fitted distribution depends on the grid and the penalty; only the *shape* should be interpreted. It has a large benign mass and a long, thin catastrophic tail.

### 12.7 Why No Constant-Recovery Model Can Fit These Quotes Exactly
Use the no-arbitrage shape from [11.7](#117-nonstandard-tranches-and-figure-253) on the January 2007 cumulative losses:

| Segment | PV of loss in segment | Width | Slope per point |
|---|---:|---:|---:|
| 12–22% | $0.9799-0.9706=0.0093\%$ | 10 | 0.000925 |
| 22–60% (the maximum loss is 60% when $R=40\%$) | $1.0541-0.9799=0.0742\%$ | 38 | **0.00195** |
| 22–100% (if recovery could fall to zero) | $0.0742\%$ | 78 | 0.00095 |

Concavity needs the slope to fall, but with $R=40\%$ it **doubles**. So these mid quotes cannot all be matched exactly by any model with fixed $40\%$ recovery, however clever the copula. Allowing low recoveries in bad states removes almost all of the violation, and the small remainder is within rounding and bid–ask noise. This is a direct argument for random recovery.

### 12.8 Dynamic Models
The models above are **static**: they describe the average default environment over one horizon. A 5-year, a 7-year and a 10-year CDO each get their own model. Dynamic models describe how the loss evolves:

| Type | Idea | Difficulty |
|---|---|---|
| **Structural** | Correlated asset price processes; default at a barrier (Section 24.6) | Monte Carlo makes calibration difficult |
| **Reduced form** | Model each company's hazard rate | Realistic correlation requires **jumps** in hazard rates |
| **Top down** | Model the total portfolio loss directly | Says nothing about individual companies |

The first two are **bottom-up**. The trade-off is:

| | Bottom-up | Top-down |
|---|---|---|
| Consistent with single-name CDSs | Yes, by construction | Only through "random thinning" of the portfolio intensity |
| Single-name hedge ratios | Yes | Not directly |
| Easy to fit to index tranches | Harder | Easier |
| Natural use | Bespoke portfolios | Options on tranches, forward-starting tranches |

---

## 13. Advanced Quantitative Extensions & Practitioner Topics

### 13.1 Continuous-Time Reduced-Form Pricing and the Credit Triangle

**Setup.** Default time $\tau$ is the first jump of a Cox process with intensity $\lambda(t)$, independent of interest rates:
$$S(t)=\Pr(\tau>t)=\exp\left(-\int_0^t\lambda(u)\,du\right),\qquad \Pr(\tau\in dt)=\lambda(t)S(t)\,dt$$

**Protection leg.** Pays $1-R$ at $\tau$ if $\tau\le T$:
$$\text{PV}_{\text{prot}}=(1-R)\int_0^T\lambda(t)S(t)P(0,t)\,dt$$

**Premium leg.** A continuously paid premium $s$ stops at default, so there is no separate accrual term:
$$\text{PV}_{\text{prem}}=s\int_0^TS(t)P(0,t)\,dt=s\times\text{RPV01}$$

**Par spread:**
$$\boxed{s_{\text{par}}=\frac{(1-R)\displaystyle\int_0^T\lambda(t)S(t)P(0,t)\,dt}{\displaystyle\int_0^TS(t)P(0,t)\,dt}}$$
It is a weighted average of $(1-R)\lambda(t)$ with weights $S(t)P(0,t)$. (Many papers write survival as $Q(t)$; here $Q$ is reserved for default probability, as in Hull.)

**Exact collapse.** If $\lambda(t)=\lambda$ is constant it comes out of the integral and the two integrals cancel, *for any interest rate curve*:
$$\boxed{s=(1-R)\lambda}\qquad\text{(the credit triangle)}$$
Knowing any two of $s$, $R$, $\lambda$ gives the third.

**Risky annuity in closed form** (flat $r$ and $\lambda$):
$$\text{RPV01}=\int_0^Te^{-(r+\lambda)t}dt=\frac{1-e^{-(r+\lambda)T}}{r+\lambda}$$

**Check on Hull's example** ($\lambda=2\%$, $r=5\%$, $R=40\%$, $T=5$):

| | Continuous | Hull's annual grid |
|---|---:|---:|
| Risky annuity | 4.2187 | 4.1150 |
| Protection leg | 0.05062 | 0.05062 |
| Spread | 120.00 bp | 123.00 bp |

The protection legs are almost identical. The whole $3$ bp difference comes from the premium leg.

**When the triangle misleads.** It gives an *average* hazard rate for an upward-sloping curve (see the table in [3.4](#34-implying-hazard-rates-from-cds-spreads)), it assumes recovery and rates are independent of default, and it ignores counterparty risk.

### 13.2 The ISDA Standard Model: Clean versus Dirty Upfront, and CS01

The **ISDA CDS Standard Model** exists so that both sides convert a quoted spread into the *same* cash amount. It is a quoting convention, not a view about credit. Its conventions:
- a **flat** hazard rate implied from the single quoted spread;
- a standard recovery rate, commonly $40\%$ for senior corporate debt;
- a published standard interest rate curve;
- actual/360 premium accrual with quarterly dates on the 20th of March, June, September and December;
- a full first coupon, with accrual counted from the previous coupon date to the day after the trade date ($T+1$).

$$\text{Clean upfront}=(s-c)\times\text{RPV01},\qquad \boxed{\text{Cash paid by buyer}=\text{Clean upfront}-c\times\frac{\text{accrued days}}{360}}$$
The accrued amount is a rebate. The buyer will pay the whole first coupon, including days before the trade, so the seller hands that part back now.

**Worked example.** Trade date November 18, 2021; maturity December 20, 2026 (Hull's dates); notional $\$10$ million. Assume a flat $4\%$ rate curve and $R=40\%$. The previous coupon date is September 20, so accrual runs to November 19, which is **60 days**.

| | 60 bp quote, 100 coupon | 100 quote, 100 coupon | 180 quote, 100 coupon | 350 quote, 500 coupon | 700 quote, 500 coupon |
|---|---:|---:|---:|---:|---:|
| Implied $\lambda$ | 1.01% | 1.68% | 3.03% | 5.88% | 11.77% |
| Clean RPV01 | 4.532 | 4.458 | 4.316 | 4.034 | 3.529 |
| Clean upfront | $-\$181{,}280$ | $\$0$ | $\$345{,}296$ | $-\$605{,}095$ | $\$705{,}784$ |
| Accrued rebate | $\$16{,}667$ | $\$16{,}667$ | $\$16{,}667$ | $\$83{,}333$ | $\$83{,}333$ |
| **Cash paid by buyer** | $\mathbf{-\$197{,}947}$ | $\mathbf{-\$16{,}667}$ | $\mathbf{\$328{,}629}$ | $\mathbf{-\$688{,}429}$ | $\mathbf{\$622{,}451}$ |
| Clean price | 101.81 | 100.00 | 96.55 | 106.05 | 92.94 |
| CS01 (per $+1$ bp) | $\$4{,}604$ | $\$4{,}457$ | $\$4{,}175$ | $\$4{,}270$ | $\$3{,}265$ |
| Gain to buyer on immediate default | $\$6{,}181{,}280$ | $\$6{,}000{,}000$ | $\$5{,}654{,}704$ | $\$6{,}605{,}095$ | $\$5{,}294{,}216$ |

*(This is a faithful re-implementation of the conventions with a flat curve. The official model uses the published curve, so live trades will differ slightly.)*

**Why CS01 is not simply RPV01.** With $V=(s-c)\,\text{RPV01}(s)$:
$$\text{CS01}=\frac{\partial V}{\partial s}\times1\text{ bp}=\left[\text{RPV01}+(s-c)\frac{\partial\,\text{RPV01}}{\partial s}\right]\times1\text{ bp}$$
A higher spread shortens the expected life, so $\partial\text{RPV01}/\partial s<0$. The two agree at $s=c$. For $s>c$, CS01 is below RPV01: at $700$ bp it is $\$3{,}265$ against $\$3{,}529$, a $7\%$ gap. For $s<c$ it is above.

**Hedging lessons:**
1. **Match CS01, not notional.** Hedging $\$10$ million of 5-year protection at $180$ bp with a name or maturity whose CS01 is $\$2{,}000$ per $\$10$ million needs about $\$20.9$ million.
2. **CS01-neutral is not default-neutral.** Two positions with equal CS01 but different notionals have very different *jump-to-default* exposure. Desks monitor both.
3. **Bucket it.** Shift each quoted maturity separately and re-bootstrap, because a parallel CS01 hides curve risk.
4. **Convexity.** The protection buyer's gain grows more slowly as spreads widen.

### 13.3 The CDS–Bond Basis
Practitioners usually measure the bond side with the **asset swap spread**:
$$\text{Basis}=s_{\text{CDS}}-s_{\text{ASW}}$$

| Drivers of a **positive** basis (CDS too wide) | Drivers of a **negative** basis (bond too cheap) |
|---|---|
| Cheapest-to-deliver option belongs to the CDS buyer | Bonds must be **funded**; funding costs rise in a crisis |
| Difficulty and cost of shorting bonds (repo specialness) | Repo haircuts rise, so more equity is tied up |
| Protection demand from loan hedgers and structured product desks | Forced bond sales by leveraged investors |
| Restructuring counted as a credit event | Counterparty risk: protection is worth less if the seller is fragile |
| Bonds trading below par: the CDS pays $1-R$ on face value, more than the bondholder loses | Bond illiquidity premium |

The bond price effect cuts both ways: for a bond trading *above* par the CDS pays less than the bondholder loses, which pushes the basis down.

**The negative basis trade.** Buy the bond, buy protection, and collect $|\text{basis}|$ as an apparently riskless carry.

**Worked example.** Bond asset swap spread $400$ bp; CDS $250$ bp; basis $-150$ bp. The bond is financed in repo with a $20\%$ haircut. Repo costs $50$ bp over the reference rate, and unsecured funding for the haircut costs $300$ bp over.
$$\text{Funding cost}=0.8\times50+0.2\times300=100\text{ bp}\quad\Longrightarrow\quad\text{Net carry}=150-100=\mathbf{50\text{ bp}}$$
Two-thirds of the "arbitrage" is compensation for funding. If the haircut rises to $40\%$, the cost becomes $0.6\times50+0.4\times300=150$ bp and the profit **vanishes**.

**What happened in 2008.** Many dealers and funds held this trade with high leverage. After Lehman failed:
1. Repo haircuts and unsecured funding spreads jumped.
2. Positions had to be cut, which meant *selling bonds* and *unwinding protection*. Both make the basis more negative.
3. Mark-to-market losses forced further sales.
4. Doubts about dealers reduced the value of the protection they had sold.

The basis reached roughly minus two hundred basis points or worse for investment-grade names, and more for high yield. Holding to maturity might have paid off, but the trade could not be financed to maturity. That is the *limits to arbitrage*: the basis measures the price of balance sheet, not free money.

**Not a perfect hedge even without funding.** For a bond bought at price $P$ and protected with notional equal to face value, default brings $100$ and not $P$. A premium bond therefore loses $P-100$, and a discount bond gains.

### 13.4 Exact Loss Distributions: the Andersen–Sidenius–Basu Recursion
**Problem.** With different $Q_i(t)$, $\rho_i$ and notionals, equation (25.7) no longer applies. Monte Carlo inside a calibration loop is slow and noisy.

**Solution.** Conditional on $F$ defaults are independent, so add names one at a time. Express each loss as an integer number $u_i$ of a common loss unit. With $p_i=Q_i(t\mid F)$ and $P_i(\ell)$ the probability that the first $i$ names lose $\ell$ units:
$$\boxed{P_i(\ell)=(1-p_i)\,P_{i-1}(\ell)+p_i\,P_{i-1}(\ell-u_i)},\qquad P_0(0)=1$$

| Property | Comment |
|---|---|
| **Exact** | No sampling error for a given $F$; the only approximations are bucketing and quadrature |
| **Cost** | $O(n\times\text{number of buckets})$ per factor node and date, against $2^n$ for enumeration |
| **Stable** | Every term is non-negative, so no cancellation |
| **Fast deltas** | One name can be removed by reversing the recursion: $P_{-i}(\ell)=\dfrac{P(\ell)-p_iP_{-i}(\ell-u_i)}{1-p_i}$ (unstable when $p_i$ is near $1$; then rebuild instead) |

**Five-name example.** $p=(1\%,2\%,3\%,5\%,10\%)$, $u=(1,1,2,1,3)$:

| After adding | $P(0)$ | $P(1)$ | $P(2)$ | $P(3)$ | $P(4)$ | $P(5)$ | $P(6)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Name 1 | 0.990000 | 0.010000 | 0 | 0 | 0 | 0 | 0 |
| Name 2 | 0.970200 | 0.029600 | 0.000200 | 0 | 0 | 0 | 0 |
| Name 3 | 0.941094 | 0.028712 | 0.029300 | 0.000888 | 0.000006 | 0 | 0 |
| Name 4 | 0.894039 | 0.074331 | 0.029271 | 0.002309 | 0.000050 | 0 | 0 |
| Name 5 | **0.804635** | **0.066898** | **0.026344** | **0.091482** | **0.007478** | **0.002927** | **0.000231** |

Enumerating all $2^5=32$ default patterns gives the same distribution to within $10^{-17}$. For 125 identical names the recursion matches the binomial formula to within $10^{-14}$.

**Does heterogeneity matter?** Take 125 names with spreads of $15$, $35$, $70$, $140$ and $320$ bp for $50$, $40$, $20$, $10$ and $5$ names. The intrinsic index spread is $50.8$ bp. Compare with a homogeneous portfolio at the same index level ($\rho=0.15$, $r=3.5\%$; spreads in bp):

| Tranche | 0–3% | 3–6% | 6–9% | 9–12% | 12–22% |
|---|---:|---:|---:|---:|---:|
| Heterogeneous (recursion) | 1,867 | 338 | 80 | 20 | 2.1 |
| Homogeneous (binomial) | 1,741 | 357 | 102 | 32 | 4.4 |

Heterogeneity moves risk into the equity tranche. A few risky names default early almost regardless of the economy.

**Large homogeneous portfolio (LHP) approximation.** As $n\to\infty$ the loss given $F$ becomes certain, $L(F)=(1-R)\,Q(t\mid F)$. This is Vasicek's result, which also underlies the Basel credit capital formula. For Example 25.2 (spreads in bp):

| Tranche | 0–3% | 3–6% | 6–9% | 9–12% | 12–22% |
|---|---:|---:|---:|---:|---:|
| Exact, $n=125$ | 1,714 | 348 | 98 | 30 | 4.1 |
| LHP, $n=\infty$ | 1,834 | 313 | 81 | 23 | 2.9 |

LHP removes name-by-name noise, so it understates senior risk by up to about $30\%$ here. It is useful for intuition, not for trading.

### 13.5 Base Correlation Interpolation and Arbitrage
Let $EL(X)$ be the PV of expected loss on $[0,X]$ as a fraction of the portfolio. It can be written $EL(X)=\mathbb E[\min(L,X)]$ (discounted and summed over dates), so
$$\frac{dEL}{dX}=\Pr(L>X)\ge0,\qquad \frac{d^2EL}{dX^2}=-f_L(X)\le0$$

$$\boxed{EL(0)=0,\qquad EL\text{ increasing},\qquad EL\text{ concave},\qquad EL(1)=\text{index protection leg}}$$

When $\rho$ varies with $X$, the chain rule shows the danger:
$$\frac{d}{dX}EL(X,\rho(X))=\underbrace{\frac{\partial EL}{\partial X}}_{>0}+\underbrace{\frac{\partial EL}{\partial\rho}}_{<0}\times\underbrace{\rho'(X)}_{>0\text{ (skew)}}$$
If the skew is steep enough, the second term wins and the total becomes **negative**. That is a negative expected loss on a thin tranche. A **kink** in $\rho(X)$ makes the derivative jump, and that breaks concavity.

**Test on Hull's own January 2007 data.** Loss per one-point tranchelet ($10^{-4}$ percent of portfolio principal):

| Tranchelet | 4–5 | 5–6 | 6–7 | 8–9 | 9–10 | 11–12 | 12–13 | 17–18 | 19–20 | 20–21 | 21–22 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Linear** in base correlation | 160 | 73 | **88** | 27 | **38** | 15 | **35** | 4 | **−3** | **−5** | **−8** |
| Natural cubic spline in base correlation | 158 | 92 | 68 | 43 | 32 | 21 | 18 | 8 | 4 | 2 | 0 |
| Monotone cubic in **expected loss** | 178 | 107 | 73 | 40 | 32 | 19 | 14 | 8 | 8 | 8 | 9 |

- **Linear interpolation of base correlation** breaks concavity at $6\%$, $9\%$ and $12\%$, and gives **negative** losses above about $19\%$. A 20–21% tranchelet would have a negative spread.
- **A cubic spline** removes the kinks. Inside $3$–$22\%$ it happens to pass here, but only just: its loss is practically zero by $22\%$. **Extrapolated** past $22\%$ it fails at once, turning negative from $22$–$24\%$ onward, and by $40\%$ the correlation reaches $98.9\%$. A smooth curve does not guarantee absence of arbitrage.
- **Interpolating expected loss** cannot produce negative losses when a monotone method is used. The slight rise at the end (from $7$ at 18–19% to $9$) is not caused by the interpolation. It is the inconsistency in the quotes themselves identified in [12.7](#127-why-no-constant-recovery-model-can-fit-these-quotes-exactly). A monotone cubic enforces "increasing" but not "concave", so concavity must be checked or imposed separately.

**Practical recipe:**
1. Convert quotes to $EL$ at the standard points, including $EL(0)=0$ and $EL(1)=$ index leg.
2. Check that the slopes between points decrease. If they do not, adjust within bid–ask.
3. Interpolate $EL$ with a monotone, concavity-preserving scheme.
4. Do this for *every payment date*, and check that $EL$ also increases with time.
5. Convert back to base correlation only for reporting.

### 13.6 First-to-Default Bounds: $\rho=1$ versus $\rho=0$
**Claim.** For names with a common recovery $R$, flat hazard rates $\lambda_i$ and a continuously paid premium:
$$\boxed{\max_is_i\ \le\ s_{\text{FtD}}(\rho)\ \le\ \sum_is_i\qquad(0\le\rho\le1)}$$
The lower bound is attained at $\rho=1$ and the upper at $\rho=0$.

**Step 1. The spread is a decreasing function of the survival curve.** Let $S_1(t)=\Pr(\tau_{\min}>t)$ be the probability of no default by $t$. Integrating by parts with $P(0,t)=e^{-rt}$:
$$s_{\text{FtD}}=(1-R)\,\frac{1-e^{-rT}S_1(T)-r\int_0^Te^{-rt}S_1(t)\,dt}{\int_0^Te^{-rt}S_1(t)\,dt}$$
With $r\ge0$, raising $S_1$ at any date lowers the numerator (or leaves it unchanged) and raises the denominator. So a higher survival curve means a lower spread.

**Step 2. Bound the survival curve.** Write $S_i(t)=e^{-\lambda_it}$.
- *Upper bound (any joint distribution):* "no default at all" is contained in "name $i$ survives", so $S_1(t)\le\min_iS_i(t)$.
- *Lower bound ($\rho\ge0$):* by Slepian's inequality for Gaussian vectors, non-negative correlation raises joint survival, so $S_1(t)\ge\prod_iS_i(t)$.

**Step 3. Evaluate the ends.**
- **$\rho=1$:** all names are driven by one variable, so $S_1(t)=\min_iS_i(t)=e^{-\lambda_{\max}t}$. The hazard rate is $\lambda_{\max}$, and the triangle gives $s_{\text{FtD}}=(1-R)\lambda_{\max}=\max_is_i$. The riskiest name always goes first.
- **$\rho=0$:** $S_1(t)=\prod_ie^{-\lambda_it}=e^{-(\sum\lambda_i)t}$, so $s_{\text{FtD}}=(1-R)\sum_i\lambda_i=\sum_is_i$. $\blacksquare$

> **Is $\sum_is_i$ only a small-$\lambda$ limit?** With flat hazard rates and continuous premiums it is **exact for any** $\lambda$, because hazard rates of independent names add. The small-$\lambda$ qualification is needed for discrete payment dates, sloped hazard curves, or when multiplying *probabilities*: $1-\prod(1-Q_i)\approx\sum Q_i$. In Example 25.3's annual setup the $\rho=0$ spread is $1{,}223$ bp, against $10\times123=1{,}230$.

**Numerical check.** Five names at $50$, $80$, $120$, $200$ and $300$ bp ($R=40\%$, $r=5\%$, 5 years, continuous premium):

| $\rho$ | 0 | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 | 0.95 | 0.99 | 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $s_{\text{FtD}}$ (bp) | **750.0** | 703.3 | 657.2 | 611.7 | 522.5 | 433.9 | 342.2 | 318.3 | 301.0 | **300.0** |

The ends are $\sum s_i=750$ and $\max s_i=300$. A practical rule: quote first-to-default as a percentage of the sum of spreads. Here $\rho=0.3$ gives $82\%$.

### 13.7 Tranche Deltas and Leverage
A tranche seller hedges with the index. The delta is the change in tranche value divided by the change in index value (per unit of notional) when the index spread moves by $1$ bp. For Example 25.2 at $\rho=0.15$, with each tranche paying its breakeven running spread:

| Tranche | 0–3% | 3–6% | 6–9% | 9–12% | 12–22% | 22–100% |
|---|---:|---:|---:|---:|---:|---:|
| Delta (index notional per unit of tranche notional) | 23.0 | 11.4 | 4.6 | 1.8 | 0.3 | 0.0 |

With the market convention of $500$ bp running plus upfront, the equity delta is $17.1$. Selling $\$10$ million of 3–6% protection therefore needs about $\$114$ million of index protection as a hedge.

**What delta hedging leaves behind:** *correlation risk* (the whole market skew can move), *idiosyncratic default risk* (one name gapping hurts equity far more than the index hedge pays), and *convexity*. In May 2005, General Motors and Ford were downgraded. Hedge funds that had sold equity protection and hedged with mezzanine tranches lost on **both** sides as implied correlations moved.

---

## 14. Complete Worked Solutions to All Practice Questions (25.1–25.30)

> **Conventions.** Unless stated otherwise: notional $\$1$, continuous compounding, defaults at the midpoint of each payment interval, and $A,B,C$ as in [3.2](#32-the-general-formula). Questions are paraphrased. Every number was recomputed at full precision in Python.

### Question 25.1
**Problem:** Explain the difference between a regular CDS and a binary CDS.

**Solution:**
Both protect against default by a reference entity, with the buyer paying a spread until maturity or default. They differ in the payoff:
- **Regular CDS:** pays $L(1-R)$, which depends on the recovery rate found after default.
- **Binary CDS:** pays a **fixed dollar amount**, whatever the recovery.

The regular CDS hedges a bondholder's actual loss. The binary CDS is a pure bet on whether default happens, so its value is sensitive to the recovery assumption used to imply default probabilities.

---

### Question 25.2
**Problem:** 5-year CDS, quarterly payments at 60 bp per year, principal $\$300$ million, cash settled. Default occurs after 4 years and 2 months, and the cheapest deliverable bond is worth 40% of face value. List the seller's cash flows.

**Solution:**

| Time | Seller's cash flow | Calculation |
|---|---:|---|
| Months 3, 6, 9, …, 48 (16 payments) | $+\$450{,}000$ each | $0.0060\times0.25\times\$300\text{m}$ |
| Month 50 (default): final accrual | $+\$300{,}000$ | $0.0060\times\frac{2}{12}\times\$300\text{m}$ |
| Month 50 (shortly after default): payoff | $-\$180{,}000{,}000$ | $(1-0.40)\times\$300\text{m}$ |

In total the seller receives $16\times\$450{,}000+\$300{,}000=\$7.5$ million and pays $\mathbf{\$180}$ **million**. No payments are made after the default. Exact amounts vary slightly with day counts.

---

### Question 25.3
**Problem:** Explain the difference between a cash CDO and a synthetic CDO.

**Solution:**
- **Cash CDO:** a portfolio of bonds is *bought* and its cash flows are allocated to tranches by a waterfall. Investors must fund the bonds at the start.
- **Synthetic CDO:** the originator *sells CDS protection* on a portfolio of companies. Spread income and default losses are allocated to the tranches. No funding is needed in principle, although tranche principal is almost always posted as collateral.

They are close substitutes because a long corporate bond position has similar risk to selling CDS protection on the issuer.

---

### Question 25.4
**Problem:** Explain "single-tranche trading".

**Solution:**
Two parties trade protection on **one tranche** of a reference portfolio, such as 3–6% of iTraxx Europe. The underlying CDS portfolio is never created and the other tranches need not be sold. The portfolio is used only as a reference for calculating cash flows: the buyer pays the tranche spread on the remaining tranche principal, and the seller pays the losses that fall in the tranche. The dealer manages the resulting risk by delta hedging.

---

### Question 25.5
**Problem:** What is a first-to-default CDS? Does its value rise or fall as default correlation increases?

**Solution:**
It gives protection on a basket of names but pays only for the **first** default, after which it terminates.

Its value to the protection buyer **decreases** as correlation rises. The payoff requires at least one default. With low correlation defaults are scattered, so at least one is quite likely. With high correlation the names tend to survive together or default together, so scenarios with no default at all become more common. In Hull's 100-name example the probability of at least one default falls from $86.74\%$ at zero correlation to $2\%$ at perfect correlation.

---

### Question 25.6
**Problem:** Explain risk-neutral versus real-world default probabilities. Which should be used for valuing CDSs?

**Solution:**
- **Risk-neutral** probabilities are implied from market prices (bond yields or CDS spreads). Used with risk-free discounting, they reproduce those prices.
- **Real-world** probabilities are estimated from historical default data. They are used for scenario analysis, risk limits and regulatory capital.

Risk-neutral probabilities are higher, because investors demand extra return for risk that cannot be diversified away: defaults cluster in bad economic times. **CDSs should be valued with risk-neutral probabilities**, since the calculation discounts expected payoffs at the risk-free rate.

---

### Question 25.7
**Problem:** Why can a total return swap be useful as a financing tool?

**Solution:**
Suppose a company wants to finance the purchase of a bond. A financial institution buys the bond and enters into a TRS in which it pays the bond's total return and receives floating plus a spread. The company is in the same position as if it had borrowed at floating plus the spread to buy the bond.

The arrangement suits the institution because it **keeps ownership of the bond**. If the company defaults, there is no legal process to seize collateral. Its credit exposure is therefore smaller than under a loan secured by the bond, and the company may obtain cheaper financing.

---

### Question 25.8
**Problem:** $r=7\%$, $R=30\%$, $\lambda=3\%$, defaults halfway through each year, 5-year CDS with annual payments. Estimate the spread.

**Solution:**

| Year | Survival | Default prob. | PV payment | PV accrual | PV payoff |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.9704 | 0.0296 | $0.9048s$ | $0.0143s$ | 0.0200 |
| 2 | 0.9418 | 0.0287 | $0.8187s$ | $0.0129s$ | 0.0181 |
| 3 | 0.9139 | 0.0278 | $0.7408s$ | $0.0117s$ | 0.0164 |
| 4 | 0.8869 | 0.0270 | $0.6703s$ | $0.0106s$ | 0.0148 |
| 5 | 0.8607 | 0.0262 | $0.6065s$ | $0.0096s$ | 0.0134 |
| **Total** | | | $\mathbf{3.7412s}$ | $\mathbf{0.0590s}$ | **0.0826** |

$$s=\frac{0.0826}{3.7412+0.0590}=0.0217=\mathbf{217\text{ bp}}$$
*Check:* the credit triangle gives $0.7\times3\%=210$ bp, slightly lower as expected for annual payments in arrears.

---

### Question 25.9
**Problem:** What is the swap in 25.8 worth per dollar of notional to the protection buyer if its spread is 150 bp?

**Solution:**
$$V_{\text{buyer}}=C-s_0(A+B)=0.0826-0.0150\times3.8002=\mathbf{0.0256}$$
The buyer gains $2.56\%$ of notional, because the contract costs $150$ bp when protection is now worth $217$ bp. *Check:* $(0.02173-0.0150)\times3.8002=0.0256$.

---

### Question 25.10
**Problem:** What is the spread in 25.8 if the CDS is binary?

**Solution:**
The payoff leg loses the factor $1-R$: $0.0826/0.7=0.1180$.
$$s=\frac{0.1180}{3.8002}=0.0310=\mathbf{310\text{ bp}}$$
*Check:* $217.3/0.7=310.5$ bp.

---

### Question 25.11
**Problem:** How does a 5-year $n$th-to-default CDS work? For 100 names, each with a 1% default probability per year, what happens to its value as correlation rises when (a) $n=1$ and (b) $n=25$?

**Solution:**
The buyer pays a spread until the $n$th default or 5 years, whichever is first. If the $n$th default occurs within 5 years, the seller pays as in a regular CDS on that name, and the contract ends.

The 5-year default probability per name is $1-0.99^5=4.90\%$, so $4.9$ defaults are expected.

- **(a) $n=1$: value decreases.** With zero correlation $P(\ge1)=99.34\%$, so a payoff is almost certain. Higher correlation makes "no defaults" more likely.
- **(b) $n=25$: value increases.** With zero correlation 25 defaults are essentially impossible, at about $10^{-11}$. Higher correlation creates scenarios with very many defaults.

**Verification** with the Gaussian copula ($R=40\%$, $r=5\%$ assumed for the payoff values):

| $\rho$ | $P(\ge1)$ | $P(\ge25)$ | PV of payoff, $n=1$ | PV of payoff, $n=25$ |
|---:|---:|---:|---:|---:|
| 0 | 99.34% | 0.00% | 0.5662 | 0.0000 |
| 0.2 | 84.28% | 1.25% | 0.4711 | 0.0063 |
| 0.4 | 65.37% | 4.02% | 0.3616 | 0.0207 |
| 0.6 | 46.51% | 5.89% | 0.2552 | 0.0309 |
| 0.8 | 27.98% | 6.65% | 0.1521 | 0.0351 |
| 0.95 | 13.20% | 6.19% | 0.0709 | 0.0307 |

**Refinement:** as $\rho\to1$ both probabilities converge to $4.90\%$. So for $n=25$ the value rises over the realistic range of correlations, but dips slightly near perfect correlation.

---

### Question 25.12
**Problem:** Give the formula relating a CDS payoff to notional and recovery rate.

**Solution:**
$$\text{Payoff}=\mathbf{L(1-R)}$$
Here $L$ is the notional and $R$ the recovery rate (the value of the cheapest-to-deliver bond just after default, as a fraction of face value). For $L=\$100$ million and $R=35\%$ the payoff is $\$65$ million.

---

### Question 25.13
**Problem:** Show that a new plain vanilla CDS spread is $(1-R)$ times the spread on a similar new binary CDS.

**Solution:**
Let $q_i$ be the default probability in interval $i$ and $v(\bar t_i)$ the discount factor. The premium legs $A+B$ are **identical**, since they depend only on survival, timing and discounting. The payoff legs are:
$$C_{\text{binary}}=\sum_iq_iv(\bar t_i),\qquad C_{\text{vanilla}}=(1-R)\sum_iq_iv(\bar t_i)=(1-R)\,C_{\text{binary}}$$
Dividing both by the same $A+B$:
$$s_{\text{vanilla}}=\frac{(1-R)C_{\text{binary}}}{A+B}=\mathbf{(1-R)\,s_{\text{binary}}}\qquad\blacksquare$$
*Check from the text:* $0.6\times205=123$ bp. This assumes $R$ is constant and independent of default timing.

---

### Question 25.14
**Problem:** Verify that a 100 bp spread in the Table 25.1–25.4 example implies a hazard rate of 1.63%. How does it change if $R=20\%$? Check proportionality to $1/(1-R)$.

**Solution:**
Solve $C(\lambda)/[A(\lambda)+B(\lambda)]=0.0100$ numerically with $r=5\%$ and annual payments:

| $R$ | Implied $\lambda$ | $\lambda(1-R)$ |
|---:|---:|---:|
| 40% | $1.626\%\approx\mathbf{1.63\%}$ | 0.976% |
| 20% | $\mathbf{1.22\%}$ (1.219%) | 0.975% |

**Proportionality test:**
$$\frac{\lambda_{20\%}}{\lambda_{40\%}}=\frac{1.2193}{1.6259}=0.7499\qquad\text{versus}\qquad\frac{1/(1-0.2)}{1/(1-0.4)}=\frac{0.6}{0.8}=0.7500\ \checkmark$$
With a lower recovery each default costs more, so fewer defaults are needed to justify the same spread.

---

### Question 25.15
**Problem:** A company receives the total return on a corporate bond paying a 5% coupon and pays floating. How does this differ from a regular swap of 5% for floating?

**Solution:**

| | Total return swap | Regular interest rate swap |
|---|---|---|
| Company receives | The bond's **actual** return: coupons while paid, plus gains or minus losses in value | A certain 5% on the notional |
| If the bond price falls | Company pays the decline | No effect |
| If the issuer defaults | Coupons stop, and the company pays par minus the bond's market value | No effect; the swap continues |
| Risks taken | Interest rate risk **and the issuer's credit risk** | Interest rate risk, plus counterparty risk |

---

### Question 25.16
**Problem:** Explain how forward contracts and options on CDSs are structured.

**Solution:**
- **Forward CDS:** an *obligation* to buy or sell protection on a given entity, for a given spread and life, starting at a future time $T$.
- **CDS option:** the *right* to do so. A call gives the right to buy protection at a strike spread, and is exercised if the market spread at $T$ is higher. A put gives the right to sell protection, and is exercised if the market spread is lower. The premium is paid up front.

Both are usually structured to **cease to exist if the reference entity defaults before $T$**.

---

### Question 25.17
**Problem:** "The position of a buyer of a CDS is similar to that of someone long a risk-free bond and short a corporate bond." Explain.

**Solution:**
Consider par bonds of the same maturity, with yields $r$ and $y$:

| | Long risk-free, short corporate | CDS protection buyer |
|---|---|---|
| Initial cost | $-100+100=0$ | 0 |
| Each year before default | Receive $r$, pay $y$: net $-(y-r)$ | Pay $s\approx y-r$ |
| At default | Risk-free bond worth about 100; buy back the corporate at $100R$: gain $100(1-R)$ | Receive $100(1-R)$ |
| No default | Par amounts cancel | No payoff |

The cash flows match, so the statement is correct as an approximation. It ignores accrued interest, changes in the value of the risk-free bond at the default date, and the cost of shorting the corporate bond.

---

### Question 25.18
**Problem:** Why is there a potential asymmetric information problem in CDSs?

**Solution:**
The payoff depends on the default of one particular company, and some participants know more than others about it. A bank that lends to, advises or underwrites for the company may have better information than an outside protection seller. There is no comparable advantage with interest rates, exchange rates or equity indices. Sellers may therefore fear that buyers are better informed (*adverse selection*). Financial institutions reply that protection decisions are normally made by risk managers without access to special information elsewhere in the firm.

---

### Question 25.19
**Problem:** Does using real-world rather than risk-neutral default probabilities overstate or understate a CDS's value?

**Solution:**
It **understates the value of the protection**. Real-world probabilities are lower than risk-neutral ones, so the expected payoff is too small. The estimated par spread is too low as well, and the expected premium payments are slightly too large.

*Illustration with the text's example:* if the real-world hazard rate were $0.5\%$ rather than $2\%$, the calculated spread would be about $31$ bp instead of $123$ bp. A buyer's position would look too cheap, and a seller's too attractive.

---

### Question 25.20
**Problem:** What is the difference between a total return swap and an asset swap?

**Solution:**
- **Asset swap:** the bond's *promised coupons* are exchanged for floating plus a spread. Changes in the bond's value are not exchanged. The bond's owner keeps the default risk, and the interest rate swap **continues even if the bond defaults**.
- **Total return swap:** *all* the bond's return is exchanged for floating plus a spread, including gains, losses and default losses. Credit risk passes to the receiver, and the swap usually **terminates on default**.

An asset swap removes interest rate risk and leaves credit risk with the owner. A TRS transfers both.

---

### Question 25.21
**Problem:** One-factor Gaussian copula, 125 names, 5-year default probability 3%, correlation 0.2. For $F=-2,-1,0,1,2$ find (a) the conditional default probability and (b) the probability of more than 10 defaults.

**Solution:**
With $N^{-1}(0.03)=-1.8808$:
$$Q(5\mid F)=N\left(\frac{-1.8808-\sqrt{0.2}\,F}{\sqrt{0.8}}\right),\qquad \Pr(k>10\mid F)=1-\sum_{k=0}^{10}\binom{125}{k}Q^k(1-Q)^{125-k}$$

| $F$ | (a) Conditional default probability | Expected defaults | (b) $P(\text{more than }10)$ |
|---:|---:|---:|---:|
| $-2$ | **13.506%** | 16.9 | **0.9593** |
| $-1$ | **5.449%** | 6.8 | **0.0798** |
| $0$ | **1.774%** | 2.2 | $\mathbf{1.6\times10^{-5}}$ |
| $1$ | **0.462%** | 0.6 | $\mathbf{2.4\times10^{-11}}$ |
| $2$ | **0.096%** | 0.1 | $\mathbf{1.1\times10^{-18}}$ |

Almost all the risk of many defaults comes from bad states of the common factor. At $F=0$ the conditional probability is $1.77\%$, *below* the average of $3\%$, because the average is pulled up by the bad states.

---

### Question 25.22
**Problem:** Explain the difference between base correlation and compound correlation.

**Solution:**
- **Compound correlation** makes the model price of *one* tranche, such as 6–9%, equal to its market price.
- **Base correlation** makes the model price of the *first-loss* tranche $0$–$X\%$ consistent with the market. Its expected loss is obtained by accumulating the losses of the standard tranches up to $X$.

Compound correlations usually show a smile, while base correlations rise with $X$ (a skew). Compound correlation may be non-unique or may not exist for mezzanine tranches. Base correlation has at most one solution, because expected loss on a first-loss tranche always falls as correlation rises.

---

### Question 25.23
**Problem:** In Example 25.2, what is the 9–12% tranche spread with a correlation of 0.15?

**Solution:**
$n_L=0.09\times125/0.6=18.75$ and $n_H=0.12\times125/0.6=25$, so losses begin with the 19th default and the tranche is gone at the 25th. With $\lambda=0.8297\%$ and $M=60$:
$$A=4.5479,\qquad B=0.0017,\qquad C=0.01375$$
$$s=\frac{0.01375}{4.5479+0.0017}=0.00302=\mathbf{30\text{ bp}}$$
(Unrounded: $30.23$ bp; using the rounded hazard rate $0.83\%$ gives $30.26$ bp.)

---

### Question 25.24
**Problem:** $r=6\%$, $R=20\%$, 2-year CDS with semiannual payments. Unconditional default probabilities are 1% at 0.25 and 0.75 years, and 1.5% at 1.25 and 1.75 years. Find the spread, and the spread for a binary CDS.

**Solution:**
Semiannual payments are $0.5s$. The accrual at each default time is $0.25s$.

| Payment date | Survival | PV payment | Default time | Default prob. | PV of accrual | PV of $\$1$ on default |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.990 | $0.4804s$ | 0.25 | 0.010 | $0.0025s$ | 0.00985 |
| 1.0 | 0.980 | $0.4615s$ | 0.75 | 0.010 | $0.0024s$ | 0.00956 |
| 1.5 | 0.965 | $0.4410s$ | 1.25 | 0.015 | $0.0035s$ | 0.01392 |
| 2.0 | 0.950 | $0.4213s$ | 1.75 | 0.015 | $0.0034s$ | 0.01350 |
| **Total** | | $\mathbf{1.8041s}$ | | | $\mathbf{0.0117s}$ | **0.04683** |

$$s_{\text{vanilla}}=\frac{0.8\times0.04683}{1.8041+0.0117}=\frac{0.03747}{1.8158}=0.0206=\mathbf{206\text{ bp}}$$
$$s_{\text{binary}}=\frac{0.04683}{1.8158}=0.0258=\mathbf{258\text{ bp}}$$
*Check:* $206.3/257.9=0.8=1-R$ ✓

---

### Question 25.25
**Problem:** $r=5\%$, defaults halfway through the year, annual payments. The 5-year vanilla spread is 120 bp and the 5-year binary spread is 160 bp. Estimate $R$ and $\lambda$.

**Solution:**
**Recovery**, from Question 25.13:
$$1-R=\frac{120}{160}=0.75\quad\Longrightarrow\quad R=\mathbf{25\%}$$
**Hazard rate:** solve $s_{\text{binary}}(\lambda)=0.0160$ numerically:
$$\lambda=\mathbf{1.56\%}\text{ per year}$$
*Check:* $\lambda=1.5608\%$ with $R=25\%$ gives a vanilla spread of exactly $120.0$ bp. The binary spread gives a rough estimate directly, since $s_{\text{binary}}\approx\lambda$.

---

### Question 25.26
**Problem:** How would you expect the returns offered on synthetic CDO tranches to change when the correlation between the bonds rises?

**Solution:**
- **Equity:** the required return **falls**. Very good outcomes with no losses become more likely, and equity is already wiped out in bad ones.
- **Senior:** the required return **rises**. Extreme losses that reach the senior tranche become more likely.
- **Mezzanine:** **ambiguous**. It typically rises from low correlations and falls at high ones.

Total expected loss does not change; correlation only redistributes it. In the Example 25.2 portfolio, moving $\rho$ from $0.15$ to $0.50$ changes the spreads as follows: 0–3% from $1{,}714$ to $856$ bp, 3–6% from $348$ to $343$ bp (after peaking near $374$), and 12–22% from $4$ to $64$ bp. With perfect correlation and zero recovery, all tranches are equally risky.

---

### Question 25.27
**Problem:** The 5-year risk-free yield is 7%, company X's 5-year bond yields 9.5%, and 5-year CDS protection on X costs 150 bp. What arbitrage exists? What if the CDS spread were 300 bp?

**Solution:**
The bond spread is $9.5\%-7\%=250$ bp.

**(a) CDS at 150 bp: protection is cheap.**
1. Borrow at the risk-free rate of $7\%$.
2. Buy the corporate bond, earning $9.5\%$.
3. Buy CDS protection, costing $1.5\%$.

$$9.5\%-1.5\%-7\%=\mathbf{+1.0\%\text{ per year}}$$
If X defaults, the CDS exchanges the bond for its face value, which repays the loan.

**(b) CDS at 300 bp: protection is expensive.**
1. Short the corporate bond, paying $9.5\%$.
2. Sell CDS protection, receiving $3\%$.
3. Invest the short-sale proceeds at $7\%$.

$$7\%+3\%-9.5\%=\mathbf{+0.5\%\text{ per year}}$$
If X defaults, the seller pays par for the bond and uses it to close the short position.

**Caveats:** this assumes par bonds, borrowing at the risk-free rate, costless shorting and no counterparty risk. Part (a) is a *negative basis trade*, and [13.3](#133-the-cdsbond-basis) shows how funding costs can eliminate the profit.

---

### Question 25.28
**Problem:** In Example 25.3, what is the spread for (a) a first-to-default CDS and (b) a second-to-default CDS?

**Solution:**
The method is that of [11.5](#115-example-253-a-third-to-default-cds), with $k=1$ and $k=2$ (10 names, $\lambda=2\%$, $\rho=0.3$, $R=40\%$, $r=5\%$, annual payments, $M=60$):

| | PV payoffs $C$ | PV payments $A$ | PV accruals $B$ | Spread |
|---|---:|---:|---:|---:|
| **(a) First** | 0.2602 | 2.9325 | 0.2168 | **0.0826 = 826 bp** |
| **(b) Second** | 0.1264 | 3.7428 | 0.1053 | **0.0328 = 328 bp** |
| Third (Hull) | 0.0629 | 4.0580 | 0.0524 | 0.0153 = 153 bp |

*Checks:* the first-to-default spread lies between the single-name spread ($123$ bp) and ten times it ($1{,}230$ bp). The payoff PVs for $k=1,\dots,10$ add up to ten times the single-name payoff, $10\times0.0506=0.506$ ✓.

---

### Question 25.29
**Problem:** In Example 25.2, what is the 6–9% tranche spread with a correlation of 0.15?

**Solution:**
$n_L=0.06\times125/0.6=12.5$ and $n_H=18.75$: losses begin with the 13th default and the tranche is gone at the 19th. With $\lambda=0.8297\%$, $r=3.5\%$, quarterly payments and $M=60$ (30 integration points in DerivaGem):
$$A=4.4977,\qquad B=0.0055,\qquad C=0.0443$$
$$s=\frac{0.0443}{4.4977+0.0055}=0.0098=\mathbf{98\text{ bp}}$$
(Unrounded: $98.35$ bp. With 10-point Gauss–Hermite quadrature, $M=10$, the result is $96.28$ bp, so the coarser grid costs about 2 bp.)

---

### Question 25.30
**Problem:** On January 31, 2008 the 5-year iTraxx index was 77 bp. With $r=5\%$, $R=40\%$ and quarterly payments, find the hazard rate. Then, with 10 integration points, imply base correlations for each tranche from Table 25.6.

**Solution:**
**Step 1. Hazard rate.** Solving the quarterly CDS formula for $77$ bp gives $\lambda=\mathbf{1.275\%}$.

**Step 2. Compound correlations.** DerivaGem's 10 integration points mean $M=20$. For equity solve $C-0.05(A+B)=0.3098$; for the others solve $C/(A+B)=s$.

**Step 3. Accumulate expected losses.** For example, 0–3% contributes $0.46376\times3\%=1.3913\%$ of the portfolio, and 3–6% adds $0.12982\times3\%=0.3894\%$.

**Step 4. Solve for the base correlations.**

| Tranche | Quote | Compound $\rho$ | $C_q$ | Cumulative PV of loss | Base tranche | **Base correlation** |
|---|---:|---:|---:|---:|---|---:|
| 0–3% | 30.98% + 500 bp | 40.2% | 0.46376 | 1.3913% | 0–3% | **40.2%** |
| 3–6% | 316.90 bp | 84.3% | 0.12982 | 1.7807% | 0–6% | **52.1%** |
| 6–9% | 212.40 bp | 11.4% (also 79.2%) | 0.09071 | 2.0528% | 0–9% | **58.2%** |
| 9–12% | 140.00 bp | 22.0% | 0.06021 | 2.2335% | 0–12% | **60.5%** |
| 12–22% | 73.60 bp | 33.4% | 0.03197 | 2.5531% | 0–22% | **73.1%** |

**Checks and comments:**
1. **Direct bootstrapping**, which avoids compound correlations, gives $40.2\%$, $52.1\%$, $58.3\%$, $60.6\%$ and $73.3\%$. The two methods agree closely.
2. **More integration points** ($M=60$) give $40.1\%$, $52.0\%$, $57.2\%$, $61.5\%$ and $73.4\%$. Ten points are therefore accurate to about one percentage point at these high correlations.
3. **Non-uniqueness:** the 6–9% tranche has two compound correlations. The lower one is used here. On a fine grid the second root is at $93.2\%$ rather than $79.2\%$, so its location with 10 points is a numerical artefact.
4. **Compared with January 2007** (17.7%, 28.4%, 36.5%, 43.2%, 60.5%), every base correlation is higher: the market priced in much more systemic risk.
5. **What is left for 22–100%:** the whole index has a PV of loss of $3.2839\%$, so $3.2839\%-2.5531\%=0.7308\%$, or $22\%$ of all expected loss, falls on a tranche that would once have been regarded as nearly riskless.

---

## 15. Python Toolkit

The block below is self-contained (NumPy and SciPy). Running it re-checks the main results in this guide and finishes in a few seconds.

```python
import numpy as np
from math import sqrt, exp, log, floor, pi
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.special import gammaln

# ---------- single-name CDS (Section 25.2) ----------
def cds_legs(lam, R, r, T, m=1):
    """A, B (per unit spread) and C; m payments a year, mid-period defaults."""
    t = np.arange(int(round(T * m)) + 1) / m
    S = np.exp(-lam * t); q = -np.diff(S); mid = (t[1:] + t[:-1]) / 2
    A = S[1:] @ np.exp(-r * t[1:]) / m
    U = q @ np.exp(-r * mid)                      # PV of $1 at default
    return A, 0.5 / m * U, (1 - R) * U

def cds_spread(*a, **k):
    A, B, C = cds_legs(*a, **k); return C / (A + B)

def implied_hazard(s, R, r, T, m=1):
    return brentq(lambda x: cds_spread(x, R, r, T, m) - s, 1e-8, 5)

# ---------- one-factor Gaussian copula (Section 25.10) ----------
def nodes(M):
    x, h = np.polynomial.hermite.hermgauss(M)
    return sqrt(2) * x, h / sqrt(pi)              # F_k, w_k of eq. (25.12)

def cond_pd(Q, rho, F):                           # eq. (25.5)
    return norm.cdf((norm.ppf(Q) - sqrt(rho) * F) / sqrt(1 - rho))

def binom_pmf(n, q):                              # eq. (25.7), one row per q
    k = np.arange(n + 1); q = np.clip(q, 1e-300, 1 - 1e-16)[:, None]
    c = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return np.exp(c + k * np.log(q) + (n - k) * np.log1p(-q))

def tranche_principal(n, aL, aH, R):              # inside eq. (25.8)
    k = np.arange(n + 1)
    mL, mH = floor(aL * n / (1 - R)) + 1, floor(aH * n / (1 - R)) + 1
    return np.where(k < mL, 1.0, np.where(k >= mH, 0.0,
                    (aH - k * (1 - R) / n) / (aH - aL)))

def tranche_legs(aL, aH, rho, lam, R, r, T=5, m=4, n=125, M=60):
    F, w = nodes(M); t = np.arange(T * m + 1) / m
    p = tranche_principal(n, aL, aH, R)
    E = np.array([1.0] + [w @ binom_pmf(n, cond_pd(1 - exp(-lam * x), rho, F)) @ p
                          for x in t[1:]])
    d = -np.diff(E); C = d @ np.exp(-r * (t[1:] + t[:-1]) / 2)
    return E[1:] @ np.exp(-r * t[1:]) / m, 0.5 / m * C, C       # A, B, C

def tranche_spread(*a, **k):
    A, B, C = tranche_legs(*a, **k); return C / (A + B)

def kth_to_default(k, n, rho, lam, R, r, T=5, M=60):            # annual payments
    F, w = nodes(M); t = np.arange(T + 1)
    P = np.array([0.0] + [w @ binom_pmf(n, cond_pd(1 - exp(-lam * x), rho, F))[:, k:].sum(1)
                          for x in t[1:]])
    U = np.diff(P) @ np.exp(-r * (t[1:] - 0.5))
    return (1 - R) * U / ((1 - P[1:]) @ np.exp(-r * t[1:]) + 0.5 * U)

# ---------- Andersen-Sidenius-Basu recursion (Section 13.4) ----------
def asb(p, units):
    D = np.zeros(sum(units) + 1); D[0] = 1.0
    for pi_, u in zip(p, units):
        new = D * (1 - pi_); new[u:] += pi_ * D[:len(D) - u]; D = new
    return D

# ---------- base correlation, direct bootstrap (Sections 11.6 and 14) ----------
def base_correlations(att, quotes, lam, R, r, M=60):
    """quotes[0] = equity upfront (with 500 bp running); the rest are running spreads."""
    out, prev, lo = [], (0.0, 0.0), 0.0
    for i, (hi, q) in enumerate(zip(att, quotes)):
        def legs(x):
            A, B, C = tranche_legs(0, hi, x, lam, R, r, M=M); return (A + B) * hi, C * hi
        def gap(x):
            ann, c = legs(x); ann -= prev[0]; c -= prev[1]
            return c - 0.05 * ann - q * hi if i == 0 else c - q * ann
        x = brentq(gap, out[-1] if out else 0.01, 0.97, xtol=1e-6)
        out.append(x); prev = legs(x); lo = hi
    return out

if __name__ == "__main__":
    near = lambda x, y, tol: abs(x - y) <= tol or (_ for _ in ()).throw(AssertionError((x, y)))
    near(cds_spread(.02, .4, .05, 5), .0123, 5e-5)                   # Section 25.2
    near(implied_hazard(.01, .4, .05, 5), .0163, 5e-5)               # Q25.14
    near(implied_hazard(.01, .2, .05, 5), .0122, 5e-5)
    near(cds_spread(.03, .3, .07, 5), .0217, 5e-5)                   # Q25.8
    near(cds_spread(.03, 0., .07, 5), .0310, 6e-5)                   # Q25.10 (binary: R = 0)
    near(implied_hazard(.016, 0., .05, 5), .0156, 5e-5)              # Q25.25
    lam = implied_hazard(.00345, .4, .04, 5, 4)                      # Example 25.1
    D = sum(cds_legs(lam, .4, .04, 5, 4)[:2])
    near(D, 4.447, 1e-3); near(100 - 100 * D * (.00345 - .00406), 100.27, .005)
    lam = implied_hazard(.005, .4, .035, 5, 4)                       # Example 25.2
    for (a, b), bp in {(.03, .06): 348, (.06, .09): 98, (.09, .12): 30}.items():
        near(tranche_spread(a, b, .15, lam, .4, .035) * 1e4, bp, .6)
    for k, bp in {1: 826, 2: 328, 3: 153}.items():                   # Example 25.3, Q25.28
        near(kth_to_default(k, 10, .3, .02, .4, .05) * 1e4, bp, .6)
    near(asb([.01, .02, .03, .05, .10], [1, 1, 2, 1, 3])[0], .804635, 1e-6)
    att = [.03, .06, .09, .12, .22]
    b07 = base_correlations(att, [.1034, 41.59e-4, 11.95e-4, 5.6e-4, 2e-4],
                            implied_hazard(.0023, .4, .03, 5, 4), .4, .03)
    b08 = base_correlations(att, [.3098, 316.9e-4, 212.4e-4, 140e-4, 73.6e-4],
                            implied_hazard(.0077, .4, .05, 5, 4), .4, .05, M=20)
    for x, y in zip(b07, [.177, .284, .365, .432, .605]): near(x, y, .001)   # Table 25.8
    for x, y in zip(b08, [.402, .521, .583, .606, .733]): near(x, y, .001)   # Q25.30
    print("All checks passed")
    print("2007 base correlations:", np.round(b07, 3))
    print("2008 base correlations:", np.round(b08, 3))
```

---

## 16. Formula Sheet, Pitfalls & Mastery Checklist

### 16.1 Formula Sheet

| Topic | Formula |
|---|---|
| CDS payoff | $L(1-R)$ |
| Par CDS spread | $s=C/(A+B)$ |
| Mark to market, buyer | $(s_{\text{mkt}}-s_0)(A+B)$ |
| Credit triangle | $s=(1-R)\lambda$ |
| Risky annuity, flat $r,\lambda$ | $\dfrac{1-e^{-(r+\lambda)T}}{r+\lambda}$ |
| Vanilla versus binary | $s_{\text{vanilla}}=(1-R)\,s_{\text{binary}}$ |
| Bond relationship | $s\approx y-r$; basis $=s-(y-r)$ |
| Index spread | Average of $s_i$ weighted by risky annuity |
| Fixed-coupon price | $P=100-100D(s-c)$; buyer pays $100-P$ |
| Conditional default probability | $N\left(\dfrac{N^{-1}[Q(t)]-\sqrt\rho F}{\sqrt{1-\rho}}\right)$ |
| Tranche loss | $\max(L-a_L,0)-\max(L-a_H,0)$ |
| Tranche spread; upfront | $C/(A+B)$; $\ C-s^*(A+B)$ |
| First-to-default bounds | $\max_is_i\le s_{\text{FtD}}\le\sum_is_i$ |
| Exact loss recursion | $P_i(\ell)=(1-p_i)P_{i-1}(\ell)+p_iP_{i-1}(\ell-u_i)$ |

### 16.2 Common Pitfalls
1. **Forgetting the accrual payment** $B$. It is small, but it is part of the premium leg.
2. **Mixing conditional and unconditional default probabilities.** CDS tables use unconditional ones.
3. **Using real-world probabilities** to value a CDS.
4. **Confusing $Q$ as default and $Q$ as survival.** The sign of $\sqrt\rho F$ depends on it.
5. **Reversing the upfront sign.** The buyer *pays* when $s>c$ and *receives* when $s<c$.
6. **Confusing $\rho$ with the factor loading.** The loading is $\sqrt\rho$.
7. **Assuming "higher correlation means more risk"** for every tranche. It is wrong for equity and ambiguous for mezzanine.
8. **Trusting a compound correlation** without looking for a second root.
9. **Interpolating base correlations** without testing expected losses for arbitrage.
10. **Treating the CDS–bond basis as free money.** Check funding, haircuts and counterparty risk first.

### 16.3 Mastery Checklist
Before moving to **Chapter 26 (Exotic Options)**, make sure you can do each of these without notes:

- [ ] List every cash flow of a CDS, with and without default, from both sides.
- [ ] Rebuild Tables 25.1–25.4 from $\lambda$, $r$ and $R$, and reach $123$ bp.
- [ ] Explain why the recovery rate hardly matters for a regular CDS but does for a binary one.
- [ ] Convert a quoted spread to an upfront payment under a 100 or 500 bp coupon, including accrued interest.
- [ ] Explain why a CDS index trades below the simple average of its constituents.
- [ ] Say what happens to CDS forwards and options if the name defaults early, and what front-end protection adds.
- [ ] Explain why a bank prefers a total return swap to a secured loan.
- [ ] Trace losses through a three-tranche synthetic CDO.
- [ ] Derive equation (25.5) and explain why defaults become independent given $F$.
- [ ] Describe the four steps to base correlation, and say why compound correlation can fail.
- [ ] Prove the first-to-default bounds.
- [ ] State the two no-arbitrage conditions on the expected loss curve.
- [ ] Explain why the CDS–bond basis could stay deeply negative in 2008.
