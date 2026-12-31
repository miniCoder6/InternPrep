# Chapter 4: Interest Rates — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 4 (pp. 98–123)

> **Chapter Thesis:** An interest rate means nothing until you state its **compounding frequency**, its **credit quality**, and its **maturity**. Hull builds the main tools of fixed income one at a time. First the **unit** (continuous compounding). Then the **term structure** (zero rates, bootstrapped from bond prices). Then the **implied future** (forward rates and FRAs). Finally the **risk** (duration and convexity). Every derivative priced later in the book is discounted on a zero curve, and since LIBOR was retired that curve comes from **overnight risk-free reference rates** (SOFR, SONIA, €STR, SARON, TONAR), not from Treasuries or LIBOR.

> **Verification note:** The source text was extracted with `pdftotext`, which garbles Pearson's math font (`$`→`+`, `(`→`1`, `)`→`2`, `≥`/`≤`→`7`/`6`, and so on). Every formula below was rebuilt from first principles. **Every number** (Tables 4.1–4.6, Examples 4.1–4.5, the bootstrap, par yield, FRA values, duration/convexity, the Advanced Extensions examples, and all Practice Questions 4.1–4.26) was recomputed in Python. Where Hull rounds, the exact value is shown next to his.

---

## Table of Contents

1. [Big-Picture Map of Chapter 4](#1-big-picture-map-of-chapter-4)
2. [Section 4.1 — Types of Rates](#2-section-41--types-of-rates)
3. [Section 4.2 — Reference Rates: LIBOR and Its Successors](#3-section-42--reference-rates-libor-and-its-successors)
4. [Section 4.3 — The Risk-Free Rate](#4-section-43--the-risk-free-rate)
5. [Section 4.4 — Measuring Interest Rates: Compounding](#5-section-44--measuring-interest-rates-compounding)
6. [Section 4.5 — Zero Rates](#6-section-45--zero-rates)
7. [Section 4.6 — Bond Pricing, Yield & Par Yield](#7-section-46--bond-pricing-yield--par-yield)
8. [Section 4.7 — Determining Zero Rates: The Bootstrap](#8-section-47--determining-zero-rates-the-bootstrap)
9. [Section 4.8 — Forward Rates](#9-section-48--forward-rates)
10. [Section 4.9 — Forward Rate Agreements (FRAs) & Business Snapshot 4.1](#10-section-49--forward-rate-agreements-fras--business-snapshot-41)
11. [Section 4.10 — Duration](#11-section-410--duration)
12. [Section 4.11 — Convexity](#12-section-411--convexity)
13. [Section 4.12 — Theories of the Term Structure & Business Snapshot 4.2](#13-section-412--theories-of-the-term-structure--business-snapshot-42)
14. [Advanced Extensions](#14-advanced-extensions)
15. [Complete Worked Solutions to All Practice Questions (4.1–4.26)](#15-complete-worked-solutions-to-all-practice-questions-41426)
16. [Mastery Checklist & Formula Sheet](#16-mastery-checklist--formula-sheet)

---

## 1. Big-Picture Map of Chapter 4

```
 Types of rates (4.1) ──► Reference rates (4.2) ──► Which rate is "risk-free"? (4.3)
                                                        │
                                                        ▼
 Units: compounding (4.4) ──► Zero rates (4.5) ──► Bond pricing / yield / par yield (4.6)
                                                        │
                                                        ▼
                         Bootstrap the zero curve from bond prices (4.7)
                                                        │
                    ┌───────────────────────────────────┼─────────────────────────────┐
                    ▼                                   ▼                             ▼
          Forward rates (4.8)                   Duration (4.10)              Term-structure
                    │                                   │                    theories (4.12)
                    ▼                                   ▼
          FRAs (4.9) + Orange County           Convexity (4.11)
```

**Ground rules Hull adopts for this chapter:**
- **Day-count conventions are ignored** (Chapters 6–7 cover them).
- **Rates are continuously compounded unless stated otherwise.** This is the default for the rest of the book.
- "Bond" here means a default-free bond, so the cash flows are certain.

---

## 2. Section 4.1 — Types of Rates

An **interest rate** sets the amount a borrower promises to pay a lender. For one currency there are many quoted rates: mortgage rates, deposit rates, prime rates, and so on. The main thing that separates them is **credit risk**, the risk that the borrower defaults on interest or principal.

$$\text{Risky rate} = \text{Risk-free rate} + \underbrace{\text{Credit spread}}_{\text{compensation for expected default loss + risk premium}}$$

- **Basis point (bp):** $1\text{ bp} = 0.01\% = 0.0001$ per annum. A spread of "30 bp" means $+0.30\%$.

### 2.1 Treasury Rates
- Rates earned on **Treasury bills** (short-dated, discount instruments) and **Treasury notes/bonds** (coupon-bearing). These are how a government borrows **in its own currency**.
- A developed-country government is usually assumed **never to default on obligations in its own currency**, because it can tax and, in the limit, print money. So Treasury rates are "risk-free" in the narrow credit sense.
- Examples: Japanese Treasury rates are the yen borrowing rates of the Japanese government. U.S. Treasury rates are the USD borrowing rates of the U.S. government.

### 2.2 Overnight Rates
**Mechanics:**
1. Banks must hold **reserves** with the central bank. The requirement depends on their assets and liabilities.
2. At day's end, some banks have surplus reserves and others have a shortfall.
3. They **lend and borrow overnight**, usually through a broker.
4. In the U.S. this is the **federal funds market**. The volume-weighted average of brokered rates is the **effective federal funds rate**. The Fed watches it and may intervene with its own open-market operations to move it toward target.

| Jurisdiction | Overnight rate | Secured? |
|---|---|---|
| United States | Effective Fed Funds (unsecured); **SOFR** (secured, repo-based) | FF: No; SOFR: **Yes** |
| United Kingdom | **SONIA** — Sterling Overnight Index Average | No |
| Eurozone | **€STR / ESTER** — Euro Short-Term Rate (replaced EONIA) | No |
| Switzerland | **SARON** — Swiss Average Rate Overnight | Yes in practice (SARON is built from Swiss franc repo data), although Hull groups it with the unsecured rates |
| Japan | **TONAR** (TONA) — Tokyo Overnight Average Rate | No |

> **Precision note:** Hull's text treats every non-U.S. rate as an unsecured interbank rate. Market practice differs for SARON, which is computed from the Swiss franc **repo** market. Know Hull's framing for exams and the market fact for practice.

### 2.3 Repo Rates
A **repo (repurchase agreement)**: Institution A owns securities. It **sells** them to B at price $P_0$ and agrees to **buy them back** later at a slightly higher price $P_1$.

$$\text{Repo interest} = P_1 - P_0, \qquad \text{repo rate (simple, ACT/360)} \approx \frac{P_1 - P_0}{P_0}\cdot\frac{360}{d}$$

- Economically this is a **collateralized loan** from B to A.
- **Why credit risk is tiny:** if A fails to repurchase, B keeps the securities. If B fails to return them, A keeps the cash. In practice a **haircut** (cash lent < market value of collateral) protects against collateral price moves.
- **Overnight repo** is most common. **Term repo** lasts longer.
- Because it is secured, a repo rate should be **slightly below** the corresponding unsecured fed funds rate.
- **SOFR (Secured Overnight Financing Rate)** is the **volume-weighted median** of overnight Treasury repo rates in the U.S.

**General collateral vs. special (practitioner context beyond Hull's text):**
- **General collateral (GC) repo:** any acceptable Treasury is collateral. The rate reflects the price of cash.
- **Special repo:** the lender of cash wants one **specific** security (for example, the on-the-run 10-year that is heavily shorted). Holders of that bond can borrow cash cheaply against it, so the **special repo rate falls below GC**. The **specialness spread** $= r_{GC} - r_{\text{special}}$ is income to the bond's owner. This is one reason on-the-run Treasuries trade **rich** (at lower yields) than nearly identical off-the-run bonds.

---

## 3. Section 4.2 — Reference Rates: LIBOR and Its Successors

A **reference rate** is the benchmark that sets the floating leg of loans, FRAs, swaps, floating-rate notes, and so on. "Pay 3-month X + 30 bp" needs a published value of X.

### 3.1 LIBOR (London Interbank Offered Rate)
- **Construction:** A panel of highly rated global banks submitted, just before **11 a.m. London time**, estimates of the **unsecured** rate at which they could borrow from other banks. This covered several currencies and tenors from overnight to 12 months.
- **Interpretation:** an estimate of **unsecured borrowing costs for creditworthy (AA-type) banks**. It therefore **contains a bank credit spread**.
- **Usage:** reference for hundreds of trillions of dollars of contracts. Example: a 5-year loan at "3-month LIBOR + 30 bp". LIBOR is **fixed at the start** of each 3-month period and interest is **paid at the end**.
- **The fatal flaw:** there was too little real interbank term lending, so submissions relied on **judgment**. That made them open to **manipulation**. The 2012 scandals led to billions in fines at Barclays, UBS, RBS, and others.
- **Phase-out:** regulators set **end-2021** as the original deadline, with some USD tenors continuing temporarily for legacy contracts. *(Market context beyond Hull's text: panel-based USD LIBOR ended on 30 June 2023. "Synthetic" 1M/3M/6M USD LIBOR (CME Term SOFR plus the ISDA fixed spread adjustment) was published until 30 Sept 2024.)*

### 3.2 The New Risk-Free Reference Rates (RFRs)

| Currency | New RFR | Underlying market | Secured? |
|---|---|---|---|
| USD | **SOFR** | Overnight Treasury repo | **Secured** |
| GBP | **SONIA** | Overnight unsecured deposits | Unsecured |
| EUR | **€STR (ESTER)** | Overnight unsecured wholesale borrowing | Unsecured |
| CHF | **SARON** | Overnight repo (see note above) | (Hull: unsecured) |
| JPY | **TONAR** | Overnight unsecured call money | Unsecured |

**From an overnight rate to a term rate: daily compounding in arrears.** Let $r_i$ be the annualized overnight rate on the $i$-th business day of a period, applying for $d_i$ calendar days. With $\hat d_i = d_i / 360$ (ACT/360 for SOFR) and $D = \sum_i d_i$:

$$\boxed{R_{\text{period}} = \left[\prod_{i=1}^{n}\left(1 + r_i \hat d_i\right) - 1\right]\times\frac{360}{D}}$$

- On most days $d_i = 1$. A Friday rate normally has $d_i = 3$ because it covers Saturday and Sunday. Holidays add more.
- **Worked illustration (Python-verified):** take two weeks of SOFR prints (%) $5.30, 5.31, 5.32, 5.30, 5.33^{(d=3)}, 5.31, 5.30, 5.29, 5.31, 5.32^{(d=3)}$, so $D = 14$.
  - Compounded rate $= 5.3183\%$. The day-weighted simple average is $5.3136\%$.
  - The gap of about 0.5 bp is **interest-on-interest** from daily compounding.

**Two structural differences between LIBOR and the RFRs:**

| Feature | LIBOR | New RFRs (compounded in arrears) |
|---|---|---|
| Credit content | Includes bank credit spread | **Essentially risk-free** (one-day loans to creditworthy institutions) |
| Timing | **Forward-looking**: known at the **start** of the period | **Backward-looking**: known only at the **end** of the period |
| Basis | Transaction-light, judgment-based | Transaction-based, deep markets (SOFR: about \$1–2+ trillion/day) |

> **Why "backward-looking" matters operationally:** a borrower cannot know the interest due until the period ends. Markets handle this with **payment lags** (pay 2 days after period end), **lookbacks** (use rates observed 5 days earlier), and **lockouts** (freeze the last few fixings). *Forward-looking term RFRs* (such as **CME Term SOFR**, derived from SOFR futures and OIS) exist mainly for loans. Their use in derivatives is restricted.

### 3.3 Reference Rates and Credit Risk
- The spread between 3-month LIBOR and a 3-month OIS-type rate was normally about **10 bp**. It **spiked to a record 364 bp in October 2008**.
- Banks that lend at "reference + $x\%$" (with $x$ fixed) **liked** LIBOR because their funding cost rose with LIBOR in a crisis. RFRs do not rise with credit stress, so a bank lending at SOFR + $x$ while funding at a stressed unsecured rate is squeezed.
- So there are proposals to **add a credit-sensitive component** to RFRs. Hull cites Berndt, Duffie & Zhu's *Across-the-Curve Credit Spread Indices* (AXI). *(Market context: credit-sensitive rates such as **BSBY** (Bloomberg Short-Term Bank Yield, discontinued Nov 2024) and **Ameribor** (American Interbank Offered Rate, from the American Financial Exchange) were offered. Regulators, notably the SEC and FSB, criticized BSBY for repeating LIBOR's thin-transaction weakness. SOFR dominates USD derivatives.)*

---

## 4. Section 4.3 — The Risk-Free Rate

Derivatives pricing (Ch. 5 onward) builds a **riskless portfolio**, which must earn the **risk-free rate**. **Which** rate is that?

**Why not Treasury rates?** Hull says tax and regulatory factors make Treasury yields **artificially low**:
1. **Regulatory capital:** banks hold **no capital** against Treasuries but must hold capital against other very low-risk instruments. That raises bank demand for Treasuries, lifts their prices, and lowers their yields.
2. **Tax:** in the U.S., Treasury interest is **exempt from state and local income tax**, so investors accept a lower pre-tax yield.

**Further factors practitioners cite (beyond Hull's two):**
3. **Liquidity / convenience premium:** Treasuries are the deepest, most liquid, most widely accepted collateral in the world. Investors pay for that.
4. **Reserve and liquidity regulation:** Basel III's Liquidity Coverage Ratio requires banks to hold **High-Quality Liquid Assets**, mostly sovereigns, which adds structural demand.
5. **Repo specialness:** on-the-run Treasuries that trade special in repo earn extra financing value, so their yields are depressed further.
6. **Flight-to-quality:** in crises Treasury yields fall for reasons unrelated to the "pure" time value of money (see Business Snapshot 4.2).

**What practitioners actually use:** the **risk-free reference rates built from overnight rates** (Section 4.2), extended to longer maturities with **OIS / RFR swaps** (Chapter 7).

**Historical evolution of derivatives discounting:**

| Era | Discount curve | Rationale | Problem |
|---|---|---|---|
| Pre-2007 | **LIBOR / LIBOR-swap curve** | LIBOR ≈ AA bank funding ≈ "risk-free" | LIBOR–OIS blew out to 364 bp in 2008 and was clearly not risk-free |
| 2008–2021 | **OIS (overnight indexed swap) curve**, e.g. Fed Funds OIS, EONIA | Collateralized trades earn the overnight rate on cash collateral, so discount at OIS | Needed separate LIBOR projection curves (multi-curve) |
| Post-LIBOR | **SOFR / SONIA / €STR OIS curve** for both discounting and projection | Discount and reference rate coincide again | Credit-sensitive lending needs a spread |

> **Key insight:** "risk-free" in derivatives means **the rate earned on collateral / the overnight rate**, not "the government bond yield." The CCP for USD swaps (LCH, CME) switched price alignment interest and discounting from Fed Funds to **SOFR** in October 2020 (the "big bang" discounting switch).

---

## 5. Section 4.4 — Measuring Interest Rates: Compounding

"10% per annum" is **ambiguous** until the **compounding frequency** is stated. Hull's analogy: compounding frequencies are **units of measurement**, like kilometres vs. miles.

### 5.1 Discrete Compounding
An amount $A$ invested for $n$ years at rate $R$ compounded $m$ times per year grows to:

$$\boxed{A\left(1 + \frac{R}{m}\right)^{mn}} \tag{4.1}$$

- $m = 1$: the **equivalent annual rate** (effective annual rate).
- Each period earns $R/m$ and interest is **reinvested**.

**Table 4.1 — Value of \$100 after 1 year at 10% p.a. (Python-verified):**

| Compounding | $m$ | Formula | Value (exact) | Hull (2 d.p.) |
|---|---:|---|---:|---:|
| Annually | 1 | $100(1.10)^1$ | 110.0000 | 110.00 |
| Semiannually | 2 | $100(1.05)^2$ | 110.2500 | 110.25 |
| Quarterly | 4 | $100(1.025)^4$ | 110.3813 | 110.38 |
| Monthly | 12 | $100(1+0.1/12)^{12}$ | 110.4713 | 110.47 |
| Weekly | 52 | $100(1+0.1/52)^{52}$ | 110.5065 | 110.51 |
| Daily | 365 | $100(1+0.1/365)^{365}$ | 110.5156 | 110.52 |
| **Continuous** | $\infty$ | $100e^{0.1}$ | **110.5171** | 110.52 |

Observations:
- Value rises with $m$ but **converges**: the gain from monthly to daily is only 4.4 cents.
- Daily ≈ continuous to two decimals. For most practical purposes **continuous ≈ daily**.
- 10% semiannual ⇔ 10.25% annual: $(1.05)^2 - 1 = 0.1025$.

### 5.2 Converting Between Two Discrete Frequencies
Equate terminal values: $A(1 + R_1/m_1)^{m_1 n} = A(1 + R_2/m_2)^{m_2 n}$, so

$$\boxed{R_2 = m_2\left[\left(1 + \frac{R_1}{m_1}\right)^{m_1/m_2} - 1\right]}$$

**Hull's example:** 6% semiannual to quarterly: $R_2 = 4\left[(1.03)^{1/2} - 1\right] = 0.059557 \approx$ **5.96%**.
*(A higher compounding frequency always needs a **lower** quoted rate for the same effective return.)*

### 5.3 Continuous Compounding
Take the limit $m \to \infty$ (actuaries call this the **force of interest**):

$$\lim_{m\to\infty}\left(1+\frac{R}{m}\right)^{mn} = e^{Rn} \quad\Longrightarrow\quad \boxed{A e^{Rn}} \tag{4.2}$$

*Derivation:* $\ln\left(1+\frac{R}{m}\right)^{mn} = mn\ln\left(1 + \frac{R}{m}\right) = mn\left[\frac{R}{m} - \frac{R^2}{2m^2} + O(m^{-3})\right] \to Rn$.

- **Compounding** for $n$ years: multiply by $e^{Rn}$. **Discounting**: multiply by $e^{-Rn}$.
- Table 4.1 check: $100e^{0.1} = 110.517$.

**Why continuous compounding is the default for derivatives:**
1. **Additivity:** rates over consecutive periods average linearly, $e^{R_1 T_1}e^{R_F(T_2-T_1)} = e^{R_2T_2}$. This makes forward rates (Section 4.8) trivially simple.
2. **Calculus-friendly:** $\frac{d}{dT}e^{-RT} = -Re^{-RT}$. It fits stochastic calculus (Black–Scholes–Merton, Ch. 15) and continuous-time models.
3. **Log-returns** are continuously compounded returns.

### 5.4 Continuous ↔ $m$-times-per-year Conversion
Set $Ae^{R_c n} = A(1 + R_m/m)^{mn}$:

$$\boxed{R_c = m\ln\left(1 + \frac{R_m}{m}\right)} \tag{4.3}$$
$$\boxed{R_m = m\left(e^{R_c/m} - 1\right)} \tag{4.4}$$

**Example 4.1:** 10% semiannual to continuous: $R_c = 2\ln(1.05) = 0.097580 =$ **9.758%**.

**Example 4.2:** A lender quotes 8% continuous with interest **paid quarterly**:
$R_4 = 4\left(e^{0.02} - 1\right) = 0.080805 =$ **8.08%** quarterly-compounded.
Quarterly interest on \$1,000 $= 1000 \times 0.080805/4 = 1000\left(e^{0.02}-1\right) =$ **\$20.20**.

> **Rule of thumb:** for small rates, $R_m - R_c \approx \frac{R^2}{2m}$. At $R = 10\%$, $m=2$: $0.01/4 = 0.0025$, and indeed $10\% - 9.758\% = 0.242\%$.

---

## 6. Section 4.5 — Zero Rates

**Definition:** the **$n$-year zero-coupon rate** (zero rate, spot rate, "the $n$-year zero") is the rate earned on an investment that starts today and lasts $n$ years, with **all** interest and principal paid at the end and **no intermediate payments**.

- Example: a 5-year continuous zero rate of 5% means \$100 grows to $100e^{0.05\times5} = $ **\$128.40**.
- **Discount factor:** $P(0,T) = e^{-R(0,T)\,T}$ is the price today of \$1 paid at $T$ (a zero-coupon bond price).
- **The **zero curve** (term structure)** is $T \mapsto R(0,T)$.

**Why most observed rates are not zero rates:** a 5-year 6%-coupon bond pays part of its return early as coupons. Its price mixes the discount rates for years 0.5, 1, …, 5, so it does **not** by itself identify the 5-year zero rate. Untangling this is the job of the **bootstrap** (Section 4.7).

---

## 7. Section 4.6 — Bond Pricing, Yield & Par Yield

### 7.1 Theoretical Bond Price
A bond pays coupons periodically and **principal (par value, face value)** at maturity. Its theoretical price is the **present value of all its cash flows**. The *accurate* way discounts **each cash flow at its own zero rate**:

$$B = \sum_{i=1}^{n} c_i\, e^{-R(0,t_i)\, t_i}$$

**Table 4.2 — Zero rates (continuous compounding):**

| Maturity (yrs) | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|
| Zero rate (%) | 5.0 | 5.8 | 6.4 | 6.8 |

**Example:** 2-year bond, principal \$100, 6% coupon paid semiannually (\$3 every 6 months):

$$B = 3e^{-0.05\times0.5} + 3e^{-0.058\times1.0} + 3e^{-0.064\times1.5} + 103e^{-0.068\times2.0}$$

| $t$ | Cash flow | Zero rate | Discount factor | PV |
|---:|---:|---:|---:|---:|
| 0.5 | 3 | 5.0% | 0.975310 | 2.92593 |
| 1.0 | 3 | 5.8% | 0.943650 | 2.83095 |
| 1.5 | 3 | 6.4% | 0.908464 | 2.72539 |
| 2.0 | 103 | 6.8% | 0.872843 | 89.90280 |
| | | | **Total** | **98.3851** |

Bond price = **\$98.39** ✔ (Python: 98.38506).

### 7.2 Bond Yield (Yield to Maturity)
The **yield** $y$ is the **single** discount rate that, applied to **all** cash flows, reproduces the market price:

$$3e^{-0.5y} + 3e^{-1.0y} + 3e^{-1.5y} + 103e^{-2.0y} = 98.39$$

- This must be solved **iteratively**. Hull's footnote suggests **Newton–Raphson**: $y_{i+1} = y_i - f(y_i)/f'(y_i)$, where $f(y) = \sum c_i e^{-yt_i} - B$ and $f'(y) = -\sum c_i t_i e^{-yt_i}$. Newton converges quadratically because $f$ is smooth, convex, and monotone decreasing.
- **Result (Python, Brent's method):** $y = 0.067624 =$ **6.76%** (continuous).
- **Interpretation:** the yield is a complicated **cash-flow-weighted average** of the zero rates (5.0%–6.8%). Because most of the PV is at $t = 2$, it lands close to the 2-year zero rate (6.8%), but slightly below.

### 7.3 Par Yield
**Definition:** the **par yield** for a maturity is the **coupon rate** that makes the bond's price equal to its **par value**. Semiannual coupons are the usual assumption.

**Hull's example:** a 2-year bond with annual coupon $c$ (i.e. $c/2$ every 6 months):

$$\frac{c}{2}e^{-0.05\times0.5} + \frac{c}{2}e^{-0.058\times1.0} + \frac{c}{2}e^{-0.064\times1.5} + \left(100 + \frac{c}{2}\right)e^{-0.068\times2.0} = 100$$

**General algebraic derivation.** Let:
- $d = P(0,T)$: PV of \$1 at maturity.
- $A = \sum_{i} P(0,t_i)$: PV of an annuity paying \$1 on each coupon date.
- $m$: coupons per year.

Coupon per period is $c/m$, so the par condition is

$$\frac{c}{m}A + 100d = 100 \quad\Longrightarrow\quad \boxed{c = \frac{(100 - 100d)\,m}{A}}$$

**Numerical verification (Python):**
- $d = e^{-0.068\times2} = 0.872843$
- $A = e^{-0.025} + e^{-0.058} + e^{-0.096} + e^{-0.136} = 3.700267$
- $c = \dfrac{(100 - 87.2843)\times 2}{3.700267} = \dfrac{25.4315}{3.700267} = 6.8729$

**2-year par yield = 6.87% per annum** (semiannual compounding, matching the coupon frequency). ✔

> **Insight:** the par yield is the swap-rate analogue. In Chapter 7 the **par swap rate** comes from exactly this formula: (1 − final discount factor) ÷ annuity factor. If you master this equation, you already understand swap pricing.

---

## 8. Section 4.7 — Determining Zero Rates: The Bootstrap

**Bootstrap idea:** work from the **shortest** instrument to the **longest**. At each step every discount rate is already known except the one at the new maturity. Solve for it, then move to the next maturity.

**Table 4.3 — Bootstrap data:**

| Principal (\$) | Maturity (yrs) | Annual coupon* (\$) | Price (\$) | Bond yield** (%) |
|---:|---:|---:|---:|---|
| 100 | 0.25 | 0 | 99.6 | 1.6064 (Q) |
| 100 | 0.50 | 0 | 99.0 | 2.0202 (SA) |
| 100 | 1.00 | 0 | 97.8 | 2.2495 (A) |
| 100 | 1.50 | 4 | 102.5 | 2.2949 (SA) |
| 100 | 2.00 | 5 | 105.0 | 2.4238 (SA) |

\*Half the stated coupon paid every 6 months. \*\*Compounding frequency = payment frequency. *(All five yields were reproduced in Python.)*

### Step 1–3: Zero-coupon bonds (direct)
$$100 = 99.6\,e^{0.25R} \Rightarrow R = \frac{\ln(100/99.6)}{0.25} = 0.016032 = \mathbf{1.603\%}$$
$$100 = 99.0\,e^{0.5R} \Rightarrow R = \frac{\ln(100/99.0)}{0.5} = 0.020101 = \mathbf{2.010\%}$$
$$100 = 97.8\,e^{1.0R} \Rightarrow R = \ln(100/97.8) = 0.022246 = \mathbf{2.225\%}$$

### Step 4: 1.5-year bond (cash flows: \$2 at 0.5, \$2 at 1.0, \$102 at 1.5)
$$2e^{-0.02010\times0.5} + 2e^{-0.02225\times1.0} + 102e^{-1.5R} = 102.5$$
$$1.98000 + 1.95599 + 102e^{-1.5R} = 102.5 \;\Rightarrow\; e^{-1.5R} = \frac{98.5640}{102} = 0.966314$$
$$R = -\frac{\ln(0.966314)}{1.5} = 0.022844 = \mathbf{2.284\%}$$

This is the **only** 1.5-year zero rate consistent with the 6-month rate, the 1-year rate, and the bond's price.

### Step 5: 2-year bond (\$2.5 at 0.5, 1.0, 1.5; \$102.5 at 2.0)
$$2.5e^{-0.02010\times0.5} + 2.5e^{-0.02225\times1.0} + 2.5e^{-0.02284\times1.5} + 102.5e^{-2R} = 105$$
$$e^{-2R} = 0.952821 \;\Rightarrow\; R = 0.024164 = \mathbf{2.416\%}$$

**Table 4.4 — Bootstrapped zero rates (continuous):**

| Maturity (yrs) | 0.25 | 0.50 | 1.00 | 1.50 | 2.00 |
|---|---:|---:|---:|---:|---:|
| Zero rate (%) | 1.603 | 2.010 | 2.225 | 2.284 | 2.416 |

### 8.1 Interpolation and Extrapolation Conventions
- **Linear between nodes:** the 1.25-year rate is $0.5(2.225) + 0.5(2.284) = $ **2.2545%** (Hull rounds to 2.255).
- **Flat before the first node and after the last.**
- **Figure 4.1 (reproduction):**

```
 Zero rate (%)
 3.0 ┤
 2.5 ┤                                    ●━━━━━━━━━━━━━━━━━━━━━  (flat beyond 2.0y at 2.416)
     │                          ●━━━━━━━━━┛ 2.284→2.416
 2.0 ┤          ●━━━━━━━━━━━━━━━┛ 2.010→2.225
     │   ●━━━━━━┛
 1.5 ┤━━━┛ (flat at 1.603 before 0.25y)
 1.0 ┤
 0.5 ┤
 0.0 ┼────┬────┬────┬────┬────┬────┬────► Maturity (yrs)
     0   0.5  1.0  1.5  2.0  2.5  3.0
```
The curve is upward-sloping and **concave**: steep at the short end, flattening by 1–1.5 years, then steepening again slightly to 2 years.

### 8.2 Practical Complications
1. **Bonds don't mature exactly on the grid.** One fix is to **interpolate bond prices first**. Hull's example: a 2.3-year 6% bond at 108 and a 2.7-year 6.5% bond at 109 suggest a 2.5-year 6.25% bond at about **108.5**.
2. **General iterative procedure:** take maturities $t_1 < t_2 < \dots < t_n$ and assume a **piecewise-linear zero curve with corners at the $t_i$**. Solve for the rate at $t_1$ that prices instrument 1, then the rate at $t_2$ that prices instrument 2 (coupons between nodes use linearly interpolated rates), and so on. Each step is a **one-dimensional root-find**.
3. **Spline curves:** use polynomial or exponential pieces between nodes, chosen so that (i) all instruments are repriced and (ii) the **gradient of the zero curve is continuous** at each node. This removes the kinks of the linear method and, more importantly, the **jumps in instantaneous forward rates** (see Advanced Extension 14.2).

---

## 9. Section 4.8 — Forward Rates

**Definition:** **forward rates** are the interest rates **implied by today's zero rates** for periods **in the future**.

### 9.1 The Core Identity (Continuous Compounding)
Investing for $T_2$ at $R_2$ must equal investing for $T_1$ at $R_1$ and then rolling at the forward rate $R_F$ from $T_1$ to $T_2$:

$$e^{R_2T_2} = e^{R_1T_1}\,e^{R_F(T_2 - T_1)}$$

$$\boxed{R_F = \frac{R_2T_2 - R_1T_1}{T_2 - T_1}} \tag{4.5}$$

Rearranging (add and subtract $R_2T_1$):

$$\boxed{R_F = R_2 + (R_2 - R_1)\frac{T_1}{T_2 - T_1}} \tag{4.6}$$

**Table 4.5 — Calculation of forward rates (Python-verified):**

| Year $n$ | Zero rate $R_n$ (%) | Forward rate for year $n$ (%) | Computation $nR_n - (n-1)R_{n-1}$ |
|---:|---:|---:|---|
| 1 | 3.0 | — | — |
| 2 | 4.0 | **5.0** | $8.0 - 3.0$ |
| 3 | 4.6 | **5.8** | $13.8 - 8.0$ |
| 4 | 5.0 | **6.2** | $20.0 - 13.8$ |
| 5 | 5.3 | **6.5** | $26.5 - 20.0$ |

**Check for year 2:** $100e^{0.03}e^{0.05} = 100e^{0.08} = $ **\$108.33**, the same as $100e^{0.04\times2}$. ✔

**Averaging property:** with continuous compounding, the zero rate over $[0,T_2]$ is the **time-weighted average** of the rates for its sub-periods: $(3\% + 5\%)/2 = 4\%$. With discrete compounding this is only approximately true.

### 9.2 Slope of the Zero Curve vs. Forward Rates (from 4.6)
- **Upward-sloping** ($R_2 > R_1$): $R_F > R_2 > R_1$. The forward lies **above** the zero curve.
- **Downward-sloping** ($R_2 < R_1$): $R_F < R_2 < R_1$. The forward lies **below** the zero curve.
- Think of the analogy with **marginal vs. average cost**: the forward rate is the *marginal* rate and the zero rate is the *average*. A rising average requires a marginal value above the average.

### 9.3 Instantaneous Forward Rate
Let $T_2 \to T_1 = T$ in (4.6):

$$\boxed{R_F(T) = R + T\frac{\partial R}{\partial T}}$$

This is the forward rate for an **infinitesimally short** period starting at $T$. Since $P(0,T) = e^{-RT}$, so $\ln P = -RT$:

$$\boxed{R_F(T) = -\frac{\partial}{\partial T}\ln P(0,T)}$$

### 9.4 Locking In Forward Rates (Static Replication)
A large institution that can borrow and lend at the Table 4.5 rates can **lock in** forward rates:
- **Lock in lending for year 2 at 5%:** borrow \$100 for 1 year at 3% (outflow $100e^{0.03} = 103.05$ at $t=1$). Invest \$100 for 2 years at 4% (inflow $100e^{0.08} = 108.33$ at $t=2$). Since $108.33 = 103.05e^{0.05}$, it **earns 5% on \$103.05 during year 2**.
- **Lock in borrowing for year 4 at 6.2%:** borrow \$100 for 4 years at 5% (outflow $100e^{0.20} = 122.14$ at $t=4$). Invest for 3 years at 4.6% (inflow $100e^{0.138} = 114.80$ at $t=3$). Since $122.14 = 114.80e^{0.062}$, it **borrows at 6.2% for year 4**. *(Python: $\ln(122.14/114.80) = 0.06198$.)*

---

## 10. Section 4.9 — Forward Rate Agreements (FRAs) & Business Snapshot 4.1

### 10.1 Definition & Mechanics
An **FRA** is an OTC agreement to exchange a **predetermined fixed rate** $R_K$ for a **reference rate** $R_M$ observed at a future time. Both are applied to a principal $L$ over a future period $[T_1, T_2]$. **The principal itself is not exchanged.**

**Hull's example:** exchange 3% for 3-month LIBOR in two years on \$100M, quarterly compounding.
- **Party A**: pays LIBOR, **receives fixed 3%**.
- **Party B**: receives LIBOR, **pays fixed 3%**.
- If 3-month LIBOR proves to be 3.5% at $T_1 = 2$:
  $$\text{Party B receives (A pays)} = 100{,}000{,}000\times(0.035 - 0.030)\times0.25 = \$125{,}000 \text{ at } T_2 = 2.25$$

**Sign check:** the party receiving fixed (A) has payoff $L(R_K - R_M)\tau = 100\text{M}\times(0.03 - 0.035)\times0.25 = -\$125{,}000$. A **pays** \$125,000 and B **receives** it.

> ⚠ **Errata alert on the extracted text:** the extracted text reads "Party A would receive \$125,000 and Party B would pay this amount." That contradicts the setup, because A receives the 3% fixed rate, which is below the realized 3.5%, so A loses. The correct statement is **"Party B would receive \$125,000 and Party A would pay it."** Always derive the sign from first principles.

**General payoff** at $T_2$, with $\tau = T_2 - T_1$:

$$\text{Receive-fixed (pay-floating): } L(R_K - R_M)\tau \qquad \text{Pay-fixed (receive-floating): } L(R_M - R_K)\tau$$

**Borrower/lender framing:**
- A **pay-fixed / receive-floating** FRA locks in a **borrowing** rate. A future borrower at floating $R_M$ who also enters this FRA has net cost $R_M - (R_M - R_K) = R_K$. In classical FRA terminology this party is the **FRA buyer**.
- A **receive-fixed / pay-floating** FRA locks in a **lending** rate. This party is the **FRA seller**.

**Settlement timing (Hull footnote 4):** LIBOR is known at $T_1$, so in practice FRAs are **settled at $T_1$** for the present value of the payoff, discounted at $R_M$ over $\tau$:
$$\text{Settlement at } T_1 = \frac{L(R_M - R_K)\tau}{1 + R_M\tau} = \frac{125{,}000}{1 + 0.035/4} = \$123{,}915.74$$
For **backward-looking RFRs** (compounded SOFR), $R_M$ is known only at $T_2$, so settlement must occur at $T_2$ or later.

### 10.2 Valuation of an FRA
**Key result:** when $R_K = R_F$ (the current forward rate for the reference rate over $[T_1,T_2]$), the FRA is worth **zero**. At inception $R_K$ is normally set equal to $R_F$.

**Proof by comparison:** compare (1) our FRA with fixed rate $R_K$ against (2) a hypothetical FRA with fixed rate $R_F$, which is worth zero. For the receive-fixed party the cash flows differ **only** at $T_2$, by $L(R_K - R_F)\tau$. So:

$$\boxed{V_{\text{receive fixed}} = L(R_K - R_F)\,\tau\, e^{-R_2T_2}} \qquad \boxed{V_{\text{pay fixed}} = L(R_F - R_K)\,\tau\, e^{-R_2T_2}}$$

where $R_2$ is the continuous risk-free zero rate for $T_2$. $R_K$ and $R_F$ must be expressed with compounding matching the accrual period $\tau$.

> **Implication:** *an FRA can be valued by assuming the forward rate is realized.* We replace the unknown $R_M$ with $R_F$ and discount at the risk-free rate. This "assume forwards are realized" principle is how **swaps** are valued in Chapter 7.

**Example 4.3:** the forward SOFR rate for $[1.5, 2]$ is 5% (semiannual). A company receives 5.8% (semiannual) and pays SOFR on \$100M. The 2-year risk-free rate is 4% continuous.
$$V = 100{,}000{,}000\times(0.058 - 0.050)\times0.5\times e^{-0.04\times2} = 400{,}000\times0.923116 = \mathbf{\$369{,}246.54}$$
Hull reports **\$369,200** (rounded to the nearest hundred). ✔

### 10.3 Hedging Uses
- Expecting to **receive** a 3-month-SOFR-based rate in a future period? Enter an FRA that **pays SOFR, receives fixed**. This locks in the fixed rate.
- Expecting to **pay** 3-month SOFR in a future period? Enter an FRA that **receives SOFR, pays fixed**.

### 10.4 Business Snapshot 4.1 — Orange County's Yield Curve Plays
**The basic yield-curve play** (using Table 4.5): an investor who believes **1-year rates will stay near 3%** borrows 1-year funds at 3% and invests for 5 years at 5.3%, rolling the borrowing annually.
- If rates stay unchanged, profit is about $5.3\% - 3\% = 2.3\%$ p.a.
- **The real bet:** the market's forward rates for future 1-year periods are **5%, 5.8%, 6.2%, 6.5%**. The strategy profits only if realized future 1-year rates come in **below these forwards**. If rates follow the forwards, the strategy breaks even. If they rise faster, it loses.

**Robert Citron (Orange County Treasurer):**
- 1992–93: the strategy worked spectacularly. Profits became an important part of the county budget and he was **re-elected**. His opponent's warnings were ignored.
- 1994: he **expanded** the bets:
  1. **Inverse floaters:** pay $\text{coupon} = \text{fixed} - \text{floating}$ (for example $10\% - \text{LIBOR}$). When short rates rise, the coupon falls **and** the discount rate rises, so the price falls doubly fast. **The effective duration of an inverse floater far exceeds its maturity.** Roughly, an inverse floater paying $k - r$ behaves like **long two fixed bonds, short one floater**, so its duration is about twice that of a comparable fixed-rate bond. With a multiplier ($k - 2r$) it is even higher.
  2. **Leverage via reverse repos:** he pledged the bonds to borrow short-term cash and bought more bonds, multiplying the portfolio's duration relative to equity. The roughly \$7.5B fund controlled about \$20.5B of securities, around 2.7× leverage.
- **Outcome:** the Fed raised rates sharply through 1994 (Fed funds 3% → 5.5%). On **Dec 1, 1994** Orange County announced a **\$1.5 billion loss** and filed for **bankruptcy** days later. This was the largest U.S. municipal bankruptcy at the time.

**Duration-risk lesson:**
$$\Delta V_{\text{equity}} \approx -\underbrace{(\text{Assets}\times D_A - \text{Liabilities}\times D_L)}_{\text{huge with leverage + inverse floaters}}\times\Delta y$$
Short-term repo liabilities have duration near 0. Leveraged long-duration assets give equity an enormous effective duration. A 2–3% rise in rates wiped out a large fraction of the fund.

---

## 11. Section 4.10 — Duration

### 11.1 Macaulay Duration (continuous compounding)
A bond pays $c_i$ at $t_i$, $i = 1, \dots, n$. With continuously compounded yield $y$:

$$B = \sum_{i=1}^{n} c_i e^{-yt_i} \tag{4.7}$$

$$\boxed{D = \frac{\sum_{i=1}^{n} t_i c_i e^{-yt_i}}{B} = \sum_{i=1}^{n} t_i\left[\frac{c_i e^{-yt_i}}{B}\right]} \tag{4.8}$$

- $D$ is the **PV-weighted average time to cash flows**. The weights $w_i = c_ie^{-yt_i}/B$ sum to 1.
- A zero-coupon bond has $D = T$. A coupon bond has $D < T$.
- All discounting uses the **single yield** $y$, not the individual zero rates.

### 11.2 The Key Duration Relationship
For a small change $\Delta y$: $\Delta B \approx \frac{dB}{dy}\Delta y$ (4.9). Differentiating (4.7):

$$\frac{dB}{dy} = -\sum_{i} c_i t_i e^{-yt_i} = -BD \tag{4.10}$$

$$\boxed{\Delta B = -BD\,\Delta y} \tag{4.11} \qquad\qquad \boxed{\frac{\Delta B}{B} = -D\,\Delta y} \tag{4.12}$$

Duration was first proposed by **Frederick Macaulay (1938)**. With continuous compounding, Macaulay duration **is exactly** the (negative) semi-elasticity of price with respect to yield.

### 11.3 Table 4.6 — 3-year, 10% Coupon Bond, $y = 12\%$ continuous (Python-verified)

| Time (yrs) | Cash flow (\$) | PV $= c_ie^{-0.12t_i}$ | Weight | Time × Weight |
|---:|---:|---:|---:|---:|
| 0.5 | 5 | 4.709 | 0.050 | 0.025 |
| 1.0 | 5 | 4.435 | 0.047 | 0.047 |
| 1.5 | 5 | 4.176 | 0.044 | 0.066 |
| 2.0 | 5 | 3.933 | 0.042 | 0.083 |
| 2.5 | 5 | 3.704 | 0.039 | 0.098 |
| 3.0 | 105 | 73.256 | 0.778 | 2.333 |
| **Total** | **130** | **94.213** | **1.000** | **2.653** |

$B = 94.2130$, $D = 2.6530$ years.

**Example 4.4 — accuracy of duration:**
- $\Delta B = -94.213\times2.653\,\Delta y = -249.95\,\Delta y$.
- For $\Delta y = +10$ bp $= 0.001$: predicted $\Delta B = -0.250$, so the new price is **93.963**.
- Exact reprice at 12.1%: $\sum c_ie^{-0.121t_i} = $ **93.9634** (Python). The duration estimate is 93.9631: an error of 0.0004, because of convexity.

### 11.4 Modified Duration
If $y$ is compounded $m$ times per year, $B = \sum c_i(1 + y/m)^{-mt_i}$, and

$$\frac{dB}{dy} = -\sum c_i t_i (1 + y/m)^{-mt_i - 1} = -\frac{BD}{1 + y/m}$$

$$\Delta B = -\frac{BD\,\Delta y}{1 + y/m} \qquad (m = 1:\ \Delta B = -\frac{BD\Delta y}{1+y})$$

$$\boxed{D^* = \frac{D}{1 + y/m}} \qquad \boxed{\Delta B = -BD^*\Delta y} \tag{4.13}$$

Here $D$ is Macaulay duration computed with the $m$-compounded yield. *(For the Table 4.6 bond, Macaulay duration is the same under either yield convention because the PV weights are identical: the cash flows and price are unchanged.)*

**Example 4.5:**
- Semiannual yield $= 2(e^{0.06} - 1) = 12.3673\%$.
- $D^* = \dfrac{2.653}{1 + 0.123673/2} = 2.4985 \approx$ **2.499**.
- $\Delta B = -94.213\times2.499\,\Delta y = -235.39\,\Delta y$.
- For $\Delta y = +0.001$ (semiannual): predicted price $94.213 - 0.235 = $ **93.978**. The exact reprice at 12.4673% SA is **93.9780** (Python). ✔

### 11.5 Dollar Duration, DV01, and Gamma
- **Dollar duration:** $D_\$ = D^*\times B$, so $\Delta B = -D_\$\,\Delta y$. For Table 4.6 (continuous): $B\cdot D = 249.95$.
- **DV01** (dollar value of a basis point, also called PV01 or BPV): **price change for a 1-bp increase in all rates**. $\text{DV01} \approx -D_\$\times0.0001$. For Table 4.6 that is $-0.02499$ per \$100 face.
- **Gamma** (Hull's term): the change in DV01 for a further 1-bp increase in all rates. It is the discrete analogue of $d^2B/dy^2$ and is tied to convexity.

### 11.6 Bond Portfolios & the Parallel-Shift Assumption
- **Portfolio duration** = value-weighted average of component durations: $D_P = \sum_j \frac{B_j}{B_P}D_j$.
- Equations (4.11)–(4.13) then estimate $\Delta B_P$ for a small change $\Delta y$ in **all** yields.
- **Implicit assumption:** all yields move by **the same amount**. For bonds of different maturities this means a **parallel shift in the zero curve**.
- **Immunization:** setting **duration of assets = duration of liabilities** (net duration zero) removes exposure to **small parallel shifts**. The institution remains exposed to **large** shifts (convexity) and **non-parallel** shifts (twists, butterflies). See Advanced Extensions 14.4–14.5.

---

## 12. Section 4.11 — Convexity

### 12.1 Why Duration Isn't Enough (Figure 4.2)

```
 ΔB/B
   ▲  X\
   │    \Y               Both portfolios: same slope (= −D) at Δy = 0.
   │     \\              X curves more (higher convexity):
   │       \\              • gains MORE when yields fall
 ──┼────────●──────────► Δy • loses LESS when yields rise
   │          \\
   │            \ \Y
   │             \  \
   │           X  \  \
```
Portfolios X and Y have the **same duration** (equal tangents at the origin) but different **curvature**. For large $|\Delta y|$, X outperforms Y **in both directions**.

### 12.2 Definition and Second-Order Taylor Expansion
$$\boxed{C = \frac{1}{B}\frac{d^2B}{dy^2} = \frac{\sum_{i=1}^n c_i t_i^2 e^{-yt_i}}{B}}$$

(With continuous compounding, $C$ is the PV-weighted average of $t_i^2$.) Taylor series:

$$\Delta B = \frac{dB}{dy}\Delta y + \frac{1}{2}\frac{d^2B}{dy^2}(\Delta y)^2 \tag{4.14}$$

$$\boxed{\frac{\Delta B}{B} \approx -D\,\Delta y + \frac{1}{2}C(\Delta y)^2}$$

**Discrete compounding ($m$ per year):**
$$C_m = \frac{1}{B(1 + y/m)^2}\sum_{i} c_i\, t_i\left(t_i + \tfrac{1}{m}\right)\left(1 + \tfrac{y}{m}\right)^{-mt_i}, \qquad \frac{\Delta B}{B} \approx -D^*\Delta y + \tfrac12 C_m(\Delta y)^2$$
*(Python check on the Table 4.6 bond with $y_{SA} = 12.3673\%$: the formula gives 7.8905, which matches a numerical second derivative of 7.8905.)*

### 12.3 Worked Accuracy Test: Table 4.6 Bond, $C = 7.570$ (Python)

| $\Delta y$ | Exact price | Duration only | Duration + convexity |
|---:|---:|---:|---:|
| +10 bp | 93.9634 | 93.9631 | 93.9634 |
| +100 bp | 91.7489 | 91.7135 (err −0.035) | 91.7492 (err +0.0003) |
| +200 bp | 89.3540 | 89.2141 (err −0.140) | 89.3567 (err +0.003) |

The convexity term removes about 98% of the duration error even for a 200-bp shock.

### 12.4 Portfolio Convexity, Bullets & Barbells
- Portfolio convexity = value-weighted average of component convexities.
- **For a given duration, convexity is greatest when payments are spread evenly over a long period** (a **barbell**: cash flows at the short and long ends). It is **least when payments are concentrated near one date** (a **bullet**).
- Why: $C - D^2 = \sum w_i(t_i - D)^2 = \text{Var}_w(t)$. Convexity is duration squared **plus the PV-weighted variance of cash-flow times**. A zero-coupon bullet has zero variance, so $C = D^2$, the minimum for that duration.
- **Q4.25 numbers:** barbell (1y + 10y zeros) has $D = 5.945$, $C = 55.40$. Bullet (5.95y zero) has $D = 5.95$, $C = 35.40 = 5.95^2$.

**Immunization against larger shifts:** net duration = 0 **and** net convexity = 0 protects against **relatively large parallel shifts**. Non-parallel shifts remain a risk.

> ⚠ **The "free lunch" puzzle:** if a higher-convexity portfolio beats a lower-convexity one with the same duration for **every** parallel shift, why would anyone hold the bullet? Because a flat curve that moves only in parallel is **not arbitrage-free**. In equilibrium the barbell carries a **lower yield** (negative carry), and the bullet's higher yield pays for its lower convexity. Convexity has a price, as options do (see 14.5).

---

## 13. Section 4.12 — Theories of the Term Structure & Business Snapshot 4.2

Why is the zero curve sometimes upward-sloping, sometimes downward-sloping, and sometimes humped?

### 13.1 Expectations Theory
- Long rates reflect **expected future short rates**. Formally: **forward rate = expected future zero rate** for that period, $R_F(T_1,T_2) = E[R(T_1,T_2)]$.
- Implication: an upward-sloping curve means the market expects rates to **rise**.
- Weakness: curves slope upward far more often than rates actually rise, so expectations alone are biased.

### 13.2 Market Segmentation Theory
- There need be **no relationship** between short-, medium-, and long-term rates.
- Each maturity segment clears on its **own supply and demand**. Large investors (pension funds and insurers favour long maturities; money-market funds and banks favour short ones) **do not switch maturities readily**.
- A weaker version, **preferred habitat**, says investors leave their segment only when paid a sufficient premium.

### 13.3 Liquidity Preference Theory (Hull: "the most appealing")
- **Investors prefer to lend short** (they want to preserve liquidity and flexibility).
- **Borrowers prefer to borrow long at fixed rates** (they want certainty and less refinancing risk).
- So **forward rates > expected future zero rates**, and the difference is a **liquidity (term) premium**:
$$R_F(T_1,T_2) = E[R(T_1,T_2)] + \underbrace{\text{LP}(T_1,T_2)}_{>0}$$
- **Empirical support:** curves are upward-sloping **most of the time**, even when rates are not expected to rise. A downward slope requires the market to expect a **steep decline** in short rates, large enough to outweigh the positive premium.

### 13.4 The Bank's Net Interest Income Mechanism (Tables 4.7 & 4.8)
**Table 4.7 — "fair" rates (expectations-theory consistent):**

| Maturity | Deposit rate | Mortgage rate |
|---|---|---|
| 1 year | 3% | 6% |
| 5 years | 3% | 6% |

- Depositors, given equal rates, choose **1-year** deposits (flexibility).
- Borrowers choose **5-year** mortgages (locked-in rate).
- The bank ends up funding 5-year 6% assets with 1-year 3% liabilities: an **asset/liability maturity mismatch**.
  - Rates fall → cheaper deposits → **NII rises**.
  - Rates rise → dearer deposits → **NII falls**. A 3% rise takes deposit costs to 6% and **NII to zero**.

**Table 4.8 — the ALM group's fix:**

| Maturity | Deposit rate | Mortgage rate |
|---|---|---|
| 1 year | 3% | 6% |
| 5 years | **4%** | **7%** |

Raising **5-year** rates on **both** sides makes 5-year deposits more attractive and 1-year mortgages more attractive, pushing maturities toward a match. If the imbalance persists, 5-year rates rise further. **Aggregate result across all banks: long rates exceed expected future short rates, which is liquidity preference theory.**

- Modern banks monitor customer choices continuously and fine-tune rates. They also use **interest rate swaps** to manage residual mismatch, so **NII is usually very stable**.
- **Historical failures from mismatch:** the U.S. **Savings & Loan crisis** of the 1980s (S&Ls funded 30-year fixed mortgages with short deposits, and Volcker's rate spikes destroyed them) and **Continental Illinois** (1984). Both were very costly to U.S. taxpayers.

### 13.5 Liquidity Risk vs. Interest-Rate Risk
Funding 5-year fixed loans with **3-month wholesale deposits** creates two distinct risks:
1. **Interest-rate risk:** hedgeable with swaps (pay fixed, receive floating).
2. **Liquidity (rollover) risk:** **not hedged** by swaps. If wholesale funders lose confidence and refuse to roll, the institution cannot finance its assets **even if it is solvent and fully rate-hedged**.

### 13.6 Business Snapshot 4.2 — Liquidity and the 2007–2009 Financial Crisis
- From July 2007 there was a **flight to quality**: investors sought safety and shunned credit risk.
- **Northern Rock (U.K.):** financed much of its mortgage book with **wholesale deposits**, some only **3 months** long. From **September 2007** depositors refused to roll over, Northern Rock could not fund its assets, and it was **nationalized in early 2008**. (It also suffered the first British retail bank run in over a century.)
- **Bear Stearns** (rescued by JPMorgan, March 2008) and **Lehman Brothers** (bankrupt, September 2008) had similar **short-term-funding liquidity problems** (overnight repo, commercial paper).
- **Lesson:** liquidity, not solvency alone, kills financial institutions. This motivated Basel III's **LCR** and **NSFR** ratios.

### 13.7 Conceptual Figure: Term-Structure Theories (Hull 11e has no numbered Figure 4.3 in this chapter; illustrative only)

```
 Rate
  ▲                                        ___-------  Observed forward curve
  │                               ___----‾‾            (= expected + liquidity premium)
  │                       ___---‾‾      ↕ liquidity premium (grows with maturity)
  │               __---‾‾        ________________________ Expected future short rate
  │        _--‾‾‾   ______-------‾‾                        (flat if no change expected)
  │    _-‾ ___---‾‾
  │  /_--‾
  └──────────────────────────────────────────────► Maturity
  Under pure expectations the two curves coincide. Under liquidity preference the
  forward curve sits ABOVE expectations, so the curve slopes up even with flat expectations.
```

---

## 14. Advanced Extensions

### 14.1 Continuous-Time Term-Structure Calculus
**Objects:** discount factor $P(0,T)$, zero rate $R(0,T)$, instantaneous forward $f(0,T)$.

$$P(0,T) = e^{-R(0,T)\,T} = \exp\left(-\int_0^T f(0,u)\,du\right)$$

**Three equivalent relationships:**
$$f(0,T) = -\frac{\partial \ln P(0,T)}{\partial T} = \frac{\partial}{\partial T}\left[R(0,T)\,T\right] = R(0,T) + T\,\frac{\partial R(0,T)}{\partial T}$$

$$\boxed{R(0,T) = \frac{1}{T}\int_0^T f(0,u)\,du}$$

The zero rate is the **running average** of instantaneous forwards. This is the continuous version of Section 9.1's averaging property. Consequences:
- $f > R \iff R' > 0$ (rising average ⇔ marginal above average).
- $R(0,0^+) = f(0,0) = r(0)$, the **short rate**.
- Forward rate between $T_1$ and $T_2$: $R_F = \frac{1}{T_2 - T_1}\int_{T_1}^{T_2}f(0,u)\,du$, i.e. equation (4.5).

**Numerical verification with a Nelson–Siegel curve** ($\beta_0 = 4.5\%$, $\beta_1 = -2\%$, $\beta_2 = 1\%$, $\tau = 2$):

$$R(T) = \beta_0 + (\beta_1 + \beta_2)\frac{1 - e^{-T/\tau}}{T/\tau} - \beta_2e^{-T/\tau}, \qquad f(T) = \beta_0 + \beta_1e^{-T/\tau} + \beta_2\frac{T}{\tau}e^{-T/\tau}$$

| $T$ | $R(T)$ % | $f(T)$ closed form % | $R + TR'$ (numerical) % |
|---:|---:|---:|---:|
| 0.25 | 2.6775 | 2.8453 | 2.8453 |
| 1 | 3.1065 | 3.5902 | 3.5902 |
| 2 | 3.5000 | 4.1321 | 4.1321 |
| 5 | 4.0507 | 4.5410 | 4.5410 |
| 10 | 4.2946 | 4.5202 | 4.5202 |
| 30 | 4.4333 | 4.5000 | 4.5000 |

Integral recovery check: $\frac15\int_0^5 f(u)\,du = 0.0405075 = R(5)$ ✔. Note that $f$ **peaks and turns down** around 5–10y while $R$ keeps rising: the zero curve is still increasing (its average is pulled up) even after the marginal rate falls.

**Bond price dynamics (preview of Ch. 31–32).** Under the risk-neutral measure $\mathbb{Q}$, with money-market account $M(t) = e^{\int_0^t r(s)ds}$:
$$P(t,T) = \mathbb{E}^{\mathbb{Q}}_t\left[e^{-\int_t^T r(s)\,ds}\right], \qquad \frac{dP(t,T)}{P(t,T)} = r(t)\,dt - \sigma_P(t,T)\,dW^{\mathbb{Q}}_t$$
Every zero-coupon bond earns the short rate in expectation under $\mathbb{Q}$. **HJM** (Heath–Jarrow–Morton) models $df(t,T)$ directly. The no-arbitrage drift condition is $\mu_f(t,T) = \sigma_f(t,T)\int_t^T\sigma_f(t,u)\,du$. Chapter 4's static curve is the $t=0$ initial condition for every such model.

### 14.2 Multi-Curve Bootstrapping & Curve Construction
**Pre-2008 single curve:** one LIBOR/swap curve did both discounting and projection.

**Post-2008 multi-curve framework:**
1. **Discount curve:** OIS (Fed Funds → SOFR, EONIA → €STR, SONIA), bootstrapped from OIS deposits, RFR futures, and OIS swaps.
2. **Projection (forward) curves:** one **per tenor** (1M, 3M, 6M LIBOR/EURIBOR), bootstrapped from FRAs, futures, and tenor swaps **given** the OIS discount curve. The forward $F_{3M}(T_1,T_2)$ is solved so that market swaps reprice with **OIS discounting**.
3. **Basis spreads:** 3M vs 6M EURIBOR **tenor basis swaps** and LIBOR–OIS spreads exist because longer-tenor unsecured lending carries more credit and liquidity risk. In a single curve these spreads would be zero, which is an arbitrage-inconsistent assumption after 2008.
4. **Post-LIBOR USD:** SOFR is **both** the discount curve and the projection curve, so the multi-curve problem largely collapses back to a single curve, except for **term SOFR**, cross-currency basis, and credit-sensitive indices. EURIBOR still exists, so EUR remains multi-curve (€STR discounting + EURIBOR projections).

**Interpolation: zero-rate kinks cause forward-rate sawtooths.** On a segment where zero rates are linear, $R(T) = a + bT$, so $f(T) = R + TR' = a + 2bT$. The forward rate **jumps** at every node where the slope $b$ changes. **Applied to Table 4.4 (Python):**

| Segment (yrs) | $f$ at segment start (%) | $f$ at segment end (%) |
|---|---:|---:|
| 0.25 → 0.50 | 2.010 | 2.824 |
| 0.50 → 1.00 | 2.225 | 2.655 |
| 1.00 → 1.50 | 2.343 | 2.461 |
| 1.50 → 2.00 | 2.680 | 2.944 |

At $T = 1.0$ the instantaneous forward **drops** from 2.655% to 2.343% (−31 bp). At $T = 1.5$ it **jumps** from 2.461% to 2.680% (+22 bp). Economically absurd sawtooth forwards misprice anything that depends on forwards (FRAs, caps, swaptions) and create spurious P&L in hedges.

**Smoothing methods:**

| Method | Idea | Pros | Cons |
|---|---|---|---|
| Linear on zero rates | Hull's default | Simple, local | Sawtooth forwards |
| Linear on $\ln P$ (piecewise-flat forwards) | $f$ constant between nodes | Positive, local, stable hedges | Step-function forwards |
| Cubic spline (zero rates or $\ln P$) | $C^2$ curve through nodes | Smooth forwards | Non-local (a quote change ripples everywhere); can oscillate |
| Monotone-convex (Hagan–West, 2006) | Shape-preserving spline in forwards | Smooth, positive, fairly local | More complex |
| **Nelson–Siegel** (1987) | 4 parameters: level $\beta_0$, slope $\beta_1$, curvature $\beta_2$, decay $\tau$ | Parsimonious, economically interpretable | Doesn't reprice every instrument exactly |
| **Svensson** (1994) | NS + 2nd hump $\beta_3, \tau_2$ | Fits long-end humps; used by many central banks (Fed GSW curve, ECB) | Parameter instability |

Rule: **trading desks** need exact repricing (bootstrap + good interpolation). **Central banks and macro analysis** prefer smooth parametric fits (NS/Svensson).

### 14.3 FRA Convexity, SOFR Futures, and the Timing Adjustment (Preview of Ch. 6 & 30)
1. **Futures vs. forward rates (Ch. 6):** interest-rate futures are **settled daily**. A short futures position (which gains when rates rise) has gains reinvested at high rates and losses financed at low rates. So **futures rates > forward rates**. Ho–Lee convexity adjustment:
$$\text{Forward rate} = \text{Futures rate} - \tfrac12\sigma^2T_1T_2$$
Example: $\sigma = 1.2\%$, $T_1 = 8$, $T_2 = 8.25$ gives $\tfrac12(0.012)^2(8)(8.25) = 0.004752 =$ **47.5 bp** (Python ✔). The adjustment is negligible at short maturities and large at long ones.
2. **3-month SOFR futures (CME SR3)** settle on **compounded SOFR over the reference quarter** (backward-looking). The price is $100 - R$, where $R$ is known only at the **end** of the contract period. They replaced Eurodollar futures (LIBOR-based, forward-looking, delisted 2023).
3. **Timing (payment-delay) adjustment (Ch. 30):** a standard FRA pays $L(R_M - R_K)\tau$ at $T_2$ (natural time). If the payoff is paid at a **non-natural time** (e.g. LIBOR-in-arrears, or Hull's FRA settled at $T_1$ but discounted at $R_M$ rather than a fixed rate), the expected rate under the relevant forward measure differs from the forward rate:
$$\text{Adjustment} \approx \frac{R_F^2\,\sigma_F^2\,\tau\,T_1}{1 + R_F\tau}\quad(\text{in-arrears convexity correction, Ch. 30})$$
The **natural time** principle: a floating rate observed at $T_1$ for $[T_1, T_2]$ is a martingale under the $T_2$-forward measure **only if paid at $T_2$**.

### 14.4 Key-Rate Durations and PCA: Beyond Parallel Shifts
**Problem:** Macaulay or modified duration assumes **parallel** shifts. Real curves **twist** and **bend**.

**Key-rate durations (Ho, 1992):** choose key maturities $\{K_1, \dots, K_J\}$. Bump the zero rate at $K_j$ by 1 bp, with the bump tapering linearly to zero at the neighbouring key rates, and reprice:
$$\text{KRD}_j = -\frac{1}{B}\frac{\partial B}{\partial R(K_j)}, \qquad \sum_j \text{KRD}_j = \text{effective (parallel) duration}$$

**Example (Python): the Section 4.6 bond on the Table 4.2 curve, key rates at 0.5, 1, 1.5, 2y:**

| Key rate | KRD (yrs) | \$ change per bp (per \$100) |
|---:|---:|---:|
| 0.5y | 0.01487 | −0.000146 |
| 1.0y | 0.02877 | −0.000283 |
| 1.5y | 0.04155 | −0.000409 |
| 2.0y | 1.82757 | −0.017981 |
| **Sum** | **1.91277** | **−0.018819** |

**Twist test:** −10 bp at 0.5y, −3.33 at 1y, +3.33 at 1.5y, +10 bp at 2y (a steepener with average shift 0):
- Parallel duration predicts **ΔB ≈ 0** (no average change).
- KRDs predict $\Delta B = -B\sum_j \text{KRD}_j\,\Delta R_j = $ **−0.1788**.
- Exact reprice: **−0.1786** ✔.
Duration misses the risk entirely; KRDs capture it.

**Principal Component Analysis (PCA) of yield-curve changes** (Litterman–Scheinkman, 1991). Decompose the covariance matrix of daily changes in zero rates at many maturities: $\Sigma = V\Lambda V^\top$. Empirically, for G10 government and swap curves:

| Factor | Shape of loading vector | Typical share of variance |
|---|---|---|
| PC1 — **Level** | All maturities move the same direction, roughly equally | ≈ 80–90% |
| PC2 — **Slope / Twist** | Short end opposite long end | ≈ 5–15% |
| PC3 — **Curvature / Butterfly** | Wings vs. belly | ≈ 1–5% |

- **Factor durations:** $\text{FD}_k = -\frac{1}{B}\sum_j \frac{\partial B}{\partial R_j}v_{jk}$. Hedge the top three PCs and you neutralize about 95–99% of curve-risk variance with only three hedge instruments (e.g. 2y, 5y, 10y).
- Duration hedging ≈ hedging a pure PC1 that is assumed to be perfectly flat. PCA generalizes it with the **empirical** level shape (front-end volatility differs from long-end volatility) plus slope and curvature.
- (Hull covers PCA in detail in Ch. 22, "Value at Risk and Expected Shortfall".)

### 14.5 Redington Immunization & Convexity Bias
**Redington (1952) conditions** for a surplus $S(y) = PV_A(y) - PV_L(y)$ to be locally minimized at the current yield, so that it **can't go negative** for small parallel shifts:
$$\boxed{PV_A = PV_L,\qquad D_A = D_L,\qquad C_A > C_L}$$
Proof: $S(y_0) = 0$, $S'(y_0) = -PV_A D_A + PV_L D_L = 0$, and $S''(y_0) = PV_AC_A - PV_LC_L > 0$, so $S(y_0 + \Delta y) \approx \tfrac12 PV(C_A - C_L)(\Delta y)^2 \ge 0$.

**Worked example (Python):** liability = \$5,000 due at 5.95y, $y = 10\%$ continuous, $PV_L = 2{,}757.81$, $D_L = 5.95$, $C_L = 35.40$. Assets are a barbell of 1y and 10y zeros:
- Weights: $w_1 + w_{10} = 1$ and $w_1(1) + w_{10}(10) = 5.95$ give $w_{10} = 0.55$, $w_1 = 0.45$.
- Face values: 1y zero \$1,371.53 and 10y zero \$4,123.08. $C_A = 0.45(1) + 0.55(100) = 55.45 > 35.40$ ✔.

| Parallel shift | −2% | −1% | +1% | +2% |
|---|---:|---:|---:|---:|
| Surplus $S$ (\$) | **+12.39** | **+2.93** | **+2.61** | **+9.88** |

The surplus is positive for every parallel shift. But a **steepening twist** (short rates down, long rates up) hurts the barbell: its 10y asset loses while the 5.95y liability barely moves. **Redington protects only against parallel moves**, which is why KRD/PCA hedging (14.4) is needed in practice.

**Convexity bias / Jensen's inequality.** The price $P(y) = e^{-yT}$ is **convex** in $y$, so for a random future yield:
$$\mathbb{E}[e^{-yT}] > e^{-\mathbb{E}[y]T}$$
Example: $T = 10$, $y = 4\%$ or $6\%$ with equal probability, $\mathbb{E}[y] = 5\%$. $\mathbb{E}[P] = \tfrac12(e^{-0.4} + e^{-0.6}) = 0.60957$, while $P(\mathbb{E}[y]) = e^{-0.5} = 0.60653$.

Consequences:
1. **Long-maturity yields are pulled below expected average short rates** by convexity, and the effect grows roughly with $\tfrac12\sigma^2T^2$. This is why very long forward curves often **slope down** (see the NS example's falling long forward) even with a positive term premium.
2. **Yield = expectations + term premium − convexity bias.** Expectations theory, liquidity preference, and convexity together explain the curve's shape.
3. Convexity is **valuable** (an option-like long-gamma position), so markets **charge** for it through lower yields on high-convexity bonds (barbells, long zeros). The parallel-shift "free lunch" of 12.4 is exactly offset in equilibrium.

---

## 15. Complete Worked Solutions to All Practice Questions (4.1–4.26)

*All numerical answers were reproduced in Python. Rates are continuously compounded unless stated otherwise.*

---

### Question 4.1
**Problem:** A bank quotes 7% p.a. with quarterly compounding. What is the equivalent rate with (a) continuous and (b) annual compounding?

**Solution:**
- (a) $R_c = 4\ln\left(1 + \frac{0.07}{4}\right) = 4\ln(1.0175) = $ **6.9395%** p.a.
- (b) $R_1 = (1.0175)^4 - 1 = $ **7.1859%** p.a.

---

### Question 4.2
**Problem:** The 6-month and 1-year zero rates are both 5%. An 18-month bond pays a 4% coupon (semiannual; one coupon just paid) and yields 5.2%. Find the bond's price and the 18-month zero rate. All rates use semiannual compounding.

**Solution:**
- Cash flows: \$2 at 0.5y, \$2 at 1.0y, \$102 at 1.5y. Per-period yield $= 2.6\%$.
$$B = \frac{2}{1.026} + \frac{2}{1.026^2} + \frac{102}{1.026^3} = \mathbf{\$98.29}\ (98.2897)$$
- 18-month zero rate $R$ (semiannual): $\dfrac{2}{1.025} + \dfrac{2}{1.025^2} + \dfrac{102}{(1 + R/2)^3} = 98.2897$
$$\frac{102}{(1+R/2)^3} = 98.2897 - 1.95122 - 1.90363 = 94.4348 \;\Rightarrow\; (1 + R/2)^{-3} = 0.925832$$
$$R = 2\left[0.925832^{-1/3} - 1\right] = \mathbf{5.204\%}$$
(Upward-sloping curve, so the 18-month zero rate (5.204%) is above the bond's yield (5.2%).)

---

### Question 4.3
**Problem:** \$1,000 grows to \$1,100 in one year. Find the return with (a) annual, (b) semiannual, (c) monthly, (d) continuous compounding.

**Solution:** The growth factor is 1.1.
- (a) $1.1 - 1 = $ **10.000%**
- (b) $2\left(1.1^{1/2} - 1\right) = $ **9.762%**
- (c) $12\left(1.1^{1/12} - 1\right) = $ **9.569%**
- (d) $\ln 1.1 = $ **9.531%**

---

### Question 4.4
**Problem:** Continuous zero rates: 3m 3.0%, 6m 3.2%, 9m 3.4%, 12m 3.5%, 15m 3.6%, 18m 3.7%. Find the forward rates for quarters 2–6.

**Solution:** $R_F = \dfrac{R_2T_2 - R_1T_1}{0.25}$:

| Quarter | Computation | Forward rate |
|---|---|---:|
| 2nd (0.25–0.5) | $(3.2\times0.5 - 3.0\times0.25)/0.25$ | **3.4%** |
| 3rd (0.5–0.75) | $(3.4\times0.75 - 3.2\times0.5)/0.25$ | **3.8%** |
| 4th (0.75–1.0) | $(3.5\times1.0 - 3.4\times0.75)/0.25$ | **3.8%** |
| 5th (1.0–1.25) | $(3.6\times1.25 - 3.5\times1.0)/0.25$ | **4.0%** |
| 6th (1.25–1.5) | $(3.7\times1.5 - 3.6\times1.25)/0.25$ | **4.2%** |

---

### Question 4.5
**Problem:** With SOFR zero rates as in 4.4, value an FRA where the holder **pays SOFR and receives 4.5%** (quarterly compounded) for 3 months starting in 1 year, on \$1,000,000.

**Solution:**
1. Forward rate for 1.0–1.25 = 4.0% continuous. Convert to quarterly: $R_F = 4\left(e^{0.04/4} - 1\right) = $ **4.0201%**.
2. The payoff, assuming the forward is realized, occurs at $T_2 = 1.25$:
   $1{,}000{,}000\times(0.045 - 0.040201)\times0.25 = \$1{,}199.83$.
3. Discount at the 15-month rate (3.6%): $e^{-0.036\times1.25} = 0.955997$.
$$V = 1{,}199.83\times0.955997 = \mathbf{\$1{,}147.04}$$

---

### Question 4.6
**Problem:** The term structure is upward-sloping. Rank (a) the 5-year zero rate, (b) the yield on a 5-year coupon bond, and (c) the forward rate for 4.75–5 years. What changes if it slopes downward?

**Solution:**
- **Upward-sloping:** **(c) > (a) > (b)**.
  - The coupon bond's yield is a weighted average of zero rates out to 5 years, including the lower earlier ones, so it is **below** the 5-year zero.
  - The forward rate for the last quarter is the *marginal* rate at the long end, and by (4.6) it exceeds the 5-year zero rate.
- **Downward-sloping:** **(b) > (a) > (c)** (the reverse ordering).

---

### Question 4.7
**Problem:** What does duration tell you about a bond portfolio's sensitivity to interest rates? What are its limitations?

**Solution:**
- **What it tells you:** $\Delta B/B \approx -D\Delta y$. Duration is the approximate **percentage price change per unit change in yield** for a **small parallel shift** in the zero curve. Equivalently, it is the PV-weighted average time to receipt of cash flows.
- **Limitations:**
  1. **Parallel shifts only.** It ignores twists and butterflies (slope and curvature risk). Use KRDs or PCA instead.
  2. **Small shifts only.** It is a first-order approximation and ignores **convexity**, so it understates prices after both large rises and large falls.
  3. It assumes all yields change by the same amount, even across bonds of different credit quality and liquidity (spread changes are ignored).
  4. Duration itself changes as yields move and time passes, so hedges must be **rebalanced**.
  5. It doesn't apply directly to instruments with **embedded options** (callables, MBS), which need **effective duration** from repricing.

---

### Question 4.8
**Problem:** What continuously compounded rate is equivalent to 8% with monthly compounding?

**Solution:** $R_c = 12\ln\left(1 + \frac{0.08}{12}\right) = $ **7.9735%** p.a.

---

### Question 4.9
**Problem:** A deposit pays 4% continuous, with interest paid quarterly. How much interest is paid each quarter on \$10,000?

**Solution:** Equivalent quarterly rate $= 4\left(e^{0.01} - 1\right) = 4.0201\%$.
Quarterly interest $= 10{,}000\times\dfrac{0.040201}{4} = 10{,}000\left(e^{0.01} - 1\right) = $ **\$100.50**.

---

### Question 4.10
**Problem:** Zero rates (continuous) for 6, 12, 18, 24, 30 months are 4.0, 4.2, 4.4, 4.6, 4.8%. Price a 30-month bond with face 100 and a 4% semiannual coupon.

**Solution:**
$$B = 2e^{-0.04\times0.5} + 2e^{-0.042\times1.0} + 2e^{-0.044\times1.5} + 2e^{-0.046\times2.0} + 102e^{-0.048\times2.5}$$
$$= 1.96040 + 1.91774 + 1.87226 + 1.82421 + 90.46588 = \mathbf{\$98.04}\ (98.0405)$$

---

### Question 4.11
**Problem:** A 3-year bond pays an 8% coupon semiannually and has a cash price of 104. Find its yield.

**Solution:** Solve $\sum_{k=1}^{6}4e^{-0.5ky} + 100e^{-3y} = 104$ by Newton–Raphson or Brent:
- $y = $ **6.407%** (continuous compounding).
- Equivalent semiannual: $2(e^{y/2} - 1) = $ **6.511%** (bond-equivalent yield).

---

### Question 4.12
**Problem:** Zero rates for 6, 12, 18, 24 months are 5%, 6%, 6.5%, 7% (continuous). Find the 2-year par yield.

**Solution:**
- $d = e^{-0.07\times2} = 0.869358$
- $A = e^{-0.025} + e^{-0.06} + e^{-0.0975} + e^{-0.14} = 3.693535$
- $c = \dfrac{(100 - 86.9358)\times2}{3.693535} = $ **7.074%** p.a. (semiannual compounding). As a check, this equals 6.952% continuous, which lies between the 6.5% and 7% zero rates, as it should.

---

### Question 4.13
**Problem:** Continuous zero rates for years 1–5: 2.0, 3.0, 3.7, 4.2, 4.5%. Find forward rates for years 2–5.

**Solution:** $R_F^{(n)} = nR_n - (n-1)R_{n-1}$:
- Year 2: $6.0 - 2.0 = $ **4.0%**
- Year 3: $11.1 - 6.0 = $ **5.1%**
- Year 4: $16.8 - 11.1 = $ **5.7%**
- Year 5: $22.5 - 16.8 = $ **5.7%**

---

### Question 4.14
**Problem:** A 10-year 8% coupon bond sells for \$90 and a 10-year 4% coupon bond sells for \$80. Find the 10-year zero rate. (Hint: long two 4% bonds, short one 8% bond.)

**Solution:**
- **Coupons:** $2\times4 - 8 = 0$ on every date, so all coupons cancel, whatever the frequency.
- **Principal at year 10:** $2\times100 - 100 = 100$.
- **Cost today:** $2\times80 - 90 = 70$.
- The portfolio is a **synthetic 10-year zero-coupon bond**: pay \$70 now, receive \$100 in 10 years.
$$R = \frac{\ln(100/70)}{10} = \mathbf{3.567\%}\text{ (continuous)} \qquad \left[(100/70)^{0.1} - 1 = 3.631\%\text{ annual}\right]$$

---

### Question 4.15
**Problem:** Why is liquidity preference theory consistent with term structures being upward-sloping more often than downward-sloping?

**Solution:**
- Lenders (depositors) prefer **short** maturities for liquidity and flexibility. Borrowers prefer **long** fixed-rate borrowing for certainty.
- Intermediaries such as banks must induce lenders to go long and borrowers to go short, so they **raise long-term rates** relative to expected future short rates (Tables 4.7 → 4.8).
- So forward rates = expected future short rates **+ a positive liquidity premium**.
- If short rates are expected to stay flat, the curve **slopes upward**. A downward slope occurs only when the market expects short rates to **fall enough to outweigh** the premium. That happens less often, which explains the observed asymmetry.

---

### Question 4.16
**Problem:** "When the zero curve is upward-sloping, the zero rate for a maturity exceeds the par yield for that maturity; downward-sloping, the reverse." Explain.

**Solution:**
- The par yield is the yield on a coupon bond priced at par. It is (approximately) a weighted average of the zero rates for **all** coupon dates up to maturity, with most weight on the final date.
- **Upward-sloping:** earlier coupons are discounted at **lower** zero rates, so the average (par yield) is **below** the maturity zero rate.
- **Downward-sloping:** earlier zero rates are **higher**, so the par yield is **above** the maturity zero rate.
- Example: the Table 4.2 2-year par yield is 6.87% semiannual = $2\ln(1.034365) = 6.757\%$ continuous, which is below the 6.8% 2-year zero rate.

---

### Question 4.17
**Problem:** Why does a repo loan involve very little credit risk?

**Solution:** It is **collateralized**. The lender of cash holds the securities. If the borrower defaults on the repurchase, the lender keeps (and can sell) the securities. If the lender fails to return them, the borrower keeps the cash. Collateral is typically high-quality (Treasuries), and a **haircut** plus daily **margining** protects against changes in collateral value. Most repos are also very short-dated (overnight), which limits exposure further.

---

### Question 4.18
**Problem:** A 5-year bond yields 7% (continuous) and pays an 8% annual coupon. Find (a) its price, (b) its duration, (c) the duration-predicted price effect of a 0.2% yield **decrease**, and (d) the exact price at 6.8%.

**Solution:**

| $t$ | CF | PV at 7% | Weight | $t\times$Weight |
|---:|---:|---:|---:|---:|
| 1 | 8 | 7.4592 | 0.0724 | 0.0724 |
| 2 | 8 | 6.9549 | 0.0675 | 0.1350 |
| 3 | 8 | 6.4847 | 0.0629 | 0.1888 |
| 4 | 8 | 6.0463 | 0.0587 | 0.2347 |
| 5 | 108 | 76.1063 | 0.7385 | 3.6926 |
| **Total** | | **103.0513** | 1.0000 | **4.3235** |

- (a) $B = $ **\$103.05**
- (b) $D = $ **4.3235 years**
- (c) $\Delta B = -BD\Delta y = -103.0513\times4.3235\times(-0.002) = $ **+0.8911**, giving a predicted price of **103.9424**.
- (d) Exact at 6.8%: $\sum c_ie^{-0.068t_i} = $ **103.9466**. This agrees with (c) to within 0.004. The small gap is the convexity effect: the exact price is higher, as convexity predicts for a yield fall.

---

### Question 4.19
**Problem:** 6-month and 1-year T-bills cost 94.0 and 89.0. A 1.5-year bond with \$4 semiannual coupons costs 94.84. A 2-year bond with \$5 semiannual coupons costs 97.12. Find the 6m, 1y, 1.5y, 2y zero rates.

**Solution (continuous compounding):**
- 6m: $R = 2\ln(100/94) = $ **12.375%**
- 1y: $R = \ln(100/89) = $ **11.653%**
- 1.5y: $4(0.94) + 4(0.89) + 104e^{-1.5R} = 94.84$ gives $e^{-1.5R} = \dfrac{94.84 - 7.32}{104} = 0.841538$, so $R = $ **11.502%**.
  *(Note: $e^{-0.5R_{0.5}} = 0.94$ and $e^{-R_1} = 0.89$ exactly, so we use the bill prices directly as discount factors.)*
- 2y: $5(0.94) + 5(0.89) + 5(0.841538) + 105e^{-2R} = 97.12$ gives $e^{-2R} = \dfrac{97.12 - 13.3577}{105} = 0.797736$, so $R = $ **11.299%**.

(Downward-sloping curve.)

---

### Question 4.20
**Problem:** "An interest rate swap where 6-month LIBOR is exchanged for 5% fixed on \$100M for 5 years involves a known cash flow and a portfolio of nine FRAs." Explain.

**Solution:**
- 5 years of semiannual exchanges gives **10 exchange dates** (0.5, 1.0, …, 5.0).
- Each exchange at $t_k$ swaps $\$100\text{M}\times0.05\times0.5 = \$2.5\text{M}$ fixed for $\$100\text{M}\times L_{k-1}\times0.5$, where LIBOR $L_{k-1}$ is **set at $t_{k-1}$**.
- **First exchange** (at 0.5y): LIBOR for it is set **today** at $t=0$, so it is a **known cash flow**.
- **The remaining nine exchanges** (at 1.0, …, 5.0y) each swap the fixed 5% for a not-yet-known future LIBOR rate. Each is exactly an **FRA**.
- So swap = 1 known cash flow + 9 FRAs. This is why swaps can be valued by assuming forward rates are realized (Ch. 7).

---

### Question 4.21
**Problem:** An annually compounded rate is 11%. Express it with (a) semiannual, (b) quarterly, (c) monthly, (d) weekly, (e) daily compounding.

**Solution:** $R_m = m\left[(1.11)^{1/m} - 1\right]$:
- (a) $m = 2$: **10.7131%**
- (b) $m = 4$: **10.5733%**
- (c) $m = 12$: **10.4815%**
- (d) $m = 52$: **10.4465%**
- (e) $m = 365$: **10.4375%** *(continuous limit: $\ln1.11 = 10.4360\%$)*

---

### Question 4.22
**Problem:** Treasury zero rates (continuous): 0.5y 2.0%, 1.0y 2.3%, 1.5y 2.7%, 2.0y 3.2%. The bond pays \$20 coupons at each date and \$1,000 principal at 2y. Find (a) its theoretical price and (b) its yield.

**Solution:**
- (a) $B = 20e^{-0.01} + 20e^{-0.023} + 20e^{-0.0405} + 1020e^{-0.064} = 19.8010 + 19.5452 + 19.2062 + 956.7651 = $ **\$1,015.32**
- (b) Solve $\sum 20e^{-yt_i} + 1000e^{-2y} = 1015.3175$: $y = $ **3.178%** (continuous), or 3.203% semiannual.

---

### Question 4.23
**Problem:** A 5-year bond pays a 5% coupon semiannually and costs 104. Find its yield.

**Solution:** Solve $\sum_{k=1}^{10}\dfrac{2.5}{(1 + y/2)^k} + \dfrac{100}{(1 + y/2)^{10}} = 104$ (in Excel: `=RATE(10,2.5,-104,100)*2`, or Solver):
- $y = $ **4.107%** (semiannual compounding)
- Continuous equivalent: $2\ln(1 + y/2) = $ **4.065%**. Annual equivalent: 4.149%.
(Premium bond, so the yield is below the coupon rate.)

---

### Question 4.24
**Problem:** 5% p.a. with semiannual compounding. Find the equivalent rate with (a) annual, (b) monthly, (c) continuous compounding.

**Solution:**
- (a) $(1.025)^2 - 1 = $ **5.0625%**
- (b) $12\left[(1.025)^{1/6} - 1\right] = $ **4.9487%**
- (c) $2\ln(1.025) = $ **4.9385%**

---

### Question 4.25
**Problem:** Portfolio A: a 1-year zero with face \$2,000 plus a 10-year zero with face \$6,000. Portfolio B: a 5.95-year zero with face \$5,000. All yields are 10% (continuous). (a) Show the durations are equal. (b) Show the percentage changes for a 0.1% yield rise are equal. (c) Find the percentage changes for a 5% rise.

**Solution:**
- **(a)**
  - $V_A = 2000e^{-0.1} + 6000e^{-1.0} = 1{,}809.67 + 2{,}207.28 = 4{,}016.95$
  - $D_A = \dfrac{1\times1809.67 + 10\times2207.28}{4016.95} = $ **5.945 ≈ 5.95 years**
  - $V_B = 5000e^{-0.595} = 2{,}757.81$, and $D_B = $ **5.95 years** (a zero coupon bond's duration equals its maturity)
  - The durations are equal to two decimal places (Hull's intended answer: "both ≈ 5.95").
- **(b)** Exact repricing at $y = 10.1\%$:
  - A: $\Delta V/V = $ **−0.5918%**
  - B: $\Delta V/V = $ **−0.5932%**
  - Both are essentially $-D\times0.001 \approx -0.595\%$, so they are the same for small shifts.
- **(c)** Exact repricing at $y = 15\%$:
  - A: $\dfrac{2000e^{-0.15} + 6000e^{-1.5}}{4016.95} - 1 = $ **−23.82%**
  - B: $e^{-5.95\times0.05} - 1 = $ **−25.73%**
  - **Why A loses less:** A is a **barbell** with convexity $C_A = 55.40$. B is a **bullet** with $C_B = 35.40$.
  - Duration alone predicts about −29.7% for both. Adding the convexity term gives −22.80% (A) and −25.32% (B), much closer to the exact values.

---

### Question 4.26
**Problem:** Verify the Section 4.6 bond price with DerivaGem. Test DV01 for a 1-bp rise, estimate duration from DV01, use DV01 and Gamma to predict a 200-bp rise, and estimate convexity from Gamma. (DerivaGem: DV01 = $dB/dy$ with $y$ in bp; Gamma = $d^2B/dy^2$ with $y$ in percent.)

**Solution (replicated in Python by shifting all Table 4.2 zero rates in parallel):**
1. **Price:** $B = $ **98.3851** ✔ (matches \$98.39).
2. **DV01:** $B(z + 1\text{bp}) - B(z) = $ **−0.01882** per \$100 face. A central difference gives the same −0.018819. The 1-bp repricing and the derivative estimate agree to 6 decimals, so **DV01 predicts a 1-bp move almost perfectly**.
3. **Duration from DV01:** $D \approx -\dfrac{\text{DV01}}{B\times0.0001} = \dfrac{0.018819}{0.0098385} = $ **1.913 years**. *(Yield-based Macaulay duration at $y = 6.762\%$ is 1.9135, essentially identical.)*
4. **Gamma** (with $y$ in %): $\dfrac{d^2B}{dy^2}\Big|_{\text{decimal}}\times10^{-4} = 369.31\times10^{-4} = $ **0.03693**.
5. **200-bp prediction:** $\Delta B \approx \text{DV01}\times200 + \tfrac12\,\text{Gamma}\times(2)^2 = -3.7638 + 0.0739 = $ **−3.690**. The exact full repricing gives **−3.691**. Duration alone would give −3.764 (error 0.07); with Gamma the error is only 0.001.
6. **Convexity from Gamma:** $C = \dfrac{\text{Gamma}\times10^4}{B} = \dfrac{369.31}{98.385} = $ **3.754** (years²).
   Check: the zero-coupon bullet at 2y would have $C = 4$, and the coupons pull it slightly lower (as do the PV weights at $t < 2$).

*(DerivaGem's exact output may differ in the 4th–5th decimal depending on its yield-shift convention. The method and results above are the textbook-consistent ones.)*

---

## 16. Mastery Checklist & Formula Sheet

### 16.1 Formula Sheet

| Concept | Formula |
|---|---|
| Discrete growth | $A(1 + R/m)^{mn}$ |
| Continuous growth / discount | $Ae^{Rn}$ / $Ae^{-Rn}$ |
| Frequency conversion | $R_2 = m_2[(1 + R_1/m_1)^{m_1/m_2} - 1]$ |
| Continuous ↔ discrete | $R_c = m\ln(1 + R_m/m)$; $R_m = m(e^{R_c/m} - 1)$ |
| Compounded RFR | $\left[\prod(1 + r_i d_i/360) - 1\right]\times 360/D$ |
| Bond price (zero curve) | $B = \sum c_i e^{-R_it_i}$ |
| Yield | $B = \sum c_ie^{-yt_i}$ (solve for $y$) |
| Par yield | $c = (100 - 100d)m/A$ |
| Forward rate | $R_F = \frac{R_2T_2 - R_1T_1}{T_2 - T_1} = R_2 + (R_2 - R_1)\frac{T_1}{T_2 - T_1}$ |
| Instantaneous forward | $f = R + T\,\partial R/\partial T = -\partial \ln P/\partial T$ |
| Zero from forwards | $R(0,T) = \frac1T\int_0^T f(0,u)du$ |
| FRA payoff (receive fixed) at $T_2$ | $L(R_K - R_M)\tau$ |
| FRA value (receive fixed) | $L(R_K - R_F)\tau e^{-R_2T_2}$ |
| Macaulay duration | $D = \sum t_i c_ie^{-yt_i}/B$ |
| Duration relationship | $\Delta B = -BD\Delta y$ |
| Modified duration | $D^* = D/(1 + y/m)$; $\Delta B = -BD^*\Delta y$ |
| Dollar duration / DV01 | $D_\$ = BD^*$; DV01 $\approx -D_\$\times10^{-4}$ |
| Convexity | $C = \sum c_it_i^2e^{-yt_i}/B$ |
| 2nd-order price change | $\Delta B/B \approx -D\Delta y + \tfrac12C(\Delta y)^2$ |
| Redington | $PV_A = PV_L$, $D_A = D_L$, $C_A > C_L$ |
| Futures–forward convexity adj. | $\text{Fwd} = \text{Fut} - \tfrac12\sigma^2T_1T_2$ |

### 16.2 Self-Test Checklist
- [ ] Can I explain why "10% p.a." is meaningless without a compounding frequency, and convert between any two frequencies?
- [ ] Can I explain why derivatives traders don't use Treasury rates as risk-free (capital, tax, plus liquidity/specialness) and what they use instead?
- [ ] Can I explain LIBOR's fatal flaw, list the five RFRs and which are secured, and say why compounded-in-arrears rates are backward-looking?
- [ ] Can I compute the SOFR compounded rate over a period that includes weekends?
- [ ] Can I price a bond off a zero curve, solve for its yield (Newton–Raphson), and derive the par yield formula?
- [ ] Can I run the bootstrap on Table 4.3 by hand and reproduce Table 4.4 (1.603, 2.010, 2.225, 2.284, 2.416)?
- [ ] Can I derive $R_F$ from no-arbitrage, show $R_F > R_2$ when the curve slopes up, and take the instantaneous limit?
- [ ] Can I set up a borrow/lend strategy that locks in a forward rate?
- [ ] Can I get FRA payoff signs right (receive-fixed vs. pay-fixed) and value an FRA by "assume forwards are realized"?
- [ ] Can I explain why Orange County's inverse floaters + repo leverage created enormous duration?
- [ ] Can I compute Macaulay, modified, and dollar duration and DV01, and explain the parallel-shift assumption?
- [ ] Can I explain why barbells have more convexity than bullets ($C = D^2 + \text{Var}_w(t)$), and why that isn't a free lunch?
- [ ] Can I state expectations, segmentation, and liquidity-preference theories and explain the bank ALM mechanism behind liquidity preference?
- [ ] Can I distinguish interest-rate risk from liquidity/rollover risk (Northern Rock)?
- [ ] Can I explain sawtooth forwards from linear zero interpolation, and what NS/Svensson/splines fix?
- [ ] Can I compute key-rate durations and explain why a twist hurts a duration-matched portfolio?
- [ ] Can I prove Redington's conditions and explain convexity bias via Jensen's inequality?
