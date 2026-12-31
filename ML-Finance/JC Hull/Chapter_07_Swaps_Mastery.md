# Chapter 7: Swaps — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 7 (pp. 172–200)

> **Chapter Thesis:** A swap is a **portfolio of forward contracts**. An interest rate swap is a strip of FRAs, and a fixed-for-fixed currency swap is a strip of FX forwards. Both are therefore valued the same way: **assume today's forward rates are realized, then discount at the risk-free rate**. Equivalently, a swap is a **long position in one bond and a short position in another**. The two views always give the same number. Everything else in the chapter (hedging uses, comparative advantage, how value drifts through time, credit exposure) follows from knowing *which* individual forwards in the strip have positive value and which have negative value.

> **Verification note:** Every number in this guide (Tables 7.1–7.7, the OIS bootstrap, Examples 7.1–7.3, the extensions, and all 23 practice problems) was recomputed in Python. Swap values were checked by both the forward method and the bond method where both apply. Textbook typos are flagged with ⚠️. Examples labelled *illustrative* use inputs chosen for this guide, not taken from Hull.

---

## Table of Contents

1. [Big Picture: What a Swap Really Is](#1-big-picture-what-a-swap-really-is)
2. [Section 7.1 — Mechanics of Interest Rate Swaps](#2-section-71--mechanics-of-interest-rate-swaps)
3. [Section 7.2 — Determining Risk-Free Rates](#3-section-72--determining-risk-free-rates)
4. [Section 7.3 — Reasons for Trading Interest Rate Swaps](#4-section-73--reasons-for-trading-interest-rate-swaps)
5. [Section 7.4 — The Organization of Trading](#5-section-74--the-organization-of-trading)
6. [Section 7.5 — The Comparative-Advantage Argument](#6-section-75--the-comparative-advantage-argument)
7. [Section 7.6 — Valuation of Interest Rate Swaps](#7-section-76--valuation-of-interest-rate-swaps)
8. [Section 7.7 — How the Value Changes Through Time](#8-section-77--how-the-value-changes-through-time)
9. [Section 7.8 — Fixed-for-Fixed Currency Swaps](#9-section-78--fixed-for-fixed-currency-swaps)
10. [Section 7.9 — Valuation of Fixed-for-Fixed Currency Swaps](#10-section-79--valuation-of-fixed-for-fixed-currency-swaps)
11. [Section 7.10 — Other Currency Swaps](#11-section-710--other-currency-swaps)
12. [Section 7.11 — Credit Risk](#12-section-711--credit-risk)
13. [Section 7.12 — Credit Default Swaps](#13-section-712--credit-default-swaps)
14. [Section 7.13 — Other Types of Swaps](#14-section-713--other-types-of-swaps)
15. [Advanced Quantitative & Practitioner Extensions](#15-advanced-quantitative--practitioner-extensions)
16. [Complete Worked Solutions to All Practice Questions (7.1–7.23)](#16-complete-worked-solutions-to-all-practice-questions-71723)
17. [Formula Sheet, Common Traps & Mastery Checklist](#17-formula-sheet-common-traps--mastery-checklist)

---

## 1. Big Picture: What a Swap Really Is

### 1.1 Definition and Origin

A **swap** is an over-the-counter agreement between two companies to **exchange cash flows in the future**. The agreement fixes (i) the payment dates and (ii) how each cash flow is calculated, usually from the future value of an interest rate, exchange rate, or other market variable.

**Origin: IBM and the World Bank, 1981 (a currency swap).**
- The World Bank had **USD** borrowings. It was restricted in how much Deutsche mark (DEM) and Swiss franc (CHF) borrowing it could do directly.
- IBM had **DEM and CHF** borrowings.
- The World Bank agreed to pay the interest on IBM's borrowings, and IBM agreed to pay the interest on the World Bank's borrowings.

### 1.2 A Forward Is a One-Date Swap

On March 1, 2022, a company agrees to buy 100 oz of gold in one year at \$1,700/oz. Because gold can be sold on receipt, this is the same as a swap in which, on March 1, 2023, the company **pays \$170,000** and **receives $100S$**.

$$\text{Forward} = \text{swap with one exchange date} \qquad\Longleftrightarrow\qquad \text{Swap} = \text{strip of forwards at one common price}$$

> **The key consequence:** every forward in a swap has the **same** delivery price (the fixed rate), although the fair forward price differs by maturity. So at inception the *individual* forwards are generally **not** worth zero. Only their **sum** is. Sections 7.7, 7.9 and 7.11 all rest on this fact.

### 1.3 Two Equivalent Views

| | **View A: strip of forwards** | **View B: exchange of two bonds** |
|---|---|---|
| Interest rate swap | Portfolio of FRAs | Fixed-rate bond vs. floating-rate bond |
| Currency swap | Portfolio of FX forwards | Domestic bond vs. foreign bond |
| Best for | Seeing *when* value and credit exposure arise | Fast valuation, duration and hedging |
| Recipe | Forwards realized → net → discount | Price each bond → subtract |

### 1.4 Chapter Roadmap

```mermaid
flowchart LR
    A["7.1 Mechanics<br/>OIS vs LIBOR swaps"] --> B["7.2 OIS zero curve<br/>swap rate = par yield"]
    A --> C["7.3 Uses<br/>transform assets and liabilities"]
    C --> D["7.4 Dealers, day counts,<br/>confirmations"]
    C --> E["7.5 Comparative advantage<br/>and its flaw"]
    B --> F["7.6 Valuation<br/>forwards realized"]
    F --> G["7.7 Value through time"]
    E --> H["7.8 to 7.10<br/>Currency swaps"]
    F --> H
    G --> I["7.11 Credit risk"]
    H --> I
    I --> J["7.12 to 7.13<br/>CDS and exotic swaps"]
```

---

## 2. Section 7.1 — Mechanics of Interest Rate Swaps

### 2.1 Definition

> **Interest rate swap:** interest at a **predetermined fixed rate**, applied to a certain principal, is exchanged for interest at a **floating reference rate**, applied to the **same principal**, with regular exchanges for an agreed period.

The principal is called **notional** because it is never exchanged in an interest rate swap. It only scales the interest payments.

### 2.2 LIBOR vs. Overnight Reference Rates

| Feature | LIBOR | Overnight-based (SOFR, SONIA) |
|---|---|---|
| Source | **Estimates** submitted by banks | **Actual transactions** |
| Native tenor | One day to one year | One day, converted to longer periods by averaging |
| Conversion | None needed | Usually **daily compounding** (§4.2); sometimes a simple average (CME 1-month SOFR futures) |
| When is the period's rate known? | **Beginning** of the period (forward-looking) | **End** of the period (backward-looking) |
| Credit risk | Some bank credit risk | Considered **risk-free** |

**The legacy problem.** Many LIBOR swaps have long lives. A 20-year swap negotiated at the end of 2013 still had 12 years to run at the end of 2021. Hull expected three-month U.S. LIBOR to be estimated as **three-month SOFR + $x$**, with $x$ based on the historical average difference. §15.6 covers what actually happened.

> **Precision note:** Hull describes overnight rates as based on transactions "between banks". That fits SONIA. **SOFR** is based on overnight **Treasury repo** transactions, which include many non-bank participants.

### 2.3 Overnight Indexed Swaps (OISs)

An **OIS** exchanges a fixed rate for a reference rate calculated from **realized overnight rates**.

- **Life of one year or less:** a **single** exchange at the end.
- **Life greater than one year:** in Hull's convention, divided into **three-month subperiods** with an exchange at the end of each.
- OISs lasting ten years or longer are traded.

> **Practice note:** the standard interdealer USD SOFR OIS actually uses **annual** payments on both legs, with **Act/360** on both. Hull's quarterly structure is a legitimate contract and makes the LIBOR comparison easy. Use it for exam questions.

### 2.4 The Apple–Citigroup Swap (Figure 7.1 and Table 7.1)

**Terms:** two-year OIS starting March 8, 2022; notional \$100 million; Apple pays **3% fixed**; Citigroup pays **three-month SOFR**; quarterly exchanges.

```
                     3.0% fixed
        +-----------+  <-----------  +---------+
        | Citigroup |                |  Apple  |
        +-----------+  ----------->  +---------+
                   Floating (SOFR)

     Apple = fixed-rate payer     Citigroup = floating-rate payer
```

Fixed payment each quarter: $0.25\times 3\%\times\$100\text{M} = \$750{,}000$.

**Table 7.1: one possible outcome (\$000s, cash flows to Apple)**

| Date | SOFR rate (%) | Floating received | Fixed paid | Net |
|---|---|---|---|---|
| June 8, 2022 | 2.20 | 550 | 750 | **−200** |
| Sept. 8, 2022 | 2.60 | 650 | 750 | **−100** |
| Dec. 8, 2022 | 2.80 | 700 | 750 | **−50** |
| Mar. 8, 2023 | 3.10 | 775 | 750 | **+25** |
| June 8, 2023 | 3.30 | 825 | 750 | **+75** |
| Sept. 8, 2023 | 3.40 | 850 | 750 | **+100** |
| Dec. 8, 2023 | 3.60 | 900 | 750 | **+150** |
| Mar. 8, 2024 | 3.80 | 950 | 750 | **+200** |
| **Total** | | **6,200** | **6,000** | **+200** |

**Points to absorb:**
1. Payments are **netted**. On June 8, 2022 Apple simply pays \$200,000.
2. There are **eight** exchanges (2 years × 4).
3. The 2.20% rate is compounded from overnight rates *between March 8 and June 8*, so it is known only on **June 8**.

### 2.5 OIS vs. LIBOR Swap: Only the Information Timing Differs

Change the heading "SOFR rate" to "LIBOR rate" and Table 7.1 becomes a LIBOR swap.

```
                 Mar 8              Jun 8              Sep 8
                   |------ Q1 --------|------ Q2 --------|
  LIBOR swap:   2.20% KNOWN        2.20% PAID
                                   2.60% KNOWN        2.60% PAID
  OIS:                             2.20% KNOWN + PAID
                                                      2.60% KNOWN + PAID
```

> ⚠️ **Textbook typo (p. 174):** the text says the first exchange is on "June 8, **2002**". It should read **2022**.

---

## 3. Section 7.2 — Determining Risk-Free Rates

### 3.1 OIS Rates of One Year or Less

An OIS has **zero value** when first entered into, like a forward contract. The fixed rate that achieves this is the **OIS rate**. For maturities of one year or less there is only one exchange, so the OIS rate **is** the risk-free zero rate, apart from the compounding convention.

### 3.2 Longer Maturities: The Par Bond Argument

**Step 1: Add fictitious principal exchanges.** Exchanging \$100M for \$100M at maturity changes nothing. Table 7.2 adds it, so the last row of Table 7.1 becomes floating 100,950, fixed 100,750, net still +200.

**Step 2: The swap is now two bonds.** The floating column is a floating-rate bond and the fixed column is a fixed-rate bond.

**Step 3: The floating-rate bond is worth par.** It provides exactly the payments needed to service \$100M borrowed at successive overnight rates: roll the loan daily, pay the accumulated interest each quarter, and repay \$100M at the end. Cash flows that exactly service a \$100M loan are worth \$100M.

**Step 4: The fixed-rate bond is also worth par**, because the swap is worth zero.

$$\boxed{\text{OIS (swap) rate for maturity } T = \text{coupon on a } T\text{-year risk-free bond worth par} = \text{par yield}}$$

With $m$ payments per year and discount factors $P(0,t_i)$:

$$\boxed{s = \frac{1 - P(0,t_n)}{\frac{1}{m}\sum_{i=1}^{n}P(0,t_i)}} $$

OIS rates can therefore be bootstrapped exactly as Treasury rates were in Section 4.7.

### 3.3 Table 7.3 Reproduced

| OIS maturity | OIS rate | Compounding frequency | Zero rate (cont. comp.) | How obtained |
|---|---|---|---|---|
| 1 month | 1.8% | Monthly | 1.7987% | $12\ln(1 + 0.018/12)$ |
| 3 months | 2.0% | Quarterly | 1.9950% | $4\ln(1 + 0.020/4)$ |
| 6 months | 2.2% | Semiannual | 2.1880% | $2\ln(1 + 0.022/2)$ |
| 12 months | 2.5% | Annual | 2.4693% | $\ln(1.025)$ |
| 2 years | 3.0% | Quarterly | **2.9994%** | Iterative search |
| 5 years | 4.0% | Quarterly | **4.0401%** | Iterative search |

**The two-year search in detail.** Assume zero rates are linear between maturities. Let $x$ be the two-year zero rate. For $1 < t < 2$, $z(t) = 2.4693\% + (x - 2.4693\%)(t-1)$. Choose $x$ so the 3% quarterly bond is worth par:

$$\sum_{i=1}^{8}0.75\,e^{-z(t_i)t_i} + 100\,e^{-2x} = 100 \quad\Longrightarrow\quad x = 2.9994\%$$

| $t$ (years) | 0.25 | 0.50 | 0.75 | 1.00 | 1.25 | 1.50 | 1.75 | 2.00 |
|---|---|---|---|---|---|---|---|---|
| $z(t)$ (%) | 1.9950 | 2.1880 | 2.3286 | 2.4693 | 2.6018 | 2.7343 | 2.8668 | 2.9994 |
| $P(0,t)$ | 0.99502 | 0.98912 | 0.98269 | 0.97561 | 0.96800 | 0.95982 | 0.95107 | 0.94178 |

**Check:** annuity $=\frac14\sum P = 1.94078$, so $s = (1 - 0.94178)/1.94078 = 3.000\%$. ✔

> **Why 2.9994% and not 2.9888%?** Converting 3% quarterly to continuous gives $4\ln(1.0075) = 2.9888\%$. The zero rate is higher because the curve slopes upward: coupons are discounted at lower short rates, so the final payment must be discounted at a rate above the par yield.

---

## 4. Section 7.3 — Reasons for Trading Interest Rate Swaps

### 4.1 Transforming a Liability

**Apple: floating → fixed (Figure 7.3).** Apple borrows \$100M at floating + 0.1% and uses the Figure 7.1 swap.

```
                3.0%
 +-----------+ <-------- +-------+
 | Citigroup |           | Apple | ----> Floating + 0.1%  (lenders)
 +-----------+ --------> +-------+
               Floating
```

| Apple's cash flow | Rate |
|---|---|
| Pays lenders | −(Floating + 0.1%) |
| Receives under swap | +Floating |
| Pays under swap | −3.0% |
| **Net** | **−3.1% fixed** |

**Intel: fixed → floating (Figure 7.4).** Intel has borrowed \$100M at 3.2% and enters a swap paying floating and receiving 2.97%.

| Intel's cash flow | Rate |
|---|---|
| Pays lenders | −3.2% |
| Receives under swap | +2.97% |
| Pays under swap | −Floating |
| **Net** | **−(Floating + 0.23%)** |

### 4.2 Transforming an Asset

**Apple: fixed → floating (Figure 7.5).** Apple owns \$100M of bonds earning 2.7%: $2.7\% + \text{Floating} - 3.0\% = \textbf{Floating} - \textbf{0.30\%}$.

**Intel: floating → fixed (Figure 7.6).** Intel owns \$100M earning floating − 0.2%: $(\text{Floating} - 0.2\%) - \text{Floating} + 2.97\% = \textbf{2.77\%}$.

> ⚠️ **Textbook typo (p. 178):** the caption of Figure 7.6 refers to "the swap in Figure **7.3**". Intel's swap is in Figure **7.4**.

### 4.3 Summary Matrix

| Swap position | Liability effect | Asset effect | Gains when rates |
|---|---|---|---|
| **Pay fixed, receive floating** (Apple) | Floating loan → fixed loan | Fixed asset → floating asset | **Rise** |
| **Receive fixed, pay floating** (Intel) | Fixed loan → floating loan | Floating asset → fixed asset | **Fall** |

> **Memory aid:** the swap leg you *receive* cancels a liability of the same type. The leg you *pay* cancels an asset of the same type. Whatever is left is your new exposure.

> **What a swap does not change:** the swap converts the *reference rate*, not the borrower's *credit spread*. Apple's 10 bp spread passes straight through into the 3.1%. If the loan must be refinanced at a wider spread, the "fixed" cost rises. This is the heart of §6.3 below.

---

## 5. Section 7.4 — The Organization of Trading

### 5.1 Market Makers and Bid–Ask Quotes (Table 7.4)

| Maturity (years) | Bid | Ask | Swap rate (mid) |
|---|---|---|---|
| 2 | 2.97 | 3.00 | 2.985 |
| 3 | 3.05 | 3.08 | 3.065 |
| 4 | 3.15 | 3.19 | 3.170 |
| 5 | 3.26 | 3.30 | 3.280 |
| 7 | 3.40 | 3.44 | 3.420 |
| 10 | 3.48 | 3.52 | 3.500 |

$$\boxed{\begin{aligned}\textbf{Bid} &= \text{fixed rate the dealer \textbf{pays}}\\ \textbf{Ask} &= \text{fixed rate the dealer \textbf{receives}}\\ \textbf{Swap rate} &= (\text{Bid} + \text{Ask})/2\end{aligned}}$$

**Consistency check:** Apple pays 3.00% (the 2-year ask). Intel receives 2.97% (the 2-year bid). With offsetting trades on \$100M, Citigroup earns $3\text{ bp}\times\$100\text{M} = \$30{,}000$ per year.

> Table 7.4 and Table 7.3 are separate illustrations (the 5-year rates are 3.28% and 4.0%). Do not combine them in one calculation.

### 5.2 Hedging and Central Clearing

- Occasionally a dealer gets offsetting trades with two nonfinancial companies. Usually it must hedge with **another financial institution**, which is less profitable.
- After the 2008 crisis, **standard swaps between financial institutions** must be traded on electronic platforms and cleared through **CCPs**.

| Trade | Clearing | Margin |
|---|---|---|
| Citigroup ↔ Intel (nonfinancial) | Bilateral allowed | Possibly **no** collateral |
| Citigroup ↔ another dealer (the hedge) | **CCP** | **Initial + variation margin** |

> **Hidden cost:** the hedge needs margin funding while the client trade provides none. If rates move so that the client trade gains and the hedge loses, the dealer posts cash it cannot collect from the client. This is a funding cost (see Chapter 9).

### 5.3 Day Count Issues

Floating rates such as SOFR and U.S. LIBOR are **Actual/360**:

$$\boxed{\text{Floating payment} = \frac{L\,R\,n}{360}}$$

First payment in Table 7.1: 92 days from March 8 to June 8, 2022:
$$\$100{,}000{,}000\times 0.022\times\frac{92}{360} = \mathbf{\$562{,}222}\quad(\text{not }\$550{,}000)$$

Fixed rates are commonly **Actual/365** or **30/360**, so fixed and floating quotes are often **not directly comparable**.

**Table 7.1 with the Business Snapshot 7.1 conventions** (fixed Act/365, floating Act/360, \$):

| Date | Days | Floating | Fixed | Net | Table 7.1 net |
|---|---|---|---|---|---|
| Jun 8, 2022 | 92 | 562,222 | 756,164 | **−193,942** | −200,000 |
| Sep 8, 2022 | 92 | 664,444 | 756,164 | **−91,720** | −100,000 |
| Dec 8, 2022 | 91 | 707,778 | 747,945 | **−40,167** | −50,000 |
| Mar 8, 2023 | 90 | 775,000 | 739,726 | **+35,274** | +25,000 |
| Jun 8, 2023 | 92 | 843,333 | 756,164 | **+87,169** | +75,000 |
| Sep 8, 2023 | 92 | 868,889 | 756,164 | **+112,725** | +100,000 |
| Dec 8, 2023 | 91 | 910,000 | 747,945 | **+162,055** | +150,000 |
| Mar 8, 2024 | 91 | 960,556 | 747,945 | **+212,610** | +200,000 |
| **Total** | 731 | | | **+284,003** | +200,000 |

The conventions change the two-year total by about **\$84,000**. Put another way, 3% on Act/365 is only $3\%\times 360/365 = 2.959\%$ on Act/360.

### 5.4 Confirmations and Business Snapshot 7.1

A **confirmation** is the legal agreement for a bilateral trade. **ISDA** (International Swaps and Derivatives Association) publishes **Master Agreements** that cover *all* OTC derivative transactions between two parties, including what happens on default and any collateral requirements.

| Term | Apple–Citigroup confirmation |
|---|---|
| Trade date / Effective date / Termination date | 1-Mar-2022 / 8-Mar-2022 / 8-Mar-2024 |
| Business day convention; calendar | Following business day; U.S. |
| Fixed-rate payer, rate, day count | Apple Inc.; 3.0% p.a.; **Actual/365** |
| Floating-rate payer, rate, day count | Citigroup Inc.; 3-month SOFR; **Actual/360** |
| Notional | USD 100 million |
| Payment dates | Each 8-Mar, 8-Jun, 8-Sep, 8-Dec, from 8-Jun-2022 to 8-Mar-2024 |

**Business day conventions:**

| Convention | If the payment date is not a business day |
|---|---|
| **Following** | Pay on the next business day |
| **Modified following** | Next business day, **unless** it falls in a different month; then the immediately **preceding** business day |
| **Preceding / Modified preceding** | Defined analogously in the other direction |

*Example:* a payment due Saturday, April 30, 2022 is paid Monday, **May 2** under *following*, but Friday, **April 29** under *modified following*. (None of the eight dates in Table 7.1 falls on a weekend.)

---

## 6. Section 7.5 — The Comparative-Advantage Argument

### 6.1 The Argument (Table 7.5)

| | Fixed rate | Floating rate |
|---|---|---|
| AAACorp | 4.0% | Floating − 0.1% |
| BBBCorp | 5.2% | Floating + 0.6% |
| **Difference (BBB − AAA)** | $a = 1.2\%$ | $b = 0.7\%$ |

Both want \$10 million for five years. **AAACorp wants floating. BBBCorp wants fixed.** AAACorp is better in *both* markets, but its edge is larger in fixed. So AAACorp has a comparative advantage in **fixed** and BBBCorp in **floating**.

$$\boxed{\text{Total apparent gain} = |a - b| = 1.2\% - 0.7\% = 0.5\%}$$

As Hull's student put it: *"AAACorp pays more less in fixed-rate markets; BBBCorp pays less more in floating-rate markets."*

### 6.2 The Swaps

**Direct deal (Figure 7.7).** Each borrows where it has the advantage, then they swap.

```
           <-- 4.35% ---
  4% <-- [AAACorp]     [BBBCorp] --> Floating + 0.6%
           -- Floating ->
```

| | Outside loan | Swap | Net cost | Direct cost | Gain |
|---|---|---|---|---|---|
| AAACorp | −4.0% | +4.35% − Floating | **Floating − 0.35%** | Floating − 0.10% | **0.25%** |
| BBBCorp | −(Floating + 0.6%) | +Floating − 4.35% | **4.95%** | 5.2% | **0.25%** |

**Through a financial institution (Figure 7.8).** AAACorp receives 4.33% and BBBCorp pays 4.37%.

```
            <- 4.33% --               <- 4.37% --
 4% <- [AAACorp]       [Financial Inst.]        [BBBCorp] -> Floating + 0.6%
            - Floating ->             - Floating ->
```

| | Net rate | Gain |
|---|---|---|
| AAACorp | Floating − 0.33% | 0.23% |
| BBBCorp | 4.97% | 0.23% |
| Financial institution | Spread of 4 bp | 0.04% |
| **Total** | | **0.50%** ✔ |

#### Design Recipe for Any Such Problem

1. Compute the difference in each market: $a$ and $b$. Total gain $= |a-b|$.
2. Subtract the bank's spread, then split the rest (usually equally).
3. Target rate = **direct rate in the desired market − gain**.
4. Each company borrows in its **comparative-advantage** market. This should be the market it does *not* want. If not, no swap is motivated.
5. Set the swap legs so each company nets to its target, then check that the bank nets its spread.

### 6.3 Criticism: Why the Gain Is Largely Illusory

**Why haven't these differences been arbitraged away?** Because the two markets quote **different contracts**:

| | Fixed market | Floating market |
|---|---|---|
| Rate quoted | **Five-year** rate | **Three-month** rate, rolled |
| Can the lender change the spread? | **No**, locked for five years | **Yes**, reviewed at every reset; can refuse to renew |
| What the spread reflects | Five-year default risk | Three-month default risk |

Over three months, neither company is likely to default, so the spread difference is small (0.7%). Over five years, the default probability of a BBB company **increases faster** than that of an AAA company, so the difference is larger (1.2%). The "anomaly" is the **term structure of credit spreads**, not an inefficiency.

**What each company really gets:**

- **BBBCorp:** pays 4.97% *only if* it can keep borrowing at floating + 0.6%. If its spread widens to 1.6%, its cost becomes **5.97%**. Spreads are *expected* to rise over the swap's life, so the expected cost is **greater than 4.97%**.
- **AAACorp:** does lock in floating − 0.33% for five years, but unless collateral is posted it bears the **default risk of the financial institution**.

$$\text{BBBCorp's all-in cost} = \underbrace{4.37\%}_{\text{swap rate (locked)}} + \underbrace{\text{credit spread at each rollover}}_{\text{not locked}}$$

> **Hull's footnote 5:** if the floating-rate loan's spread is **guaranteed in advance** regardless of credit rating changes, there is in practice little or no comparative advantage.

---

## 7. Section 7.6 — Valuation of Interest Rate Swaps

### 7.1 The Principle

Each exchange is an **FRA**. Section 4.9 showed that an FRA can be valued by assuming that forward rates are realized. A swap is a portfolio of FRAs, so the same is true of a swap.

> **Three-step procedure**
> 1. Calculate **forward rates** for each unknown floating rate.
> 2. Calculate swap cash flows **assuming floating rates equal forward rates**.
> 3. **Discount** the net cash flows at the **risk-free rate**.

$$\boxed{V_{\text{pay fixed}} = \sum_{i=1}^{n} L\,\delta_i\,(F_i - s_K)\,P(0,t_i)} \qquad V_{\text{receive fixed}} = -V_{\text{pay fixed}}$$

where $L$ = notional, $\delta_i$ = accrual fraction, $F_i$ = forward rate for period $i$, $s_K$ = contract fixed rate.

### 7.2 Where Do the Forward Rates Come From?

| | OIS | LIBOR swap |
|---|---|---|
| Forward rates | From the **OIS zero curve** itself | Eurodollar futures (convexity-adjusted) and LIBOR **swap rates** |
| First floating payment | **Blend** of observed overnight rates and the zero rate for the rest of the period | **Already known** (set at the last reset) |
| Discounting | OIS | **OIS** |

**First-period blend.** If fraction $w$ of the period has elapsed at observed continuously compounded rate $R_{\text{obs}}$, and the zero rate for the remainder is $R_{\text{rem}}$:
$$\boxed{R_1 = w\,R_{\text{obs}} + (1-w)\,R_{\text{rem}}}$$
This average is exact for continuously compounded rates, because growth factors multiply and exponents add.

### 7.3 Example 7.1 Worked Out

**Data:** notional \$100M; **pay 3% semiannually, receive six-month SOFR**; remaining life 1.2 years; exchanges at 0.2, 0.7, 1.2 years. Risk-free rates (cont.): 2.8%, 3.2%, 3.4%. Observed rate for the last 0.3 years: 2.3%.

**Step 1: floating rates (continuous):**

- 0.2 years: $0.6\times 2.3\% + 0.4\times 2.8\% = \mathbf{2.50\%}$
- 0.7 years: $\dfrac{3.2\%\times 0.7 - 2.8\%\times 0.2}{0.5} = \mathbf{3.36\%}$
- 1.2 years: $\dfrac{3.4\%\times 1.2 - 3.2\%\times 0.7}{0.5} = \mathbf{3.68\%}$

**Convert to semiannual** with $R_2 = 2(e^{R_c/2} - 1)$: **2.516%, 3.388%, 3.714%**.

**Steps 2 and 3 (\$ millions):**

| Time | Fixed | Floating | Net | Discount factor | PV |
|---|---|---|---|---|---|
| 0.2 | −1.500 | +1.258 | −0.242 | 0.9944 | −0.241 |
| 0.7 | −1.500 | +1.694 | +0.194 | 0.9778 | +0.190 |
| 1.2 | −1.500 | +1.857 | +0.357 | 0.9600 | +0.343 |
| **Total** | | | | | **+0.292** |

### 7.4 Cross-Check with the Bond Method

Right after the payment at 0.2 years, the floating-rate bond is worth **par**. So its value today is the next floating payment plus par, discounted for 0.2 years:

$$B_{\text{fl}} = (100 + 1.258)\,e^{-0.028\times 0.2} = 100.6924$$
$$B_{\text{fix}} = 1.5e^{-0.028(0.2)} + 1.5e^{-0.032(0.7)} + 101.5e^{-0.034(1.2)} = 100.4005$$
$$V = B_{\text{fl}} - B_{\text{fix}} = \mathbf{0.2918}\ ✔$$

> **Exam shortcut:** for an **OIS** (or whenever one curve both projects and discounts) the bond method needs **no forward rates beyond the first payment**. For a **LIBOR swap with OIS discounting** it fails, because the LIBOR floating leg is *not* worth par when discounted at OIS (§15.3).

---

## 8. Section 7.7 — How the Value Changes Through Time

### 8.1 Zero in Total, Not Exchange by Exchange

The fixed rate makes the **sum** of the exchanges worth zero at inception. In an upward-sloping term structure, forward rates rise with maturity, so a fixed rate that is right *on average* is too high early and too low late.

```
 Figure 7.9(a)                            Figure 7.9(b)
 value                                    value
   |#                                       |                   #
   |# #                                     |               # # #
   |# # #                                   |             # # # #
   +------------------- maturity            +------------------- maturity
   |        # # # #                         |# # #
   |          # # #                         |# #
   |              #                         |#
 early +, later -                         early -, later +
```

| Term structure | **Receive fixed** | **Pay fixed** |
|---|---|---|
| **Upward sloping** | Pattern (a): early +, late − | Pattern (b): early −, late + |
| **Downward sloping** | Pattern (b) | Pattern (a) |

**What happens next?**
- **Pattern (a):** the positive exchanges happen first. What is left is negative, so the swap's value is **expected to become negative**.
- **Pattern (b):** the swap's value is **expected to become positive**.

"Expected" means on average. An unexpected fall in rates could keep a receive-fixed swap positive for its entire life (Hull's footnote 6).

### 8.2 A Numerical Figure 7.9

*Illustrative:* a five-year semiannual swap priced off the **Table 7.3 curve**. The par fixed rate is **4.0206%**. Values are per \$100 notional.

| Exchange (yrs) | Forward rate (%) | PV to **fixed receiver** | Value to **fixed payer** just after this exchange, if forwards are realized |
|---|---|---|---|
| 0.5 | 2.2000 | +0.900 | +0.910 |
| 1.0 | 2.7695 | +0.610 | +1.548 |
| 1.5 | 3.2912 | +0.350 | +1.939 |
| 2.0 | 3.8307 | +0.089 | +2.071 |
| 2.5 | 3.9043 | +0.054 | **+2.169** |
| 3.0 | 4.2583 | −0.108 | +2.097 |
| 3.5 | 4.6129 | −0.262 | +1.849 |
| 4.0 | 4.9681 | −0.409 | +1.421 |
| 4.5 | 5.3240 | −0.548 | +0.807 |
| 5.0 | 5.6804 | −0.678 | 0 |
| **Sum** | | **0.000** | |

The fixed payer makes net payments for 2.5 years and is then owed value. At the peak, \$2.17 per \$100 depends on the counterparty's survival. This column is the link to **credit risk** (§12 and §15.5).

---

## 9. Section 7.8 — Fixed-for-Fixed Currency Swaps

### 9.1 Structure

A **fixed-for-fixed currency swap** exchanges principal and fixed interest in one currency for principal and fixed interest in another.

| | Interest rate swap | Currency swap |
|---|---|---|
| Number of principals | One (notional) | **Two**, one per currency |
| Principal exchanged? | **No** | **Yes**, at the beginning **and** the end |
| Netting of interest | Yes | Usually not (different currencies) |
| Main risk | Interest rates | **Exchange rate** + two interest rates |

Principals are chosen to be roughly equal at the initial exchange rate. By maturity their values may be very different, which is where most of the risk lies.

> **Direction rule:** the **initial** principal flows are **opposite** to the interest flows. The **final** principal flows are in the **same direction** as the interest flows. If you pay dollar interest, you are effectively a dollar borrower: you *receive* dollars first, then pay interest, then *repay* dollars.

### 9.2 Illustration: British Petroleum–Barclays (Figure 7.10, Table 7.6)

Five-year swap starting February 1, 2022. BP **pays 3% in USD** on \$15M and **receives 4% in GBP** on £10M.

| Date | Dollar cash flow (\$M) | Sterling cash flow (£M) |
|---|---|---|
| February 1, 2022 | **+15.00** | **−10.00** |
| February 1, 2023 | −0.45 | +0.40 |
| February 1, 2024 | −0.45 | +0.40 |
| February 1, 2025 | −0.45 | +0.40 |
| February 1, 2026 | −0.45 | +0.40 |
| February 1, 2027 | **−15.45** | **+10.40** |

### 9.3 Transforming Liabilities and Assets

- **Liability:** BP borrows £10M at 4%. The swap turns it into a **\$15M loan at 3%**.
- **Asset:** BP can invest \$15M at 3% in USD but expects sterling to strengthen. The swap turns the investment into **£10M yielding 4%**.

### 9.4 Comparative Advantage in Currency Swaps (Table 7.7)

| | USD | AUD |
|---|---|---|
| General Electric | 5.0% | 7.6% |
| Qantas Airways | 7.0% | 8.0% |
| **Difference** | **2.0%** | **0.4%** |

*(Rates are adjusted for the differential impact of taxes.)*

GE wants AUD 20M. Qantas wants USD 15M. The spot rate is 0.7500 USD per AUD, so the amounts match. GE has the advantage in USD and Qantas in AUD, each the opposite of what it wants. **Total gain $= 2.0 - 0.4 = 1.6\%$ per annum.**

> **Why is comparative advantage more believable here?** Both columns are five-year fixed rates, so the "different contract" criticism of §6.3 does not apply. Genuine sources exist, notably **tax**: USD borrowing may lower GE's worldwide tax, with the reverse for Qantas.

**Figure 7.11: the bank bears the FX risk**

```
          USD 5.0% <--            USD 6.3% <--
USD 5% <- [GE]         [Fin. Inst.]           [Qantas] -> AUD 8%
          --> AUD 6.9%            --> AUD 8.0%
```

| Party | USD | AUD | Result | Gain |
|---|---|---|---|---|
| GE | −5.0 + 5.0 = 0 | −6.9 | Pays AUD **6.9%** | 7.6 − 6.9 = **0.7%** |
| Qantas | −6.3 | −8.0 + 8.0 = 0 | Pays USD **6.3%** | 7.0 − 6.3 = **0.7%** |
| Financial institution | 6.3 − 5.0 = **+1.3%** | 6.9 − 8.0 = **−1.1%** | Net about 0.2% | **0.2%** |
| **Total** | | | | **1.6%** ✔ |

The bank gains **USD 195,000** per year (1.3% of 15M) and loses **AUD 220,000** per year (1.1% of 20M). It removes the FX risk by **buying AUD 220,000 forward** for each year.

**Alternatives that shift the FX risk:**

| Figure | Bank's position | Who bears FX risk |
|---|---|---|
| 7.12 | Earns 0.2% in USD only (pays GE 5.0%, gets 5.2% from Qantas; AUD 6.9% passes through) | **Qantas:** pays 5.2% USD and 1.1% AUD |
| 7.13 | Earns 0.2% in USD only (pays GE 6.1%, gets 6.3% from Qantas; AUD 8.0% passes through) | **GE:** receives 1.1% USD and pays 8.0% AUD |

These are unlikely in practice. The bank is in the best position to hedge, so it should bear the risk.

---

## 10. Section 7.9 — Valuation of Fixed-for-Fixed Currency Swaps

### 10.1 Method 1: Portfolio of FX Forwards

Each exchange is an FX forward, and forwards can be valued by assuming **forward exchange rates are realized**:

$$F_i = S_0\,e^{(r - r_f)t_i}, \qquad V = \sum_i\left(C^{f}_i F_i - C^{d}_i\right)e^{-r t_i} \quad(\text{receive foreign, pay domestic})$$

#### Example 7.2 Worked Out

**Data:** flat rates (cont.): Japan 1.5%, U.S. 2.5%. The institution **receives 3% in yen** on ¥1,200M and **pays 4% in dollars** on \$10M, annually, three years left. Spot: ¥110 per \$, so $S_0 = 1/110 = 0.009091$ dollars per yen.

| Year | \$ flow (M) | ¥ flow (M) | Forward (\$/¥) | \$ value of ¥ | Net (\$M) | PV (\$M) |
|---|---|---|---|---|---|---|
| 1 | −0.4 | +36 | 0.009182 | 0.3306 | −0.0694 | −0.0677 |
| 2 | −0.4 | +36 | 0.009275 | 0.3339 | −0.0661 | −0.0629 |
| 3 | −10.4 | +1,236 | 0.009368 | 11.5786 | +1.1786 | +1.0934 |
| **Total** | | | | | | **+0.9629** |

First forward: $0.009091\,e^{(0.025-0.015)\times 1} = 0.009182$.

### 10.2 Method 2: Difference Between Two Bonds

$$\boxed{V_{\text{swap}} = B_D - S_0B_F}\ \text{(receive dollars)} \qquad \boxed{V_{\text{swap}} = S_0B_F - B_D}\ \text{(pay dollars)}$$

$B_F$ is measured in the **foreign** currency, and $S_0$ is **dollars per unit of foreign currency**.

#### Example 7.3 Worked Out (same swap)

| Year | \$ bond | PV (\$M) | ¥ bond | PV (¥M) |
|---|---|---|---|---|
| 1 | 0.4 | 0.3901 | 36 | 35.46 |
| 2 | 0.4 | 0.3805 | 36 | 34.94 |
| 3 | 10.4 | 9.6485 | 1,236 | 1,181.61 |
| **Total** | | **10.4191** | | **1,252.01** |

$$V = \frac{1{,}252.01}{110} - 10.4191 = \mathbf{\$0.9629\text{ million}}\ ✔$$

**Why the methods must agree:** $F_i e^{-r t_i} = S_0e^{(r-r_f)t_i}e^{-rt_i} = S_0e^{-r_f t_i}$. Converting at the forward and discounting at the domestic rate is *identical* to discounting at the foreign rate and converting at spot.

> **Quote trap:** here the spot is quoted as yen per dollar, so you **divide** by 110. Always check the direction of the quote first.

### 10.3 Which Forwards in a Currency Swap Have Positive Value?

| | Early interest exchanges | Final exchange (incl. principal) | Value during most of life |
|---|---|---|---|
| **Payer of the high-interest-rate currency** | Negative | **Positive** | Tends to be **positive** |
| **Payer of the low-interest-rate currency** | Positive | **Negative** | Tends to be **negative** |

**Why:** the payer of the high-rate currency pays more interest than it receives. But the high-rate currency trades at a **forward discount**, so the principal it finally pays back is expected (at forward rates) to be worth less than the principal it gets back.

*Illustrative check:* a new three-year **at-market** swap using Example 7.2's rates: pay 2.5315% on \$10M, receive 1.5113% on ¥1,100M.

| Exchange | Year 1 | Year 2 | Year 3 (interest) | Year 3 (principal) | Total |
|---|---|---|---|---|---|
| PV (\$M) | −0.0980 | −0.0941 | −0.0904 | **+0.2825** | **0.0000** |

> **Credit implication:** the payer of the **high-interest** currency tends to be owed money late in the swap's life, so it bears more counterparty risk. The large final principal exchange makes currency swap exposures much bigger than interest rate swap exposures for the same principal.

---

## 11. Section 7.10 — Other Currency Swaps

### 11.1 Building Blocks

$$\text{Fixed-for-floating currency swap} = \text{Fixed-for-fixed currency swap} + \textbf{one}\text{ interest rate swap}$$
$$\text{Floating-for-floating currency swap} = \text{Fixed-for-fixed currency swap} + \textbf{two}\text{ interest rate swaps}$$

**Hull's example 1 (fixed-for-floating):** pay floating on £7M, receive 3% on \$10M, semiannual, 10 years. It equals:
- (a) receive 3% on \$10M, pay 4% on £7M (fixed-for-fixed), plus
- (b) receive 4%, pay floating on £7M (sterling interest rate swap).

The 4% cancels, so the choice of 4% is arbitrary.

**Hull's example 2 (floating-for-floating):** pay floating on £7M, receive floating on \$10M. It equals (a) + (b) plus:
- (c) pay 3%, receive floating on \$10M (dollar interest rate swap).

### 11.2 Valuation

For each currency: assume **forward interest rates** are realized, discount at **that currency's** risk-free rate, convert at **spot**, and subtract. Principal exchanges are included.

*Illustrative valuation of example 1* on a payment date with 10 years left: USD flat at 3.5%, GBP flat at 4% (both continuous), spot \$1.30 per £.
- Dollar leg: $\sum_{i=1}^{20}0.15\,e^{-0.0175i} + 10\,e^{-0.35} = \$9.5560$M.
- Sterling floating leg: a risk-free floating bond just after a reset is worth **par**, £7M = \$9.10M.
- Value (receive USD fixed, pay GBP floating) $= 9.5560 - 9.1000 = \mathbf{+\$0.4560}$M.

On the same date the **floating-for-floating** swap would be worth simply $10 - 7(1.30) = +\$0.90$M. Both legs are at par, so its value is almost pure **FX exposure**.

> **Market note:** in practice a floating-for-floating swap carries a **cross-currency basis spread** on one leg (§15.4).

---

## 12. Section 7.11 — Credit Risk

### 12.1 When Does a Default Cause a Loss?

With CCP clearing there is very little credit risk. With **bilateral** clearing, all derivatives with the counterparty are netted, and the loss arises only if the net value to you is positive and exceeds the collateral held:

$$\boxed{\text{Exposure} = \max(V_{\text{net}} - C,\ 0)} \qquad \text{Loss} = \text{Exposure}\times(1 - \text{Recovery rate})$$

Here $V_{\text{net}}$ is the net value of all outstanding transactions to you and $C$ the collateral the counterparty has posted.

| Net value to you | Counterparty defaults | Result |
|---|---|---|
| Positive, uncollateralized | Claim against a defaulted company | **Loss** |
| Negative | You still owe the value | No gain, no loss |

This asymmetry makes credit exposure look like an **option** on the swap's value.

### 12.2 Credit Risk vs. Market Risk

| | **Market risk** | **Credit risk** |
|---|---|---|
| Source | Interest rates, FX, equity prices move against you | The counterparty defaults |
| Needs | Adverse market move | Default **and** positive value to you |
| Hedging | Relatively easy: offsetting contracts | Less easy: collateral, netting, CDS |

> **Why market hedging does not remove credit risk:** a dealer with two offsetting swaps has zero market risk. If one counterparty defaults while its swap has positive value, the dealer must still honour the other swap. The hedge becomes a naked losing position.

### 12.3 Business Snapshot 7.2 — Hammersmith and Fulham: Legal Risk

- **1987–1989:** this London borough entered into about **600** swaps and related instruments with total notional of about **£6 billion**, apparently to speculate. The two employees responsible had only a sketchy understanding of the risks.
- **By 1989:** movements in sterling rates had produced losses of **several hundred million pounds**, matched by gains to the banks, which had hedged with offsetting swaps.
- **The twist:** this was not a default. The council's *auditor* asked for the trades to be declared **void** because the council lacked authority to enter into them. The case went to the **House of Lords**, which agreed.
- **Result:** the banks' contracts disappeared while their hedges remained.

**Lesson:** banks trading swaps face **market, credit, and legal risk**. Check the counterparty's legal capacity (*ultra vires* risk) before trading.

---

## 13. Section 7.12 — Credit Default Swaps

A **CDS** is like insurance against default by a **reference entity** (a company or country).

```
  +--------------------+  -- CDS spread (until maturity or default) -->  +-------------------+
  | Protection buyer   |                                                 | Protection seller |
  +--------------------+  <-- if default: notional x (1 - recovery) ---  +-------------------+
```

**Hull's example:** notional \$100M, five-year spread **120 bp**.
- Premium: $0.0120\times\$100\text{M} = \mathbf{\$1.2\text{ million per year}}$.
- **No default:** the buyer receives nothing in return.
- **Default**, with bonds worth 40 cents per dollar: payoff $= (1 - 0.40)\times\$100\text{M} = \mathbf{\$60\text{ million}}$.

A buyer who owns \$100M of the entity's bonds is brought back to \$100M: $40 + 60 = 100$.

**Back-of-envelope link to default probability** (from later chapters):
$$\text{Average hazard rate} \approx \frac{\text{CDS spread}}{1 - R} = \frac{1.20\%}{0.60} = 2\%\text{ per year}$$

**Differences from insurance:** the buyer need not own the bonds, and the contract is marked to market and tradeable. Chapter 25 gives the full treatment.

---

## 14. Section 7.13 — Other Types of Swaps

| Type | What is different | Why it is used |
|---|---|---|
| **Different payment frequencies** | e.g. 3-month floating vs. 6-month fixed | Match each side's cash flows |
| **Basis swap** (floating-for-floating) | e.g. 3-month CP rate − 10 bp vs. overnight reference rate | Hedge assets and liabilities tied to *different* floating rates |
| **Amortizing swap** | Principal **falls** on a set schedule | Match an amortizing loan |
| **Step-up swap** | Principal **rises** on a set schedule | Match loan drawdowns |
| **Forward (deferred) swap** | Interest exchanges start at a future date | Lock in today's rate for future borrowing |
| **Unequal principals** | Fixed and floating legs use different principals | Tailored exposure |
| **Compounding swap** | Interest compounds to the end; **one** payment date | Avoid interim cash flows |
| **Accrual swap** | Interest on one side accrues only while the reference rate is in a range | Range view on rates |
| **Diff swap (quanto)** | A rate observed in one currency is applied to principal in **another** currency | Rate view without FX exposure |
| **Equity swap** | Total return (dividends + capital gains) on an index vs. fixed or floating | Convert bond returns to equity returns, or the reverse |
| **Extendable swap** | One party can **extend** the life | Embedded option |
| **Puttable swap** | One party can **terminate** early | Embedded option |
| **Swaption** | Option to **enter** a swap at a preset fixed rate | Insurance on future borrowing cost |
| **Commodity swap** | Series of commodity forwards at **one** delivery price | Fix fuel, metal or power costs |
| **Volatility swap** | Preagreed volatility vs. **realized** volatility × notional | Trade volatility directly |

**The P&G–Bankers Trust "5/30" swap** had payments depending in a complex way on the 30-day CP rate, a 30-year Treasury bond price, and a 5-year Treasury yield. Chapter 34 covers it.

> **Can you value it by assuming forwards are realized?** Yes for basis, amortizing, step-up, forward and (most) compounding swaps. **No** for accrual swaps, diff swaps, and anything with an embedded option. Those need a volatility or correlation input, such as the convexity, timing and quanto adjustments in later chapters.

---

## 15. Advanced Quantitative & Practitioner Extensions

### 15.1 The Par Swap Rate: Three Equivalent Forms

**Result 1: telescoping floating leg.** With a single curve, the forward rate for $[t_{i-1}, t_i]$ satisfies $1 + \delta_iF_i = P(0,t_{i-1})/P(0,t_i)$. Then
$$\sum_{i=1}^{n}\delta_iF_iP(0,t_i) = \sum_{i=1}^{n}\left[P(0,t_{i-1}) - P(0,t_i)\right] = 1 - P(0,t_n).$$
This is the "floating bond is worth par" argument in algebra. It holds for LIBOR-style rates set in advance and for overnight rates compounded in arrears.

**Result 2: par rate as a ratio.** Setting fixed leg = floating leg, with annuity $A = \sum\delta_iP(0,t_i)$:
$$\boxed{s = \frac{1 - P(0,t_n)}{A}}$$

**Result 3: par rate as a weighted average of forwards.**
$$\boxed{s = \sum_{i=1}^{n}w_iF_i, \qquad w_i = \frac{\delta_iP(0,t_i)}{\sum_j\delta_jP(0,t_j)}}$$
This makes §8 precise. The swap rate is a discount-weighted average of forwards, so with a rising forward curve the early forwards lie below $s$ and the late ones above it.

**Result 4: value of any existing swap.** Replace the remaining forwards with the current par rate $s_t$:
$$\boxed{V_{\text{receive fixed}} = L\,(s_K - s_t)\,A_t}$$
The value is the **rate difference × annuity**. Questions 7.17 and 7.23 are one-line applications.

### 15.2 Swap Risk: DV01, Duration and Convexity

A receive-fixed swap is **long a fixed-rate bond, short a floating-rate bond**, so
$$\text{Swap duration (per notional)} \approx D_{\text{fix}} - D_{\text{fl}}.$$

| Floating leg | $D_{\text{fl}}$ just after a reset |
|---|---|
| Overnight compounded in arrears (OIS) | ≈ **0** (nothing is fixed yet) |
| LIBOR-style, set in advance | ≈ **time to the next payment** (e.g. 0.5) |

*Illustrative:* the five-year semiannual swap of §8.2 (OIS floating leg), \$100M, zero curve shifted in parallel:

| Shift | Value to **fixed receiver** |
|---|---|
| −100 bp | **+\$4,684,830** |
| −1 bp | +\$45,736 |
| +1 bp | −\$45,714 |
| +100 bp | **−\$4,463,799** |

- DV01 ≈ **\$45,725**, which matches $\$100\text{M}\times 4.5725\times 0.0001$, where 4.5725 is the duration of the fixed leg. ✔
- Gains exceed losses: the fixed receiver has **positive convexity** and the fixed payer negative convexity.
- **Desk approximation:** DV01 ≈ $L\times A\times 0.0001 = \$45{,}494$.

**Hedging a balance sheet.** *Illustrative:* a bank has \$500M of fixed-rate loans (duration 4.5) funded by \$450M of deposits (duration 0.5).
$$\text{Dollar duration gap} = 500(4.5) - 450(0.5) = 2{,}025\ (\$\text{M-years})$$
**Pay fixed** on $2{,}025/4.5725 = \mathbf{\$443\text{M}}$ of the five-year OIS. With a LIBOR-style floating leg ($D_{\text{fl}} = 0.5$) the answer would be $2{,}025/4.0725 = \$497$M. This is Question 7.15 in numbers. It protects against small **parallel** shifts only (see Chapter 6 §5.4 and §7.4).

### 15.3 Multi-Curve Valuation: LIBOR Forwards, OIS Discounting

Before 2008, one LIBOR curve did both jobs. Afterwards LIBOR contained a visible credit spread, so two curves were needed:

$$V_{\text{pay fixed}} = L\sum_i\delta_i\left(F_i^{\text{LIBOR}} - s_K\right)P^{\text{OIS}}(0,t_i)$$

```mermaid
flowchart LR
    A["OIS quotes"] --> B["OIS discount curve"]
    C["LIBOR deposits, futures,<br/>LIBOR swap rates"] --> D["LIBOR forward curve"]
    B --> D
    B --> E["Swap value"]
    D --> E
```

**The order matters:** build the OIS curve first, then solve for the LIBOR forwards that make quoted LIBOR swaps worth zero **under OIS discounting**.

**Comparison using Question 7.20's data:**

| | OIS discounting (correct) | Single LIBOR curve (old) |
|---|---|---|
| 2- to 3-year LIBOR forward | **3.4126%** | 3.4134% |
| Value of receiving 4% on \$100M | **\$2.273M** | \$2.257M |

**Insight:** the discounting choice barely changes the *forwards* for an at-market swap, because the net cash flows are small. It matters for **off-market** swaps, where the annuity is applied to a large rate difference.

**Why OIS?** Fully collateralized trades pay the overnight rate on cash collateral, so that is the correct funding rate for the trade. In the post-LIBOR USD market the issue largely disappears: SOFR both projects and discounts. It remains in EUR, where EURIBOR swaps are discounted at €STR.

### 15.4 Cross-Currency Basis: When Covered Interest Parity Fails

Example 7.2 uses $F = S_0e^{(r - r_f)T}$. Since 2008, observed FX forwards have deviated persistently from this. Cross-currency basis swaps quote the deviation as a spread $b$ on the non-USD leg:
$$\text{USD overnight rate} \quad\longleftrightarrow\quad \text{foreign overnight rate} + b$$

A **negative** $b$ means that institutions holding yen or euros pay a premium to obtain dollars through FX swaps. The consistent procedure is to discount foreign cash flows at the **FX-implied** rate, approximately $r_f + b$:
$$F_T \approx S_0\,e^{(r - r_f - b)T}$$

*Illustrative:* revalue Example 7.2 with a yen basis of −30 bp, so the yen discount rate is 1.2% instead of 1.5%.

| | No basis | Basis −30 bp |
|---|---|---|
| $B_F$ (¥M) | 1,252.01 | 1,263.01 |
| Swap value (\$M) | 0.9629 | **1.0628** |

A 30 bp basis changes the value by about **\$0.10M**, or roughly 10% of it. Ignoring the basis is a real pricing error for long-dated currency swaps.

### 15.5 Credit Exposure and CVA: Quantifying Sections 7.7 and 7.11

**Exposure at time $t$ is an option.** Ignoring collateral, the exposure of the fixed payer is $\max(V_t, 0)$. By Result 4, this is the payoff of a **payer swaption** on the remaining swap:
$$E(t) = L\,A_t\,\max(s_t - s_K, 0).$$

**Credit valuation adjustment** (assuming default is independent of exposure):
$$\boxed{\text{CVA} \approx (1 - R)\sum_{k}q_k\,\text{PV}\!\left[E(t_k)\right]}$$
with $q_k$ the probability of default in period $k$ and $R$ the recovery rate.

**Two forces shape the exposure profile:**
1. **Diffusion:** rates become more uncertain with time, like $\sqrt t$, so exposure rises.
2. **Amortization:** fewer payments remain, so exposure falls to zero.

Together they give a hump. The **curve slope** of §8 shifts the hump up for one party and down for the other.

*Illustrative:* the §8.2 swap with normal swap-rate volatility of 80 bp per year. PV of expected exposure per \$100 notional, from the normal (Bachelier) swaption formula:

| Time (yrs) | Fixed **payer** | Fixed **receiver** |
|---|---|---|
| 0.5 | 1.43 | 0.53 |
| 1.0 | 2.05 | 0.54 |
| 2.0 | **2.40** | 0.45 |
| 3.0 | 2.18 | 0.28 |
| 4.0 | 1.35 | 0.13 |
| 4.5 | 0.74 | 0.06 |

With a 2% hazard rate and 40% recovery, on \$100M:

| | CVA | Running spread equivalent |
|---|---|---|
| Fixed payer | **≈ \$95,300** | ≈ 2.1 bp |
| Fixed receiver | **≈ \$17,600** | ≈ 0.4 bp |

**Both swaps are at market, yet the fixed payer bears more than five times the credit cost** because the curve slopes upward. This quantifies Question 7.7.

**Wrong-way and right-way risk.** The formula above assumes default is independent of rates.

| Situation | Correlation | Effect |
|---|---|---|
| Dealer receives fixed; client (pays fixed) defaults when rates are **high** | Exposure is **low** when default is likely | **Right-way** (Question 7.13) |
| Dealer pays fixed; client (receives fixed) defaults when rates are **high** | Exposure is **high** when default is likely | **Wrong-way** |

### 15.6 What Happened to LIBOR Swaps

Hull's text was written before the transition finished. The outcome:

- Most LIBOR settings ended on **December 31, 2021**. The main **USD LIBOR** panel settings continued until **June 30, 2023**.
- The ISDA fallback for derivatives is **SOFR compounded in arrears + a fixed spread**. The spread is the **five-year median** difference between LIBOR and compounded SOFR, fixed in March 2021. This is Hull's "SOFR plus $x$".

| USD LIBOR tenor | Fixed spread $x$ |
|---|---|
| 1 month | 11.448 bp |
| 3 months | **26.161 bp** |
| 6 months | 42.826 bp |

- The spread rises with tenor, consistent with LIBOR containing a **term credit and liquidity premium**.
- Cleared USD LIBOR swaps were converted by the CCPs to SOFR swaps in 2023.

> **For exam answers,** treat LIBOR swaps as Hull does: the next payment is known, later LIBOR rates are projected with LIBOR forwards, and cash flows are discounted at OIS.

---

## 16. Complete Worked Solutions to All Practice Questions (7.1–7.23)

> All values were computed in Python with unrounded intermediate figures.

### Question 7.1
**Companies A and B are offered the following on a \$20M five-year loan. A requires floating; B requires fixed. Design a swap that nets a bank 0.1% per annum and is equally attractive to both.**

| | Fixed | Floating |
|---|---|---|
| A | 5.0% | SOFR + 0.1% |
| B | 6.4% | SOFR + 0.6% |
| Difference | 1.4% | 0.5% |

- Total gain $= 1.4 - 0.5 = 0.9\%$. After the bank's 0.1%, **0.4% each**.
- Targets: A pays $(\text{SOFR} + 0.1\%) - 0.4\% = \textbf{SOFR} - \textbf{0.3\%}$. B pays $6.4\% - 0.4\% = \textbf{6.0\%}$.

```
           <- 5.3% --          <- 5.4% --
 5% <- [A]             [Bank]             [B] -> SOFR + 0.6%
           -- SOFR ->          -- SOFR ->
```

**Check:** A: $-5.0 + 5.3 - \text{SOFR} = -(\text{SOFR} - 0.3)$ ✔. B: $-(\text{SOFR} + 0.6) + \text{SOFR} - 5.4 = -6.0$ ✔. Bank: $5.4 - 5.3 = 0.1\%$ ✔ (\$20,000 per year).

---

### Question 7.2
**A \$100M swap has 10 months left. Six-month LIBOR is exchanged for 4% (semiannual). LIBOR forwards are 3% (s.a.). Six-month LIBOR was 2.4% two months ago. OIS is 2.7% (continuous). Value to the floating payer? To the fixed payer?**

Exchanges occur in **4 months** and **10 months**. The first floating rate was set two months ago at 2.4%.

| Time | Fixed received | Floating paid | Net to floating payer | Discount factor | PV (\$M) |
|---|---|---|---|---|---|
| 4 months | 2.0 | 1.2 | +0.8 | $e^{-0.027\times 4/12}$ = 0.99104 | 0.7928 |
| 10 months | 2.0 | 1.5 | +0.5 | $e^{-0.027\times 10/12}$ = 0.97775 | 0.4889 |
| **Total** | | | | | **1.2817** |

- Value to the party **paying floating: +\$1.282 million**.
- Value to the party **paying fixed: −\$1.282 million**.

---

### Question 7.3
**X wants USD fixed; Y wants yen fixed. Design a swap netting a bank 50 bp, equally attractive to both, with all FX risk borne by the bank.**

| | Yen | Dollars |
|---|---|---|
| X | 5.0% | 9.6% |
| Y | 6.5% | 10.0% |
| Difference | 1.5% | 0.4% |

- X has the comparative advantage in **yen**, Y in **dollars**. Each wants the other currency.
- Total gain $= 1.5 - 0.4 = 1.1\%$. After 0.5% for the bank, **0.3% each**.
- Targets: X pays $9.6 - 0.3 = \textbf{9.3\% USD}$. Y pays $6.5 - 0.3 = \textbf{6.2\% yen}$.

```
              <- Yen 5.0% --            <- Yen 6.2% --
 Yen 5% <- [X]              [Bank]                   [Y] -> USD 10%
              -- USD 9.3% ->            -- USD 10% ->
```

**Check on the bank:** yen $+6.2 - 5.0 = +1.2\%$; dollars $+9.3 - 10.0 = -0.7\%$; net **+0.5%** ✔. X and Y have no FX risk. The bank can hedge by buying dollars forward against yen. Principals flow in the opposite direction to the arrows at the start and with the arrows at the end.

---

### Question 7.4
**A currency swap has 15 months left: 10% on £20M is exchanged for 6% on \$30M annually. Flat rates (annual comp.): UK 7%, U.S. 4%. Spot 1.5500. Value to each party?**

Payments occur in **3 months** and **15 months**.

**Bond method:**
$$B_F = \frac{2}{1.07^{0.25}} + \frac{22}{1.07^{1.25}} = 1.9665 + 20.2159 = £22.1823\text{M}$$
$$B_D = \frac{1.8}{1.04^{0.25}} + \frac{31.8}{1.04^{1.25}} = 1.7824 + 30.2786 = \$32.0610\text{M}$$

Value to the party **paying sterling** (receiving dollars):
$$V = 32.0610 - 1.5500\times 22.1823 = \mathbf{-\$2.322\text{ million}}$$

Value to the party **paying dollars: +\$2.322 million**.

**Forward check:**

| Time | Forward (\$/£) | Net \$ to sterling payer | PV |
|---|---|---|---|
| 0.25 | 1.5390 | $1.8 - 3.0780 = -1.2780$ | −1.2656 |
| 1.25 | 1.4959 | $31.8 - 32.9091 = -1.1091$ | −1.0561 |
| **Total** | | | **−2.3216** ✔ |

---

### Question 7.5
**Explain the difference between the credit risk and the market risk in a swap.**

- **Credit risk** is the possibility of loss because the **counterparty defaults** when the swap (net of collateral and other trades) has positive value to you.
- **Market risk** is the possibility that **interest rates, exchange rates or other market variables** move so that the swap's value becomes negative.

Market risk can be hedged relatively easily with offsetting contracts. Credit risk is harder to hedge. They interact: market moves determine the *size* of the credit exposure.

---

### Question 7.6
**A treasurer says a five-year loan was obtained at a fixed 5.2% by borrowing at six-month floating + 150 bp and swapping floating for 3.7%. What has been overlooked?**

The arithmetic is $1.5\% + 3.7\% = 5.2\%$. But only the **3.7%** is locked in for five years.

1. **Rollover (spread) risk:** the 150 bp spread can be changed at each reset. If the company's credit quality falls and the spread becomes 250 bp, the cost becomes 6.2%. Lenders may even refuse to roll over the loan.
2. **Expected cost exceeds 5.2%:** credit spreads are expected to rise on average over five years, so the comparison with a true five-year fixed loan is misleading.
3. **Counterparty risk:** if the swap counterparty defaults when rates have risen, the protection is lost.

The "comparative advantage" mostly reflects the lender's option to reprice (§6.3). The claim is valid only if the 150 bp spread is **guaranteed** for five years.

---

### Question 7.7
**A bank pays 3% fixed and receives floating, bilaterally cleared, with no collateral and no other trades. What credit risk does it face? Is the risk greater when the yield curve slopes upward or downward?**

The bank loses if the counterparty defaults when the swap's value **to the bank is positive**. That happens when rates have risen relative to the 3% fixed rate.

**The risk is greater with an upward-sloping curve.** Forward rates then rise with maturity, so for the fixed payer the early exchanges have negative value and the later ones positive value (Figure 7.9b). After the early net payments are made, the swap is expected to have **positive** value to the bank, so it has a claim on the counterparty for most of the swap's life. With a downward-sloping curve the reverse is true, and the expected exposure is smaller.

For a numerical version see §15.5: about \$95,300 of CVA for the payer versus \$17,600 for the receiver on the illustrative \$100M swap.

---

### Question 7.8
**X and Y are offered these rates on a \$5M 10-year *investment*. X requires fixed; Y requires floating. Design a swap netting a bank 0.2%, equally attractive to both.**

| | Fixed | Floating |
|---|---|---|
| X | 8.0% | LIBOR |
| Y | 8.8% | LIBOR |
| Difference | 0.8% | 0.0% |

- Total gain $= 0.8 - 0 = 0.8\%$. After 0.2% for the bank, **0.3% each**.
- These are **investments**, so gains are **added**. Targets: X earns $8.0 + 0.3 = \textbf{8.3\%}$. Y earns $\textbf{LIBOR} + \textbf{0.3\%}$.
- Y invests at fixed 8.8% (its advantage). X invests at LIBOR.

```
              -- LIBOR ->            -- LIBOR ->
 LIBOR -> [X]             [Bank]                [Y] <- 8.8%
              <- 8.3% --             <- 8.5% --
```

**Check:** X: LIBOR − LIBOR + 8.3 = 8.3% ✔. Y: 8.8 − 8.5 + LIBOR = LIBOR + 0.3% ✔. Bank: 8.5 − 8.3 = **0.2%** ✔.

---

### Question 7.9
**An institution receives 4% and pays six-month LIBOR on \$10M for five years (semiannual). X defaults on the sixth payment date (end of year 3), when LIBOR forwards are 2% for all maturities. LIBOR was 3% halfway through year 3. OIS is 1.8% (continuous). What is the loss?**

**Payment at year 3:** the floating rate was set at year 2.5 as 3%. Net due to the institution: $0.5(4\% - 3\%)\times\$10\text{M} = \$50{,}000$.

**Four remaining payments (3.5, 4, 4.5, 5 years):** each nets $0.5(4\% - 2\%)\times\$10\text{M} = \$100{,}000$ at forward rates.

$$V = 50{,}000 + 100{,}000\left(e^{-0.009} + e^{-0.018} + e^{-0.027} + e^{-0.036}\right) = 50{,}000 + 391{,}120 = \mathbf{\$441{,}120}$$

**Loss ≈ \$441,000**, assuming no collateral, no recovery and no netting with other trades.

---

### Question 7.10
**A 10-year currency swap: the institution receives 3% in CHF on CHF 10M and pays 8% in USD on \$7M, annually. Y declares bankruptcy at the end of year 6; spot is \$0.80 per franc. Risk-free rates: CHF 3%, USD 8% (annual). What is the cost?**

Forward rates: $F_t = 0.80\,(1.08/1.03)^t$. The institution receives CHF 0.3M and pays \$0.56M each year. At year 10 it also receives CHF 10M and pays \$7M.

| Year | Forward (\$/CHF) | \$ value of CHF | \$ paid | Net (\$M) | PV at year 6 (\$M) |
|---|---|---|---|---|---|
| 6 | 0.8000 | 0.2400 | 0.56 | −0.3200 | −0.3200 |
| 7 | 0.8388 | 0.2517 | 0.56 | −0.3083 | −0.2855 |
| 8 | 0.8796 | 0.2639 | 0.56 | −0.2961 | −0.2539 |
| 9 | 0.9223 | 0.2767 | 0.56 | −0.2833 | −0.2249 |
| 10 | 0.9670 | 9.9603 | 7.56 | +2.4003 | +1.7643 |
| **Total** | | | | | **+0.6800** |

**Cost ≈ \$680,000**, if the year-6 exchange has not been made.

**Bond check:** both coupons equal their risk-free rates, so each bond is worth par after the year-6 payment: $0.80\times 10 - 7 = \$1.00$M. Adding the year-6 exchange of −\$0.32M gives **\$0.68M** ✔.

> **Interpretation note:** "declares bankruptcy at the end of year 6" is read here as *before* the year-6 exchange. If that exchange has already been settled, the cost is **\$1.00 million**. State your assumption.

This also illustrates §10.3: the institution pays the **high-interest** currency, so nearly all its value sits in the final principal exchange.

---

### Question 7.11
**A wants USD floating; B wants CAD fixed. The institution requires 50 bp and the swap is equally attractive to both. What rates do A and B end up paying?**

| | A | B | Difference |
|---|---|---|---|
| USD floating | Floating + 0.5% | Floating + 1.0% | 0.5% |
| CAD fixed | 5.0% | 6.5% | 1.5% |

- A has the comparative advantage in CAD fixed, B in USD floating. Each wants the other.
- Total gain $= 1.5 - 0.5 = 1.0\%$. After 0.5%, **0.25% each**.

$$\textbf{A pays USD floating} + \textbf{0.25\%} \qquad\qquad \textbf{B pays CAD 6.25\%}$$

**Implementation:** A borrows CAD at 5.0%; B borrows USD at floating + 1.0%. The institution pays A CAD 5.0% and receives USD floating + 0.25%. It pays B USD floating + 1.0% and receives CAD 6.25%. Its net is $+1.25\%$ CAD $- 0.75\%$ USD = **0.5%** ✔, and it bears the FX risk.

---

### Question 7.12
**After it hedges its FX risk with forwards, is the financial institution's average spread in Figure 7.11 likely to be greater or less than 20 bp?**

**Greater than 20 bp.**

Each year the institution gains USD 195,000 and loses AUD 220,000. It hedges by **buying AUD forward**. AUD interest rates are higher than USD rates, so AUD trades at a **forward discount**. Each AUD 220,000 therefore costs fewer dollars than at spot, and the saving grows with maturity.

*Illustration* using GE's borrowing rates (5.0% and 7.6%) as proxies for the two risk-free rates:

| Year | Forward (USD/AUD) | Cost of AUD 220,000 | Net gain (USD) | Spread (bp of \$15M) |
|---|---|---|---|---|
| Spot | 0.7500 | 165,000 | 30,000 | 20.0 |
| 1 | 0.7319 | 161,013 | 33,987 | 22.7 |
| 2 | 0.7142 | 157,122 | 37,878 | 25.3 |
| 3 | 0.6969 | 153,326 | 41,674 | 27.8 |
| 4 | 0.6801 | 149,621 | 45,379 | 30.3 |
| 5 | 0.6637 | 146,005 | 48,995 | 32.7 |
| **Average** | | | | **≈ 27.7 bp** |

---

### Question 7.13
**"Nonfinancial companies with high credit risks … are most likely to be paying fixed and receiving floating." Assume this is true, and that companies are most likely to default when interest rates are high. Does it increase or decrease the risk of a financial institution's swap portfolio?**

**It decreases the risk.**

The institution **receives fixed and pays floating** with these risky companies. When rates are **high**, such a swap has **negative** value to the institution. So the companies tend to default exactly when the institution has no exposure to them, and it loses little or nothing.

When rates are low, the swaps have positive value to the institution, but by assumption defaults are then less likely. This is **right-way risk** (§15.5).

---

### Question 7.14
**Why is the expected loss from a default on a swap less than that on a loan with the same principal?**

1. **Principal is not at risk.** In an interest rate swap the principal is never exchanged. The maximum loss is the value of the remaining net interest exchanges, a small fraction of the principal. (Even in a currency swap, the principals offset, so only the difference in their values is at risk.)
2. **A loss requires two conditions.** The counterparty must default **and** the swap must have positive value to the bank. A default on a loan always causes a loss, because a loan is always an asset to the lender.

---

### Question 7.15
**A bank takes floating-rate deposits and makes fixed-rate loans. How can swaps offset the risk?**

The bank is exposed to **rising** rates: deposit costs rise while loan income does not. It should enter swaps where it **pays fixed and receives floating**.

| | Rate |
|---|---|
| Fixed loan income | +Fixed loan rate |
| Deposit cost | −Floating |
| Swap | +Floating − Swap rate |
| **Net** | **Loan rate − swap rate** (locked in) |

The swap transforms its fixed-rate assets into floating-rate assets that match its liabilities (or, equivalently, its floating liabilities into fixed ones). See §15.2 for sizing. Residual risks are loan **prepayment**, loan default, and a deposit rate that does not track the swap's floating rate exactly (basis risk).

---

### Question 7.16
**Explain how you would value a swap that exchanges a floating rate in one currency for a fixed rate in another.**

1. **Floating leg:** assume forward rates in its currency are realized. Calculate the cash flows, *including principal*, and discount at that currency's risk-free rate.
2. **Fixed leg:** discount the fixed interest and principal at the risk-free rate of *its* currency.
3. **Convert** one value at the **current spot rate** and subtract.

$$V = S_0B_{\text{received}} - B_{\text{paid}}\quad(\text{received leg foreign, paid leg domestic})$$

Equivalently, value it as a fixed-for-fixed currency swap plus an interest rate swap in the floating currency (§11). *Shortcut:* a risk-free floating leg is worth **par** right after a reset.

---

### Question 7.17
**OIS rates are 3.4% for all maturities. Value a two-year OIS where 3% is received and floating is paid (annual compounding and payments, \$100M).**

The forward rates are all 3.4%, so each year the net cash flow is $(3.0\% - 3.4\%)\times 100 = -\$0.4$M.

$$V = -\frac{0.4}{1.034} - \frac{0.4}{1.034^2} = -0.3868 - 0.3741 = \mathbf{-\$0.761\text{ million}}$$

**Bond check:** $\dfrac{3}{1.034} + \dfrac{103}{1.034^2} - 100 = -0.761$ ✔

---

### Question 7.18
**Pay 3% quarterly, receive three-month SOFR on \$100M; 7.5 months left. Risk-free rates (cont.) for 1.5, 4.5, 7.5 months: 2.8%, 3.0%, 3.1%. Observed rate for the last 1.5 months: 2.7%. Value?**

**Floating rates (continuous):**
- 1.5 months (half the period is already observed): $0.5(2.7\%) + 0.5(2.8\%) = 2.75\%$
- 4.5 months: $\dfrac{3.0\%\times 4.5 - 2.8\%\times 1.5}{3} = 3.10\%$
- 7.5 months: $\dfrac{3.1\%\times 7.5 - 3.0\%\times 4.5}{3} = 3.25\%$

**Quarterly compounding**, $4(e^{R/4} - 1)$: 2.7595%, 3.1120%, 3.2632%.

| Months | Fixed (\$M) | Floating (\$M) | Net | Discount factor | PV |
|---|---|---|---|---|---|
| 1.5 | −0.7500 | +0.6899 | −0.0601 | 0.99651 | −0.0599 |
| 4.5 | −0.7500 | +0.7780 | +0.0280 | 0.98881 | +0.0277 |
| 7.5 | −0.7500 | +0.8158 | +0.0658 | 0.98081 | +0.0645 |
| **Total** | | | | | **+0.0323** |

$$V \approx \mathbf{+\$32{,}300}\quad(\text{the bond method gives the same value, }\$0.0323\text{M ✔})$$

---

### Question 7.19
**Using the quotes in Table 7.4: (a) A can borrow for three years at 3.45%. What floating rate can it swap into? (b) B can borrow for five years at floating + 75 bp. What fixed rate can it swap into? (c) Explain B's rollover risks.**

**(a)** A **receives** fixed, so the dealer pays the three-year **bid**, 3.05%.
$$-3.45\% + 3.05\% - \text{Floating} = -(\textbf{Floating} + \textbf{0.40\%})$$

**(b)** B **pays** fixed, so the dealer receives the five-year **ask**, 3.30%.
$$-(\text{Floating} + 0.75\%) + \text{Floating} - 3.30\% = -\textbf{4.05\%}$$

**(c)** The 4.05% assumes B can borrow at floating + 75 bp for the **whole five years**. If the loan is rolled over periodically, then:
- the spread may rise if B's credit quality declines (or if credit spreads widen generally), raising the cost above 4.05%;
- lenders may refuse to roll the loan over. B would then need new funding while still committed to the swap, which may have negative value if rates have fallen.

---

### Question 7.20
**One-year LIBOR is 3%. The 1–2 year LIBOR forward is 3.2%. The three-year swap rate (annual payments) is 3.2%. OIS zero rates are 2.5%, 2.7%, 2.9%. Find the 2–3 year LIBOR forward. Value a three-year swap where 4% is received and LIBOR is paid on \$100M. (All annual compounding.)**

**OIS discount factors:** $1/1.025 = 0.97561$; $1/1.027^2 = 0.94811$; $1/1.029^3 = 0.91781$; sum $= 2.84153$.

**Part 1:** a 3.2% swap is worth zero:
$$(3.0 - 3.2)(0.97561) + (3.2 - 3.2)(0.94811) + (F - 3.2)(0.91781) = 0$$
$$F = 3.2 + \frac{0.2\times 0.97561}{0.91781} = \mathbf{3.4126\%}$$

**Part 2:** receiving 4% instead of the market rate of 3.2% is worth 0.8% per year, or \$0.8M:
$$V = 0.8\times 2.84153 = \mathbf{\$2.273\text{ million}}$$

**Check exchange by exchange:** $1.0(0.97561) + 0.8(0.94811) + 0.5874(0.91781) = 0.9756 + 0.7585 + 0.5391 = 2.273$ ✔

---

### Question 7.21
**Receive 2% quarterly, pay three-month SOFR on \$100M; 10 months left. Risk-free rates (cont.) for 1, 4, 7, 10 months: 1.4%, 1.6%, 1.7%, 1.8%. Observed rate for the last two months: 1.1%. Value?**

**Floating rates (continuous):**
- 1 month: $\frac23(1.1\%) + \frac13(1.4\%) = 1.2000\%$
- 4 months: $\dfrac{1.6\times 4 - 1.4\times 1}{3} = 1.6667\%$
- 7 months: $\dfrac{1.7\times 7 - 1.6\times 4}{3} = 1.8333\%$
- 10 months: $\dfrac{1.8\times 10 - 1.7\times 7}{3} = 2.0333\%$

**Quarterly compounding:** 1.2018%, 1.6701%, 1.8375%, 2.0385%.

| Months | Fixed (\$M) | Floating (\$M) | Net | Discount factor | PV |
|---|---|---|---|---|---|
| 1 | +0.5000 | −0.3005 | +0.1995 | 0.99883 | +0.1993 |
| 4 | +0.5000 | −0.4175 | +0.0825 | 0.99468 | +0.0820 |
| 7 | +0.5000 | −0.4594 | +0.0406 | 0.99013 | +0.0402 |
| 10 | +0.5000 | −0.5096 | −0.0096 | 0.98511 | −0.0095 |
| **Total** | | | | | **+0.3121** |

$$V \approx \mathbf{+\$312{,}000}\quad(\text{the bond method agrees ✔})$$

---

### Question 7.22
**A (British) wants USD fixed; B (U.S.) wants sterling fixed. Design a swap netting a bank 10 bp and giving each company a gain of 15 bp.**

| | Sterling | U.S. dollars |
|---|---|---|
| A | 11.0% | 7.0% |
| B | 10.6% | 6.2% |
| Difference (A − B) | 0.4% | 0.8% |

- B is cheaper in both markets. A has the **comparative** advantage in **sterling** (its disadvantage is smaller) and B in **dollars**.
- Total gain $= 0.8 - 0.4 = 0.4\%$ = 15 + 15 + 10 bp ✔
- Targets: A pays $7.0 - 0.15 = \textbf{6.85\% USD}$. B pays $10.6 - 0.15 = \textbf{10.45\% GBP}$.

```
              <- GBP 11.0% --           <- GBP 10.45% --
 GBP 11% <- [A]              [Bank]                    [B] -> USD 6.2%
              -- USD 6.85% ->           -- USD 6.2% ->
```

**Check on the bank:** USD $+6.85 - 6.20 = +0.65\%$; GBP $+10.45 - 11.00 = -0.55\%$; net **+0.10%** ✔. The bank bears the FX risk and can hedge by buying sterling forward.

---

### Question 7.23
**The five-year swap rate (semiannual) is 4%. A company wants to receive 4.2% on \$10M. The OIS curve is flat at 3.6% (semiannual). How much should a dealer charge?**

The company receives 0.2% per year more than the market rate:
$$0.5\times 0.002\times\$10{,}000{,}000 = \$10{,}000\text{ every six months for five years}$$

Discount at the OIS rate of 1.8% per half-year:
$$10{,}000\times\sum_{i=1}^{10}\frac{1}{1.018^i} = 10{,}000\times 9.07731 = \mathbf{\$90{,}773}$$

**The dealer should charge about \$90,773 up front.** A 4% swap is worth zero, so the 4.2% swap is worth the PV of the extra 0.2% (§15.1, Result 4).

---

## 17. Formula Sheet, Common Traps & Mastery Checklist

### 17.1 Formula Sheet

| Concept | Formula |
|---|---|
| Floating payment (Act/360) | $L\,R\,n/360$ |
| Swap rate from quotes | (Bid + Ask)/2; dealer **pays bid**, **receives ask** |
| Par swap (OIS) rate | $s = \dfrac{1 - P(0,t_n)}{\sum\delta_iP(0,t_i)}$ |
| Swap rate as average | $s = \dfrac{\sum\delta_iP(0,t_i)F_i}{\sum\delta_iP(0,t_i)}$ |
| Forward rate (continuous) | $F = \dfrac{R_2T_2 - R_1T_1}{T_2 - T_1}$ |
| First OIS period | $R_1 = wR_{\text{obs}} + (1-w)R_{\text{rem}}$ |
| Compounding conversion | $R_m = m\left(e^{R_c/m} - 1\right)$ |
| IRS value (pay fixed) | $\sum L\,\delta_i(F_i - s_K)P(0,t_i)$, or $B_{\text{fl}} - B_{\text{fix}}$ |
| IRS value (receive fixed) | $L(s_K - s_t)A_t$ |
| Floating bond between resets | $(L + \text{next floating payment})\times P(0,t_1)$ |
| Forward FX rate | $F = S_0e^{(r - r_f)T}$ |
| Currency swap (receive USD) | $B_D - S_0B_F$ |
| Currency swap (receive foreign) | $S_0B_F - B_D$ |
| Comparative-advantage gain | $\lvert a - b\rvert$, shared among all parties |
| Credit exposure | $\max(V_{\text{net}} - C, 0)$ |
| CDS payoff | $L(1 - R)$ |
| Swap DV01 | $\approx L\times A\times 0.0001$ |

### 17.2 Common Traps

1. **Principal:** not exchanged in an interest rate swap; exchanged **twice** in a currency swap.
2. **Initial principal flows oppose the interest flows.** Final principal flows follow them.
3. **Bid/ask side:** the dealer always pays the **lower** rate (bid) and receives the **higher** (ask).
4. **Mixed compounding:** forward rates from a continuous curve must be converted to the swap's payment frequency *before* computing cash flows.
5. **First floating payment:** LIBOR is already **known**; SOFR is a **blend** of observed and remaining rates.
6. **LIBOR forwards, OIS discounting.** Do not discount LIBOR swaps at LIBOR, and do not assume their floating leg is worth par.
7. **Payment timing:** with 10 months left and semiannual payments, exchanges are at **4 and 10** months, not 6 and 12.
8. **Zero total value does not mean each exchange is worth zero.**
9. **Comparative advantage ≠ absolute advantage.** Compare *differences*.
10. **Investments vs. loans:** gains are **added** to investment returns (Q7.8) and subtracted from borrowing costs.
11. **A swap does not lock in the credit spread.** Floating + spread, swapped to fixed, still has rollover risk.
12. **FX quote direction:** $S_0$ must be domestic per unit of foreign currency.
13. **Default is not automatically a loss.** The swap must also have positive value to you.
14. **Act/360 vs. Act/365:** fixed and floating quotes may not be directly comparable.

### 17.3 Mastery Checklist

- [ ] I can explain why a forward is a one-date swap and a swap is a strip of forwards.
- [ ] I can build Table 7.1 and state exactly how an OIS differs from a LIBOR swap.
- [ ] I can prove that the floating-rate bond is worth par and that the OIS rate is a par yield.
- [ ] I can bootstrap a zero curve from OIS rates (Table 7.3).
- [ ] I can transform any asset or liability between fixed and floating, and between currencies.
- [ ] I can read bid–ask quotes and choose the correct side (Q7.19).
- [ ] I can apply Act/360 and Act/365 day counts and the business day conventions.
- [ ] I can design a swap from a comparative-advantage table, with or without a bank (Q7.1, 7.3, 7.8, 7.11, 7.22).
- [ ] I can explain why the comparative-advantage argument is flawed for interest rate swaps but more plausible for currency swaps.
- [ ] I can value an interest rate swap by forwards and by bonds, including a partly elapsed SOFR period (Ex 7.1, Q7.18, Q7.21).
- [ ] I can solve for an unknown LIBOR forward from a swap rate under OIS discounting (Q7.20).
- [ ] I can draw Figure 7.9 for either side of the swap and either curve slope, and draw the credit risk conclusion (Q7.7).
- [ ] I can value a currency swap by forwards and by bonds, and prove the two are identical (Ex 7.2, Ex 7.3, Q7.4, Q7.10).
- [ ] I can decompose fixed-for-floating and floating-for-floating currency swaps into simpler swaps.
- [ ] I can separate market, credit and legal risk, and tell the Hammersmith and Fulham story.
- [ ] I can compute CDS premiums and payoffs.
- [ ] I can describe each swap type in Section 7.13 and say whether "forwards are realized" is enough to value it.
- [ ] I can explain swap DV01, multi-curve valuation, cross-currency basis, and CVA as a portfolio of swaptions.

---

*End of Chapter 7 Mastery Guide.*
