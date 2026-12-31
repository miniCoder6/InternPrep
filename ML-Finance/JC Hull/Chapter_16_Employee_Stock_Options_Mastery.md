# Chapter 16: Employee Stock Options — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 16 (pp. 371–383)

> **Chapter Thesis:** An employee stock option (ESO) is a long-dated call on the employer's own stock with three features ordinary calls lack: it **vests**, it is **forfeited or force-exercised** when the employee leaves, and it **cannot be sold**. Non-transferability means the only way to turn an ESO into cash is to exercise it, so employees exercise early even when no dividends are paid. Valuation is therefore a problem of modeling *employee behavior* as much as stock prices. The same instrument also raises questions of incentives (Section 16.2), accounting (16.3) and outright fraud (16.5).

---

## Table of Contents

1. [Big-Picture Foundations & Notation](#1-big-picture-foundations--notation)
2. [Section 16.1 — Contractual Arrangements](#2-section-161--contractual-arrangements)
3. [Section 16.2 — Do Options Align the Interests of Shareholders and Managers?](#3-section-162--do-options-align-the-interests-of-shareholders-and-managers)
4. [Section 16.3 — Accounting Issues](#4-section-163--accounting-issues)
5. [Section 16.4 — Valuation I: Black–Scholes–Merton with an Expected Life](#5-section-164--valuation-i-blackscholesmerton-with-an-expected-life)
6. [Section 16.4 — Valuation II: The Binomial Tree Approach (Example 16.2, Figure 16.1)](#6-section-164--valuation-ii-the-binomial-tree-approach-example-162-figure-161)
7. [Section 16.4 — Valuation III: The Hull–White Exercise Multiple Approach](#7-section-164--valuation-iii-the-hullwhite-exercise-multiple-approach)
8. [Section 16.4 — Valuation IV: Market-Based Approaches & Dilution](#8-section-164--valuation-iv-market-based-approaches--dilution)
9. [Section 16.5 — The Backdating Scandal](#9-section-165--the-backdating-scandal)
10. [Advanced Quantitative & Practitioner Extensions](#10-advanced-quantitative--practitioner-extensions)
11. [Complete Worked Solutions to All Practice Questions (16.1–16.12)](#11-complete-worked-solutions-to-all-practice-questions-1611612)
12. [Mastery Checklist & Self-Test Synthesis](#12-mastery-checklist--self-test-synthesis)

**How to read the sources.** Material from Hull is identified by section, example or page. Paragraphs marked **[Practitioner]** and all of Section 10 go beyond the text. All rates are continuously compounded unless stated otherwise.

---

## 1. Big-Picture Foundations & Notation

### 1.1 What Makes an ESO Different from an Exchange-Traded Call

| Feature | Exchange-traded call | Employee stock option |
|---|---|---|
| **Issuer** | Another investor (zero net supply) | The company itself |
| **Shares delivered** | Existing shares | **New shares** issued by the company |
| **Life** | Usually months | Often **10 to 15 years** |
| **When exercisable** | Any time (American) | Only after the **vesting period** |
| **Transferable?** | Yes, can be sold at any time | **No** |
| **Holder's job status** | Irrelevant | Leaving triggers forfeiture or near-immediate exercise |
| **Early exercise, no dividends** | Never optimal | **Common** |
| **Holder's risk position** | Can hedge and diversify | Typically undiversified, usually barred from shorting employer stock |

### 1.2 Two Values, Not One

Keep these separate throughout the chapter:

1. **Cost to shareholders.** Outside investors can hedge and diversify, so this is a *risk-neutral* value, computed using the employee's *actual* exercise behavior. It is what accounting standards aim to measure.
2. **Subjective value to the employee.** This is the sure cash amount the employee would accept instead. For an undiversified, risk-averse employee it is usually lower (Section 10.2).

### 1.3 Notation

| Symbol | Meaning |
|---|---|
| $S_0, K, T$ | Stock price at grant, strike price, contractual life |
| $v$ | Vesting period (years) |
| $r, q, \sigma$ | Risk-free rate, dividend yield, volatility |
| $e$ (or $\lambda_e$) | Employee exit rate per year (continuous hazard) |
| $M$ | **Exercise multiple:** voluntary exercise occurs when $S \ge MK$ |
| $L$ | Expected life of the option |
| $N,\ m$ | Existing shares and number of options granted (dilution sections). Hull writes $M$ for the latter in Section 15.10; $m$ avoids a clash with the exercise multiple |
| $N(\cdot)$ | Cumulative standard normal distribution (clear from context) |

---

## 2. Section 16.1 — Contractual Arrangements

### 2.1 Timeline of a Typical Grant

```
 Grant date            Vesting date                                  Expiry
   t = 0                  t = v                                     t = T
    |----------------------|------------------------------------------|
    |   NOT exercisable    |   Exercisable at any time (American)     |
    |                      |                                          |
    |  Leave job =>        |  Leave job =>                            |
    |  option FORFEITED    |    out of the money: forfeited           |
    |                      |    in the money: exercise almost at once |
```

Usually $K = S_0$: the option is **at the money on the grant date**. Section 16.3 shows that this convention was driven by accounting.

### 2.2 Hull's Five Common Features (p. 372)

1. There is a **vesting period** during which the options cannot be exercised. It can be as long as four years.
2. Employees who leave, voluntarily or not, **during** the vesting period forfeit their options.
3. Employees who leave **after** the vesting period forfeit out-of-the-money options and must exercise in-the-money options almost immediately.
4. Employees are **not permitted to sell** the options.
5. On exercise, the company **issues new shares** and sells them to the employee at the strike price.

**[Practitioner] Common plan details.**
- **Post-termination window:** often about 90 days. In the United States this is linked to tax rules, because an incentive stock option exercised more than three months after employment ends normally loses its favorable status. Some start-ups now offer much longer windows.
- **Cliff vesting** makes everything vest on one date. **Graded vesting** releases tranches, for example 25% per year over four years. Each tranche has its own vesting date and expected life, so it is best valued as a separate option.

### 2.3 The Early Exercise Decision

**The regular call.** For a call on a non-dividend-paying stock, Section 11.5 gives, before maturity,

$$c \ \ge\ S - Ke^{-r(T-t)} \ >\ S - K$$

A holder who wants out should *sell* the option for at least $S-Ke^{-r(T-t)}$ rather than exercise for $S-K$. Early exercise is never optimal.

**Why this fails for ESOs.** The argument needs the ability to sell. An employee who wants cash or diversification has only one route: **exercise and sell the stock**. The comparison is no longer "exercise vs. sell" but "exercise vs. keep an undiversified, unhedgeable position".

| Reason to exercise early | Mechanism |
|---|---|
| **Liquidity** | House purchase, school fees, taxes |
| **Diversification** | Salary, career and options all depend on one company |
| **Leaving the company** | In-the-money vested options must be exercised |
| **Dividends** | Option holders do not receive them; also a reason for a regular American call |

**What the employee gives up** by exercising early: (i) interest on the strike, $K(1-e^{-r(T-t)})$, and (ii) the insurance value of being able to walk away if the stock falls below $K$.

### 2.4 Should an Employee Ever Exercise Early and *Keep* the Stock?

Hull's dominance argument (p. 372) compares two options:

- **Option A:** the ESO.
- **Option B:** an identical regular option that can be sold.

With no dividends, B should never be exercised early. Exercising A *and keeping the stock* produces the same position as exercising B and keeping the stock, so that is not optimal either. An employee who wants to stay exposed to the company should **keep the option**, which delays paying $K$ and preserves the insurance.

> **Rule:** Exercising early and *selling* can be rational. Exercising early and *holding* is rational only when it would be optimal to exercise the regular option B, that is, when a relatively high dividend is imminent (Section 15.12).

Hull's footnote gives one exception: an executive may want the stock's voting rights. **[Practitioner]** Tax can be another, for example starting a capital-gains holding period.

### 2.5 Behavior in Practice

Exercise behavior varies widely between companies. Some have a culture of holding; in others employees exercise and sell soon after vesting, even when options are only slightly in the money. This is why Section 16.4 relies on *historical company-specific data*.

---

## 3. Section 16.2 — Do Options Align the Interests of Shareholders and Managers?

### 3.1 The Agency Framework

Managers are **agents** of shareholders (the principals). **Agency costs** are the losses that arise when their interests diverge.

**Where options work well: start-ups.** Cash is scarce, employees can influence the outcome, and an IPO rewards everyone. If the company fails, the options are worthless.

**Where options are controversial: senior executives of public companies.**

### 3.2 The Asymmetric Payoff Problem

| Outcome | Shareholder | Executive with ATM options | Executive with RSUs |
|---|---|---|---|
| Stock rises \$30 → \$45 | $+\$15$ | $+\$15$ | $+\$15$ |
| Stock falls \$30 → \$15 | $-\$15$ | $\$0$ | $-\$15$ |

(Per share or option, relative to the grant-date price.) An option holder gains with shareholders but does not lose with them.

**Risk-taking incentive.** An option's value rises with volatility ($\partial c/\partial\sigma>0$). For a 5-year option with $K=40$, $r=5\%$, $q=0$:

| Volatility | $S=40$ (ATM) | $S=20$ (deep OTM) |
|---:|---:|---:|
| 30% | \$14.38 | \$2.48 |
| 40% | \$17.15 | \$4.23 |
| 50% | \$19.84 | \$6.01 |
| **Gain, 30% → 40%** | **+19%** | **+71%** |

The percentage gain from extra risk is far larger once the option is deep out of the money. An executive with underwater options has the strongest reason to gamble. Extra risk "may or may not be in the interests of the company's shareholders" (p. 373).

> **Nuance.** This is the *market-value* incentive. A risk-averse executive who cannot hedge also dislikes the added risk to personal wealth, so deep in-the-money options can make an executive *more* conservative. See Section 10.2.

### 3.3 Temptations Around Dates

| Situation | Temptation |
|---|---|
| Executive will **exercise and sell** in three months | Release good news early, or shift earnings between quarters, to raise the price |
| Executive will **receive ATM options** in three months | Depress the price just before the grant to obtain a lower strike |

Hull calls this behavior totally unacceptable and possibly illegal. Even without impropriety, options can push executives toward **short-term profits** over long-term performance, and can distract management into thinking about compensation instead of the business.

### 3.4 Repricing and Moral Hazard

**Repricing** replaces out-of-the-money options with new at-the-money options (Hull's footnote 2). It weakens the link to shareholders further: the executive wins if the stock rises and gets a fresh start if it falls.

**What is a repricing policy worth?** Take $S_0=K=\$40$, $\sigma=30\%$, $r=5\%$, $T=8$, no dividends. Suppose everyone knows the strike will be reset to \$20 the first time the stock touches \$20, with the original expiry date retained.

- The risk-neutral probability of reaching \$20 within 8 years is **39.8%**.
- Expected discounted uplift, integrating over the first-passage density $f(t)$ of the barrier:

$$\int_0^8 e^{-rt}f(t)\big[c(20,K{=}20,8{-}t)-c(20,K{=}40,8{-}t)\big]dt=\$1.45$$

That adds about 8% to the plain option value of \$18.68. (A separate simulation gives $1.437\pm0.008$ standard error.) Repricing therefore has a real cost, even if it is described as merely "restoring incentives".

### 3.5 Alternatives (from Sections 16.2 and 16.3)

| Instrument | Payoff at vesting or exercise | Key property |
|---|---|---|
| **Restricted stock unit (RSU)** | $S_T$ | Symmetric; mirrors shareholders; never underwater |
| **Market-leveraged stock unit (MSU)** | $\dfrac{S_T}{S_0}$ shares, worth $\dfrac{S_T^2}{S_0}$ | Convex, but never worthless |
| **Indexed option** | $\max\!\left(S_T-K\dfrac{I_T}{I_0},\,0\right)$ | Rewards outperformance, not a rising market |

**Hull's indexed-option example (p. 375).** Stock price \$30, index 2,000, initial strike \$30.

- Index up 10% to 2,200: strike $=30\times1.10=\$33.00$.
- Index down 15% to 1,700: strike $=30\times0.85=\$25.50$.

**Valuing them (extension).**

*RSU, no dividends:* worth $S_0$ today. A \$30 stock gives a \$30 RSU, whereas an ATM option is worth only a fraction of that, so companies grant fewer RSUs than options for the same cost.

*MSU, no cap or floor, no dividends:*

$$e^{-rT}\hat E\!\left[\frac{S_T^2}{S_0}\right]=S_0\,e^{(r+\sigma^2)T}$$

With $S_0=40$, $r=5\%$, $\sigma=30\%$, $T=3$, this is $40e^{0.14\times3}=\$60.88$, about 1.5 RSUs. Real MSUs are usually capped, which lowers the value.

*Indexed option:* an option to exchange $K/I_0$ units of the index for one share (Margrabe). With no dividends on either and $K=S_0$:

$$V=S_0\left[N\!\left(\tfrac12\hat\sigma\sqrt T\right)-N\!\left(-\tfrac12\hat\sigma\sqrt T\right)\right],\qquad \hat\sigma^2=\sigma_S^2+\sigma_I^2-2\rho\sigma_S\sigma_I$$

For $S_0=30$, $\sigma_S=30\%$, $\sigma_I=20\%$, $\rho=0.5$, $T=5$: $\hat\sigma=26.46\%$ and $V=\$6.98$, against \$10.79 for a plain ATM option with $r=5\%$. The indexed option is cheaper because its strike is expected to grow.

### 3.6 Pre-Announced Trading

One "radical suggestion" (p. 374) is to require executives to give binding notice, perhaps one week, of any intention to trade. The market could then draw its own conclusions, so the price may rise before the executive buys and fall before the executive sells. This removes much of the informational advantage. **[Practitioner]** A related U.S. device is the Rule 10b5-1 plan, a pre-committed trading schedule.

---

## 4. Section 16.3 — Accounting Issues

### 4.1 The Core Argument

Many executives argued that an at-the-money option costs the company nothing. Hull's reply: if options are valuable to employees, they must cost shareholders something. **There is no free lunch.** The cost is the commitment to sell shares below the market price if the stock does well.

### 4.2 Regulatory History

| Period | U.S. standard | Income-statement charge | Effect |
|---|---|---|---|
| **Before 1995** | APB 25 | **Intrinsic value** at grant, $\max(S_0-K,0)$ | ATM options cost **zero** |
| **1995–2004** | FAS 123 (original) | Fair value *encouraged*; otherwise disclosed in a **footnote** | Most firms kept using intrinsic value after intense lobbying |
| **From 2005** | FAS 123 (revised Dec 2004), now **ASC 718** | **Fair value at the grant date**, mandatory | ATM options are expensed |
| **From 2005 (international)** | IFRS 2 (Feb 2004) | Fair value, mandatory | Same principle |

*Notes.* Hull's text says "IAS 2"; the standard on share-based payment is **IFRS 2**. The names APB 25 and ASC 718 are not used in the chapter but are what you will meet in practice.

**Income-statement impact using Example 16.1.** For 1,000,000 ATM options worth \$6.31 each:

| Regime | Expense |
|---|---:|
| Intrinsic value | $1{,}000{,}000\times\max(30-30,0)=\$0$ |
| Fair value | $1{,}000{,}000\times6.31=\$6{,}310{,}000$ |

The economics are identical. Only the reporting differs, which explains why ATM grants were so popular before 2005.

### 4.3 Timing of the Expense

Hull describes the amount as recorded in the year of the grant. **[Practitioner]** Under ASC 718 and IFRS 2 the grant-date fair value is *measured* once but normally *recognized over the service (vesting) period*. A \$6.31 million grant with three-year cliff vesting would then be charged at about \$2.10 million per year, adjusted for forfeitures (Section 10.4).

### 4.4 Should Options Be Revalued After the Grant Date?

Current rules do not require it. Hull and White's alternative is to mark the option to market each period until exercise or expiry.

| Arguments for revaluation | Argument against |
|---|---|
| Consistent with the treatment of other derivatives | Introduces **volatility** into the income statement |
| **Cumulative charge equals actual cost:** zero if unexercised, the payoff if exercised | |
| Cumulative charge does not depend on the pricing model | |
| Greatly reduces the incentive to backdate | |

**Why the cumulative charge is model-free.** Let $V_t$ be the reported value, with $V_{0^-}=0$ just before the grant and $V_n$ equal to the final payoff. The charges telescope:

$$\sum_{t=0}^{n}\left(V_t-V_{t-1}\right)=V_n=\text{actual payoff}$$

The model affects only the *allocation across years* (interest on the liability is ignored).

**Hull's counter to the volatility objection (footnote 6).** Income may become *less* volatile: when the company does well, revaluation reduces income; when it does badly, revaluation increases income. It acts as a partial natural hedge.

**An anomaly (footnote 5).** Options settled in cash already receive mark-to-market treatment, although there is no economic difference between cash settlement and issuing new shares.

---

## 5. Section 16.4 — Valuation I: Black–Scholes–Merton with an Expected Life

### 5.1 Why Standard BSM over the Full Contractual Life Overvalues ESOs

| ESO feature | Effect on value vs. BSM with $T=$ contractual life |
|---|---|
| Voluntary early exercise (non-transferable) | Loses remaining time value → **lower** |
| Exit before vesting | Option forfeited → **lower** |
| Exit after vesting | Forfeited or force-exercised → **lower** |

**Precise statement (no dividends).** Any exercise rule gives a value at or below the full-life European value. Section 10.1 proves it.

### 5.2 The Expected-Life ("Quick-and-Dirty") Method

1. Estimate the **expected life** $L$: the *average* time the option is held before exercise or expiry, from historical data. It reflects vesting, exits and voluntary early exercise.
2. Estimate **volatility**, usually from several years of historical data.
3. Apply BSM with $T=L$, using the risk-free rate for maturity $L$ and the dividends expected during $L$.
4. Multiply by the number of options.

> **Hull's warning (p. 376):** the method has **"no theoretical validity"**. There is no reason why a European option maturing at the *average* exercise time should have the value of the actual ESO. The results are nevertheless "not unreasonable in many situations".

**[Practitioner] Forfeiture adjustment.** Accounting standards keep pre-vesting forfeiture *out* of the per-option fair value and put it into the *number* of options expected to vest:

$$\text{Expense}\approx(\text{options granted})\times(\text{fraction expected to vest})\times c_{\text{BSM}}(T=L)$$

With exit hazard $e$, the vesting fraction is $e^{-ev}$. If this is done, $L$ must be estimated *conditional on vesting*, otherwise early leavers are counted twice.

**[Practitioner] The simplified method.** SEC staff guidance allows companies lacking adequate history to use the midpoint of vesting and contractual life for plain ATM grants. For Example 16.1 that would be $(3+10)/2=6.5$ years, against the 4.5 years Hull obtains from data.

### 5.3 Example 16.1 — Fully Worked

**Data.** 1,000,000 options granted November 1, 2021; $S_0=K=\$30$; 10-year life; 3-year vesting; expected life 4.5 years; $\sigma=25\%$; PV of dividends over 4.5 years \$4; $r=5\%$.

**Step 1 — Remove dividends (Section 15.12):** $S_0^*=30-4=26$.

**Step 2 — $d_1$ and $d_2$:**

$$d_1=\frac{\ln(26/30)+(0.05+0.25^2/2)\times4.5}{0.25\sqrt{4.5}}=0.4196,\qquad d_2=d_1-0.25\sqrt{4.5}=-0.1107$$

$$N(d_1)=0.6626,\qquad N(d_2)=0.4559$$

**Step 3 — Price:**

$$c=26(0.6626)-30e^{-0.05\times4.5}(0.4559)=\mathbf{\$6.31}\quad(6.3062\text{ unrounded})$$

**Step 4 — Expense:** $1{,}000{,}000\times6.31=\mathbf{\$6{,}310{,}000}$.

**Sensitivity to expected life** (holding the \$4 dividend PV fixed for simplicity):

| $L$ (years) | 3 | 4 | **4.5** | 5 | 6 |
|---|---:|---:|---:|---:|---:|
| Value | \$4.53 | \$5.74 | **\$6.31** | \$6.85 | \$7.87 |

Each extra year adds roughly \$1.10, or about \$1.1 million on this grant. Expected life is a high-leverage assumption, which is why auditors focus on it along with volatility.

### 5.4 Which Way Is the Method Biased?

Suppose exit time $\tau$ is **independent** of the stock price and the option pays $\max(S_\tau-K,0)$ at $\tau$. Then the true value is $E[c(\tau)]$, an average of BSM values over maturities. For an ATM call on a non-dividend-paying stock $c(T)$ is typically **concave** in $T$ (checked numerically here for $\sigma=30\%$, $r=5\%$ out to 12 years), so Jensen's inequality gives

$$E[c(\tau)]\ \le\ c\big(E[\tau]\big)$$

The expected-life method then *overstates* value slightly. When exercise depends on the stock price the sign is not guaranteed: with dividends, exercising at a high stock price can be *good* for the holder, and the method can understate. Section 7.4 shows both cases.

---

## 6. Section 16.4 — Valuation II: The Binomial Tree Approach (Example 16.2, Figure 16.1)

### 6.1 The Idea

Build an ordinary Chapter 13 tree, but change the roll-back to reflect:

- **(a)** whether the option has **vested** at each node;
- **(b)** the probability the employee **leaves**, estimated from turnover data;
- **(c)** the probability the employee **chooses to exercise**, which rises with $S/K$ and as maturity approaches.

> **Do not confuse the probabilities.** Stock moves use the *risk-neutral* $p$. Exit and exercise probabilities are *real-world* estimates used unchanged, which assumes this employee-specific risk is diversifiable across a large workforce.

### 6.2 The Node Rules

Let $f_{\text{cont}}=e^{-r\Delta t}[pf_u+(1-p)f_d]$, let $x$ be the exit probability per step and $h$ the voluntary exercise probability at the node.

| Node type | Value |
|---|---|
| **Final** | $\max(S-K,0)$ |
| **Unvested** | $(1-x)f_{\text{cont}}$ |
| **Vested, out of (or at) the money** | $(1-x)f_{\text{cont}}$ |
| **Vested, in the money** | $P(S-K)+(1-P)f_{\text{cont}}$, with $P=h+(1-h)x$ |

$P$ is the total exercise probability: choose to exercise, *or* do not choose but have to because of leaving.

### 6.3 Example 16.2 — Fully Worked

**Data.** $S_0=K=\$40$; $T=8$; vesting after 3 years; $\sigma=30\%$; $r=5\%$; no dividends; four steps, so $\Delta t=2$. Exit probability 5% per step (about 2.5% per year). Voluntary exercise probabilities: 40% at D, 80% at G, 30% at H.

**Tree parameters:**

$$a=e^{0.05\times2}=1.1052,\quad u=e^{0.3\sqrt2}=1.5285,\quad d=1/u=0.6543,\quad p=\frac{a-d}{u-d}=0.5158$$

Discount factor per step $=0.9048$.

**Figure 16.1 (top number: stock price; bottom number: option value):**

```
 t = 0        t = 2        t = 4        t = 6        t = 8

                                                    218.31
                                       G 142.83     178.31
                          D  93.45       103.56
              B  61.14        56.44                  93.45
 A  40.00        29.39                 H  61.14      53.45
    14.97                 E  40.00        23.67
              C  26.17        10.49                  40.00
                  4.65                 I  26.17       0.00
                          F  17.12         0.00
                               0.00                  17.12
                                       J  11.20       0.00
                                           0.00
                                                      7.33
                                                      0.00
 |--- not vested ---|---------------- vested ----------------|
```

**Time 6 years**

- **I and J:** lead only to zero payoffs, so value $=0$.
- **H** ($S=61.14$): $P=0.3+0.7\times0.05=0.335$; exercise value $21.14$; continuation $e^{-0.1}(0.5158\times53.45+0.4842\times0)=24.95$.
$$0.335\times21.14+0.665\times24.95=\mathbf{23.67}$$
- **G** ($S=142.83$): $P=0.8+0.2\times0.05=0.81$; exercise value $102.83$; continuation $106.64$.
$$0.81\times102.83+0.19\times106.64=\mathbf{103.56}$$

**Time 4 years**

- **F:** $0$.
- **E** ($S=40$, at the money, leaving means forfeiture): continuation $e^{-0.1}(0.5158\times23.67)=11.05$, so $0.95\times11.05=\mathbf{10.49}$.
- **D** ($S=93.45$): $P=0.4+0.6\times0.05=0.43$; exercise value $53.45$; continuation $e^{-0.1}(0.5158\times103.56+0.4842\times23.67)=58.70$.
$$0.43\times53.45+0.57\times58.70=\mathbf{56.44}$$

**Time 2 years (not vested)**

- **B:** continuation $30.94$; value $0.95\times30.94=\mathbf{29.39}$. Although $S=61.14>K$, the option **cannot** be exercised.
- **C:** continuation $4.90$; value $0.95\times4.90=\mathbf{4.65}$.

**Time 0**

$$0.95\times e^{-0.1}(0.5158\times29.39+0.4842\times4.65)=0.95\times15.76=\mathbf{\$14.97}$$

A regular option on the same tree is worth **\$17.98**, so the ESO features remove about 17% of the value.

### 6.4 Where Does the \$3.01 Discount Come From?

| Specification (same tree) | Value |
|---|---:|
| Regular option | \$17.98 |
| Add 5% exit probability only | \$15.88 |
| Add voluntary exercise as well (Hull's answer) | **\$14.97** |

In this example exits (\$2.10) matter more than voluntary exercise (\$0.91).

### 6.5 A Subtle Timing Point

Hull says employees leave at the *end* of a period, yet Figure 16.1 applies the 95% retention factor at $t=0$ too. In effect 5% leave immediately after the grant. If no one leaves at $t=0$, the value is **\$15.76** rather than \$14.97. This does not alter the method, but it matters for Question 16.10. The effect shrinks as the time step gets smaller.

A second accounting-oriented variant removes *all* pre-vesting forfeiture (at $t=0$ and $t=2$), giving **\$16.59** per option *expected to vest*. Forfeiture is then handled through the option count: $16.59\times0.95^2=14.97$, consistent with the figure.

---

## 7. Section 16.4 — Valuation III: The Hull–White Exercise Multiple Approach

### 7.1 The Model

Estimating exercise probabilities at every node is difficult. Hull and White (*Financial Analysts Journal*, 2004) replace them with a single number.

> **Assumption:** the employee exercises as soon as the option has vested **and** $S\ge MK$, where $M$ is the **exercise multiple**.

### 7.2 Exact Roll-Back Rules

Let $e$ be the annual exit rate, so the exit probability in a step is $1-e^{-e\Delta t}\approx e\Delta t$. For node $j$ at time $i\Delta t$:

**Final nodes:**
$$f_{N,j}=\max(S_{N,j}-K,0)$$

**Before vesting** ($i\Delta t<v$): exit means forfeiture, value 0.
$$f_{i,j}=e^{-e\Delta t}\,f_{\text{cont}}$$

**After vesting, $S_{i,j}\ge MK$:** voluntary exercise.
$$f_{i,j}=S_{i,j}-K$$

**After vesting, $S_{i,j}<MK$:** continue unless the employee leaves.
$$f_{i,j}=e^{-e\Delta t}f_{\text{cont}}+\left(1-e^{-e\Delta t}\right)\max(S_{i,j}-K,0)$$

### 7.3 Practical Points from the Text (pp. 378–379)

- **Place nodes on the barrier.** If $K=\$30$ and $M=1.5$, the tree should have nodes at \$45 (Section 27.6). Otherwise the effective barrier is the next node level above, and convergence is erratic.
- **Estimating $M$.** Average the ratio $S/K$ at exercise from historical data, **excluding** exercises at maturity and those forced by termination.
- **Why $M$ may be easier to estimate than expected life.** Expected life depends heavily on the particular *path* the stock took. In a bull market the barrier is hit early and measured lives are short; in a bear market they are long. $M$ describes behavior directly.

### 7.4 By-Hand Illustration on Hull's Four-Step Tree

Use Example 16.2's tree and 5% exit probabilities, but replace the voluntary probabilities with $M=2$, so the barrier is $MK=\$80$. (The tree has no node at \$80, so this shows the mechanics, not an accurate price.)

| Node | $S$ | Rule | Value |
|---|---:|---|---:|
| G | 142.83 | $\ge80$: exercise | 102.83 |
| H | 61.14 | $0.05(21.14)+0.95(24.95)$ | 24.75 |
| D | 93.45 | $\ge80$: exercise | 53.45 |
| E | 40.00 | $0.95\times11.55$ | 10.98 |
| B | 61.14 | unvested: $0.95\times29.75$ | 28.27 |
| C | 26.17 | unvested: $0.95\times5.12$ | 4.87 |
| **A** | **40.00** | unvested: $0.95\times15.32$ | **14.56** |

### 7.5 Converged Values and Comparison with BSM

Same base case: $S_0=K=40$, $r=5\%$, $\sigma=30\%$, $T=8$, $v=3$, continuous exit rate $e=5\%$ per year (twice Example 16.2's rate). Trinomial tree, 800 steps, nodes on the barrier.

**No dividends** (8-year BSM value: \$18.68)

| $M$ | Value incl. pre-vest forfeiture | Value given vesting | Life given vesting | BSM at that life |
|---:|---:|---:|---:|---:|
| 1.2 | 10.60 | 12.32 | 4.71 | 13.91 |
| 1.5 | 12.11 | 14.07 | 5.37 | 14.98 |
| 2.0 | 13.55 | 15.75 | 6.16 | 16.17 |
| 2.5 | 14.29 | 16.60 | 6.63 | 16.86 |
| 3.0 | 14.69 | 17.06 | 6.92 | 17.25 |

**Dividend yield 2%** (8-year BSM value: \$14.02)

| $M$ | Value incl. pre-vest forfeiture | Value given vesting | Life given vesting | BSM at that life |
|---:|---:|---:|---:|---:|
| 1.2 | 9.16 | 10.64 | 4.95 | 11.53 |
| 1.5 | 10.42 | 12.10 | 5.61 | 12.17 |
| 2.0 | 11.37 | 13.21 | 6.36 | 12.83 |
| 2.5 | 11.69 | 13.58 | 6.79 | 13.16 |
| 3.0 | 11.78 | 13.69 | 7.03 | 13.35 |

**Reading the tables**

1. The two value columns differ by exactly $e^{-ev}=e^{-0.15}=0.861$. For $M=2$: $15.745\times0.861=13.55$.
2. With **no dividends**, BSM at the expected life *overstates*, by \$1.59 at $M=1.2$ but only \$0.19 at $M=3$.
3. With a **2% yield** and $M\ge2$, BSM at the expected life *understates*. There is no fixed bias.
4. "Life" is the *risk-neutral* expected life. Historical data give a *real-world* one, so the BSM shortcut mixes measures.

### 7.6 Verified Python Implementation

```python
import math

def hull_white_eso(S0, K, r, q, sigma, T, v, e, M, n=800, count_prevest=True):
    """Hull-White (2004)-style ESO value on a trinomial tree with a node on S = M*K.

    count_prevest=True : pre-vesting forfeiture reduces value (Hull's convention)
    count_prevest=False: value per option conditional on vesting (ASC 718 style)
    Returns (option value, risk-neutral expected life).
    """
    dt = T / n
    h = sigma * math.sqrt(3 * dt)
    dist = math.log(M * K / S0)
    assert dist > 0, "needs S0 < M*K"
    h = dist / max(1, round(dist / h))        # put a layer of nodes on the barrier
    nu = (r - q - 0.5 * sigma**2) * dt
    a = (sigma**2 * dt + nu**2) / h**2
    pu, pd = 0.5 * (a + nu / h), 0.5 * (a - nu / h)
    pm, disc = 1 - pu - pd, math.exp(-r * dt)
    assert min(pu, pm, pd) > 0, "increase n"
    leave = 1 - math.exp(-e * dt)             # P(exit in one step)
    S = [S0 * math.exp((j - n) * h) for j in range(2 * n + 1)]
    V = [max(s - K, 0.0) for s in S]
    L = [T] * (2 * n + 1)
    for i in range(n - 1, -1, -1):
        t, newV, newL = i * dt, [], []
        for j in range(2 * i + 1):            # node j at step i has S index j + (n - i)
            s = S[j + n - i]
            cont = disc * (pd * V[j] + pm * V[j + 1] + pu * V[j + 2])
            life = pd * L[j] + pm * L[j + 1] + pu * L[j + 2]
            if t < v - 1e-12:                 # not vested: exit => forfeiture
                x = leave if count_prevest else 0.0
                newV.append((1 - x) * cont)
                newL.append((1 - x) * life + x * t)
            elif s >= M * K * (1 - 1e-12):    # voluntary exercise barrier
                newV.append(s - K)
                newL.append(t)
            else:                             # vested: exit => max(S-K, 0)
                newV.append((1 - leave) * cont + leave * max(s - K, 0.0))
                newL.append((1 - leave) * life + leave * t)
        V, L = newV, newL
    return V[0], L[0]

if __name__ == "__main__":
    for M in (1.2, 1.5, 2.0, 2.5, 3.0):
        print(M, hull_white_eso(40, 40, 0.05, 0.0, 0.30, 8, 3, 0.05, M))
    print(hull_white_eso(40, 40, 0.05, 0.0, 0.30, 8, 3, 0.05, 2.0, count_prevest=False))
```

Output for $M=1.2$ to $3.0$: 10.602, 12.106, 13.552, 14.287, 14.687; the final line gives 15.745.

---

## 8. Section 16.4 — Valuation IV: Market-Based Approaches & Dilution

### 8.1 Let the Market Price the Options

| | **Cisco (2006)** | **Zions Bancorp (2007)** |
|---|---|---|
| **Instrument** | Options with the *exact terms* of its ESOs, sold to institutions | Securities paying what employees *actually realize* |
| **SEC response** | **Rejected:** range of investors too narrow | **Approved** (announced October 2007) |
| **Later use** | — | Not used to any great extent |

**Zions' payoff mirroring (Hull's example).** Strike \$40:

| Employees exercising | When | Stock price | Security payoff |
|---|---|---:|---|
| 1% | Year 5 | \$60 | 1% of the holding pays \$20 |
| 2% | Year 6 | \$65 | 2% of the holding pays \$25 |
| … | … | … | … |

**Why Zions' design is better.** An institution holding Cisco's options would exercise *optimally*, or hedge and hold. Zions' investors receive payoffs driven by *employee* behavior, which is what determines the company's cost.

### 8.2 The Dutch Auction

1. Bidders submit a price and quantity.
2. Rank bids from highest to lowest.
3. The **clearing price** is the highest bid at which cumulative demand meets or exceeds the supply.
4. Everyone above it is filled in full **at the clearing price**; the clearing bidder gets the remainder.

Question 16.7 works through a complete example.

### 8.3 Dilution: The Efficient-Market Argument

Exercise forces the company to sell new shares below market price, so existing holders are diluted. It is natural to assume that this occurs at exercise. **It does not.** The stock price falls when the market *first learns* of the grant, because it anticipates the possible exercise.

> **Rule:** If the valuation uses the stock price observed *after* the grant is known or anticipated, make **no further dilution adjustment**.

**Business Snapshot 15.3.** A company has 100,000 shares at \$50 and surprises the market by granting 100,000 options with $K=\$50$. If the price falls to \$45, the dilution cost is \$5 per share, or \$500,000, *paid immediately*. Three years later the stock is at \$100 and all options are exercised.

- *Wrong:* the price falls to $(100{,}000\times100+100{,}000\times50)/200{,}000=\$75$ and each option pays \$25.
- *Right:* the \$100 price already anticipates exercise, so each option pays **\$50**.

### 8.4 Costing a Grant That Will Surprise the Market

For European-style exercise at $T$, with $N$ shares and $m$ new options, no offsetting benefits, and $S_T$ the price *had there been no grant*:

$$\text{Price after exercise}=\frac{NS_T+mK}{N+m}$$

$$\text{Payoff per option}=\frac{NS_T+mK}{N+m}-K=\frac{N}{N+m}\,(S_T-K)$$

Hence

$$W=\frac{N}{N+m}\,c(S_0,K),\qquad\text{price drop per share}=\frac{mW}{N}=\frac{m}{N+m}\,c(S_0,K)$$

**Example 15.7 (used in Section 16.4).** $N=1{,}000{,}000$; $m=200{,}000$; $S_0=\$40$; $K=\$60$; $T=5$; $r=3\%$; $\sigma=30\%$.

- Regular call: $c=\$7.04$
- Per option: $W=\dfrac{1{,}000{,}000}{1{,}200{,}000}\times7.04=\$5.87$
- Total cost: $200{,}000\times5.87=\$1.17$ million
- Expected price: $40-1.17=\$38.83$

The cost should be weighed against benefits such as lower regular pay and less turnover. If the benefits exceed the cost, the price can *rise* on the announcement.

---

## 9. Section 16.5 — The Backdating Scandal

### 9.1 What Backdating Is

**Backdating** marks a document with a date earlier than the current date.

**Hull's example (p. 380).** On April 30 the stock is \$50 and the board decides to grant ATM options. On April 3 it was \$42. The company pretends the grant was made on April 3 with $K=\$42$.

- **Legal** if the options are reported as **\$8 in the money**, granted on April 30.
- **Illegal** if reported as at the money and granted on April 3. Shareholders are misled about the cost.

**How large is the misstatement?** Illustrative assumptions: expected life 6 years, $\sigma=40\%$, $r=5\%$, no dividends.

| Description | $S$ | $K$ | Fair value |
|---|---:|---:|---:|
| As falsely reported (April 3, ATM) | 42 | 42 | \$19.76 |
| **True economics (April 30)** | 50 | 42 | **\$26.26** |
| Honest ATM grant (April 30) | 50 | 50 | \$23.53 |

Fair value is understated by \$6.50 per option. Under the old intrinsic-value rules, a charge of \$8 per option was reported as **zero**.

### 9.2 Related Practices

| Practice | What happens | False documents? |
|---|---|---|
| **Backdating** | Choose a past date with hindsight | **Yes** |
| **Spring-loading** | Grant genuinely made just *before* expected good news | No, but uses inside information |
| **Bullet-dodging** | Grant genuinely delayed until *after* bad news | No, but uses inside information |

Hull does not use the last two names, but he raises the idea: patterns might be explained by "choosing grant dates after bad news or before good news". **[Practitioner]** Spring-loading has drawn renewed scrutiny; SEC Staff Accounting Bulletin 120 (2021) says companies should consider whether the grant-date price needs adjusting for material nonpublic information.

### 9.3 The Statistical Detective Work

| Study | Finding |
|---|---|
| **Yermack (1997)** | Prices tend to *increase after* reported grant dates |
| **Lie (2005)** | Prices also tend to *decrease before* them. Reported dates (1993–2002) were at a low point: on average below each of the 30 days before and after |
| **Heron & Lie (2007)** | After the August 2002 reporting rule the pattern changed dramatically, especially for firms that complied |

```
 Average abnormal          Before Aug 2002             After (timely filers)
 stock price
        \                     /
         \                   /
          \                 /                  ____________|____________
           \               /
            \_____   _____/
                  \ /
                   |
              reported grant date                     reported grant date
```

**Why Heron and Lie is the decisive test.** Spring-loading and bullet-dodging remain feasible under a two-day reporting rule; backdating by weeks does not. Since the "V" largely vanished, backdating, not clever timing, was the main explanation.

**The rule.** In August 2002, following Section 403 of the Sarbanes–Oxley Act, the SEC required option grants to be reported (on Form 4) within **two business days**. Previously, reporting could lag far behind the grant, leaving room for hindsight.

### 9.4 How Valuable Is Hindsight?

Choosing the lowest price from today and the previous $n$ trading days is a **lookback** privilege. Simulated average discount of the chosen strike relative to today's price ($r=5\%$ drift, 400,000 paths):

| Volatility | 10 days | 20 days | 30 days |
|---:|---:|---:|---:|
| 30% | 3.7% | 5.5% | 6.8% |
| 40% | 4.8% | 7.0% | 8.7% |
| 60% | 6.8% | 10.0% | 12.2% |

A "one-month" tolerance (about 20 trading days), which many companies apparently thought acceptable, gives a 40%-volatility stock an average 7% strike discount. The benefit rises with volatility.

### 9.5 Consequences

- Tens, maybe hundreds, of companies appear to have been involved. Some CEOs resigned.
- **Gregory Reyes (Brocade)** was, in August 2007, the first CEO tried for backdating. He allegedly told a human resources employee, *"It is not illegal if you do not get caught."* In June 2010 he was sentenced to **18 months in prison** and fined **\$15 million**. (Hull omits the intermediate step: his 2007 conviction was overturned on appeal and he was convicted again at a 2010 retrial.)
- **McAfee** announced in December 2007 that it would restate 1995–2005 earnings by **\$137.4 million**. In 2006 it had set aside **\$13.8 million** for lawsuits.

---

## 10. Advanced Quantitative & Practitioner Extensions

### 10.1 The Continuous-Time ESO Problem: Free Boundary vs. Behavioral Barrier

#### 10.1.1 Model

Under the risk-neutral measure $dS=(r-q)S\,dt+\sigma S\,dz$. The employee leaves at the first jump of an independent Poisson process with intensity $\lambda_e$, treated as unpriced. Define

$$\mathcal{L}V=\tfrac12\sigma^2S^2V_{SS}+(r-q)SV_S-rV$$

**Vested region, $v\le t<T$, $0<S<MK$:**

$$V_t+\mathcal{L}V+\lambda_e\left[(S-K)^+-V\right]=0$$

$$V(MK,t)=(M-1)K,\qquad V(0,t)=0,\qquad V(S,T)=(S-K)^+$$

For $S\ge MK$ the option has been exercised: $V=S-K$.

**Unvested region, $0\le t<v$, all $S>0$:**

$$V_t+\mathcal{L}V-\lambda_eV=0$$

The exit payoff is now 0 and there is **no upper barrier**. The regions are joined by continuity in time, $V(S,v^-)=V(S,v^+)$, where $V(S,v^+)=S-K$ for $S\ge MK$.

**Interpretation.** Leaving adds $\lambda_e$ to the discount rate. After vesting it also adds a source term $\lambda_e(S-K)^+$, mathematically like a "recovery value" in a credit model. The pre-vesting equation integrates immediately:

$$V(S_0,0)=e^{-\lambda_ev}\,e^{-rv}\,\hat E\left[V(S_v,v)\right]$$

This is why the two value columns in Section 7.5 differ by exactly $e^{-\lambda_ev}$.

#### 10.1.2 Rational Boundary vs. Behavioral Barrier

A value-maximizing holder solves the obstacle problem

$$\max\left\{V_t+\mathcal{L}V+\lambda_e[(S-K)^+-V],\ (S-K)-V\right\}=0$$

| | **Rational $S^*(t)$** | **Behavioral $MK$** |
|---|---|---|
| Determined by | Solution of the problem | Imposed from data |
| Shape | Falls as $t\to T$ | Constant |
| Smooth pasting ($V_S=1$) | **Yes** | **No**, there is generally a kink |
| $q=0$ | $S^*=\infty$ | Finite |

**Where can rational exercise occur?** For $S>K$, substitute $V=S-K$: the $\lambda_e$ term vanishes and

$$\mathcal{L}(S-K)=rK-qS$$

While this is positive, waiting is better. So rational exercise requires $S\ge rK/q$ (and $S>K$). With $q=0$ the condition is never met.

Approximate rational boundary $S^*(t)/K$ for $r=5\%$, $\sigma=30\%$, $T=8$, $\lambda_e=0$ (accurate to within a few percent because of node spacing):

| $t$ | 0 | 4 | 6 | 7.2 | Limit as $t\to T$: $\max(1,r/q)$ |
|---|---:|---:|---:|---:|---:|
| $q=2\%$ | 4.2 | 3.7 | 3.3 | 3.0 | 2.50 |
| $q=4\%$ | 2.6 | 2.4 | 2.1 | 1.7 | 1.25 |

Exercise at two times the strike with a 2% yield is therefore far too early for a tradable option.

#### 10.1.3 Proposition: With $q=0$, Every Friction Lowers Value

*If $q=0$, ESO value is increasing in $M$, decreasing in $\lambda_e$, and never exceeds the BSM value for the full life $T$.*

**Proof.** $e^{-rt}(S_t-K)^+$ is a **submartingale** under the risk-neutral measure. Indeed, for $s<t$, conditional Jensen gives

$$\hat E_s\!\left[e^{-rt}(S_t-K)^+\right]\ge\left(e^{-rs}S_s-Ke^{-rt}\right)^+\ge e^{-rs}(S_s-K)^+$$

By optional sampling, for bounded stopping times $\tau_1\le\tau_2$, exercising at $\tau_2$ is worth at least as much as exercising at $\tau_1$. A higher $M$ delays the barrier time. A lower $\lambda_e$, coupling the exit times, delays exits; before vesting it also replaces a zero payoff with a non-negative one. Finally, $\tau\le T$ gives the BSM bound. $\blacksquare$

With $q>0$ the submartingale property fails and the ranking can reverse. In the base case with $q=2\%$ and $e=5\%$, $M=3$ gives \$11.78 but *never* exercising voluntarily gives \$11.64.

#### 10.1.4 A Semi-Closed Form to Test Your Code

Without voluntary exercise ($M=\infty$), exit is independent of $S$, so

$$V=e^{-\lambda_eT}c(T)+\int_v^T\lambda_ee^{-\lambda_et}c(t)\,dt$$

where $c(t)$ is BSM with maturity $t$. For the base case with $q=0$:

| $\lambda_e$ | Formula | Trinomial tree (1,600 steps) |
|---:|---:|---:|
| 2.5% | 16.924 | 16.922 |
| 5% | 15.351 | 15.349 |
| 10% | 12.678 | 12.675 |

With the barrier present, a Crank–Nicolson solution of the PDE provides a second check:

| $M$ ($\lambda_e=5\%$, $q=0$) | 1.2 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---:|---:|---:|---:|---:|
| Tree (1,600 steps) | 10.603 | 12.109 | 13.555 | 14.289 | 14.689 |
| PDE | 10.606 | 12.111 | 13.557 | 14.291 | 14.691 |

#### 10.1.5 Formal Algorithm

```
INPUT  S0, K, r, q, sigma, T, v, e, M, n
1. dt = T/n ;  h = ln(MK/S0) / j,  with j chosen so that h is close to sigma*sqrt(3 dt)
2. nu = (r - q - sigma^2/2) dt
   pu, pd = [ (sigma^2 dt + nu^2)/h^2 +/- nu/h ] / 2 ;   pm = 1 - pu - pd
3. Terminal layer: f = max(S - K, 0)
4. FOR i = n-1 down to 0, for every node:
      cont = exp(-r dt) * (pu*f_up + pm*f_mid + pd*f_down)
      IF   i dt < v    :  f = exp(-e dt) * cont                       # exit -> 0
      ELIF S >= M K    :  f = S - K                                   # voluntary
      ELSE             :  f = exp(-e dt)*cont + (1-exp(-e dt))*max(S-K,0)
5. RETURN f at the root
```

Section 7.6 is this algorithm in Python. Observed convergence for $M=2$, $e=5\%$: 13.539 (200 steps), 13.547 (400), 13.552 (800), 13.555 (1,600), 13.556 (3,200).

### 10.2 Utility-Based Valuation: *Why* Executives Exercise Early

Hull and White take $M$ as given. Huddart (1994), Kulatilaka and Marcus (1994), Carpenter (1998) and Hall and Murphy (2002) study it with risk-averse executives.

#### 10.2.1 One-Period Intuition

An executive with utility $U(w)=-1/w$ (CRRA, $\gamma=2$) has \$20 cash and one vested option with $K=\$40$. The stock is \$80 and pays no dividends. One year remains, with $r=5\%$, $u=1.35$, $d=1/u$ and expected stock return 10%, so real-world $P(\text{up})=0.598$ and risk-neutral $p=0.510$.

| Choice | Year-end wealth | Certainty equivalent |
|---|---|---:|
| **Exercise now** and invest \$60 | \$63.08 for sure | **\$63.08** |
| **Wait** | \$89.03 (up) or \$40.28 (down) | $\left[\dfrac{0.598}{89.03}+\dfrac{0.402}{40.28}\right]^{-1}=\$59.90$ |

The executive exercises. Yet the option's risk-neutral value alive is

$$e^{-0.05}\left[0.510(68.00)+0.490(19.26)\right]=\$41.95>\$40$$

A diversified holder would wait. To this executive, keeping the option is equivalent to only \$36.98 of cash today. **Exercise is individually rational although it destroys \$1.95 of option value.**

#### 10.2.2 CARA Indifference Pricing: Derivation

Assume the executive

- has utility $-e^{-aw}$ of wealth at $T$, with cash earning $r$;
- holds $n_o$ identical options, exercised as a block;
- cannot trade the company's stock, but can trade a market portfolio with correlation $\rho$ to it. The stock is fairly priced for its *systematic* risk (CAPM) and pays no dividends.

Let $p(S,t)$ be the subjective value per option and $\theta=an_o$. First take $\rho=0$, so that $\mu=r$. Try the value function

$$J=-\exp\left\{-a\,e^{r(T-t)}\left[w+n_op(S,t)\right]\right\}$$

Write $\Gamma=ae^{r(T-t)}$ and $\phi=\Gamma(w+n_op)$. Then $dJ=e^{-\phi}\left(d\phi-\tfrac12(d\phi)^2\right)$. In the continuation region $J$ must be a martingale, so the drift of $\phi$ must equal half its variance rate. Using $\Gamma'=-r\Gamma$ and $dw=rw\,dt$, the terms in $w$ cancel, leaving

$$p_t+rSp_S+\tfrac12\sigma^2S^2p_{SS}-rp-\tfrac12\theta e^{r(T-t)}\sigma^2S^2p_S^2=0$$

With $\rho\ne0$, hedging in the market portfolio removes the systematic part of the variance and the CAPM premium together:

$$\boxed{\,p_t+rSp_S+\tfrac12\sigma^2S^2p_{SS}-rp-\underbrace{\tfrac12\theta e^{r(T-t)}(1-\rho^2)\sigma^2S^2p_S^2}_{\text{penalty for unhedgeable risk}}=0\,}$$

with $p\ge S-K$ after vesting.

**Three conclusions**

1. This is the BSM equation **minus a non-negative penalty**. Subjective value is therefore below risk-neutral value whenever $\theta>0$ and $|\rho|<1$.
2. The penalty is **quadratic in delta**. It is worst for deep in-the-money options, which is where early exercise occurs.
3. It scales with $\theta=an_o$: more options, or more risk aversion, means a lower value *per option*.

#### 10.2.3 A Lower Bound on the Exercise Threshold

Substitute $p=S-K$. Exercise cannot be optimal while the left-hand side is positive, that is, while

$$rK>\tfrac12\theta e^{r(T-t)}(1-\rho^2)\sigma^2S^2$$

Exercise therefore requires

$$\frac{S}{K}\ \ge\ \frac1K\sqrt{\frac{2rK}{\theta e^{r(T-t)}(1-\rho^2)\sigma^2}}$$

The trade-off is **interest saved on the strike vs. compensation for idiosyncratic risk**. The actual threshold is higher because the option also carries insurance value. As $\theta\to0$ it goes to infinity, recovering "never exercise early".

**Numerical solution** ($S_0=K=40$, $r=5\%$, $\sigma=30\%$, $T=8$, $v=3$, $q=0$, no exits). "Shareholder cost" is the risk-neutral value given the executive's exercise policy.

| $\theta$ | $\rho$ | Subjective value | Shareholder cost | Threshold $S/K$ at $t=3$ | at $t=5$ | at $t=7$ | Lower bound at $t=3$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | – | 18.68 | 18.68 | ∞ | ∞ | ∞ | ∞ |
| 0.005 | 0 | 15.5 | 17.8 | 3.2 | 3.0 | 2.7 | 2.08 |
| 0.01 | 0 | 13.8 | 17.0 | 2.5 | 2.3 | 2.0 | 1.47 |
| 0.02 | 0 | 11.7 | 16.1 | 2.0 | 1.9 | 1.7 | 1.04 |
| 0.05 | 0 | 8.3 | 14.6 | 1.6 | 1.5 | 1.4 | below 1 |
| 0.02 | 0.5 | 12.6 | 16.5 | 2.2 | 2.1 | 1.8 | 1.20 |

A higher market correlation means less unhedgeable risk, hence higher value and later exercise. Thresholds of 2 to 3 arise naturally, comparable to the average multiples of a little over 2 to just under 3 that empirical studies such as Huddart–Lang and Carpenter are usually cited for.

#### 10.2.4 CRRA: The Hall–Murphy Setting

Same option, per option held. The executive has cash $C$ and $m_s$ shares locked up until year 8. Option proceeds go into the risk-free asset. The stock's expected return is $\mu$. Binomial tree, 400 steps.

| $\gamma$ | $C$, $m_s$ | $\mu$ | Subjective value | Shareholder cost | Ratio | Threshold at $t=3$ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | \$20, 0.5 | 10% | 16.74 | 18.49 | 91% | 5.7 |
| 2 | \$20, 0.5 | 10% | 9.74 | 15.40 | 63% | 1.79 |
| 3 | \$20, 0.5 | 10% | 6.36 | 14.07 | 45% | 1.47 |
| 5 | \$20, 0.5 | 10% | 3.14 | 12.88 | 24% | 1.25 |
| 3 | \$5, 1.0 | 10% | 2.33 | 12.71 | 18% | 1.24 |
| 2 | \$20, 0.5 | 5% | 6.29 | 14.24 | 44% | 1.49 |
| 2 | \$60, 0 | 10% | **20.07** | 18.32 | **110%** | 4.42 |

**Lessons**

- **Undiversified executives heavily discount their options.** With $\gamma=3$ and a balanced holding, \$14.07 of shareholder cost delivers \$6.36 of perceived value. Options are then an expensive way to pay people, justified only by incentive, retention or cash-conservation benefits.
- **Greater concentration lowers both the value and $M$.**
- **"Subjective value < cost" is not a universal theorem.** In the last row the executive is rich in cash, holds no stock and, in this model, has no other access to the equity premium. The option supplies wanted exposure, so subjective value exceeds cost. The inequality is guaranteed in the Section 10.2.2 setting, where the executive can trade the market and earns no premium for idiosyncratic risk.
- **Link to Hull–White:** thresholds fall over time but fairly gently, so a constant $M$ is a reasonable approximation. Carpenter (1998) found that a simple model with an exogenous stopping rate performed about as well as a utility-maximizing one, which supports the reduced-form approach.

### 10.3 Dilution-Adjusted Valuation & Fixed-Point Iteration

#### 10.3.1 When Is It Needed?

| Stock price available | Treatment |
|---|---|
| **After** the grant is known or anticipated | Use it directly; no adjustment |
| **Before** a surprise grant | $W=\dfrac{N}{N+m}c(S_0,K)$; closed form |
| Post-grant price, but modeling *total* equity-plus-option value as lognormal | **Fixed-point problem** |

#### 10.3.2 The Fixed Point

Let $S'$ be the observed post-grant price, $\alpha=m/N$, and $A=S'+\alpha W$ the equity-plus-option value per share, assumed lognormal with volatility $\sigma_A$. Then

$$W=\frac{1}{1+\alpha}\,c\left(S'+\alpha W,\,K,\,\sigma_A\right)$$

$W$ appears on both sides. Iterate $W_{k+1}=g(W_k)$. Because

$$0<g'(W)=\frac{\alpha}{1+\alpha}N(d_1)<1$$

$g$ is a contraction: the solution is unique and the iteration always converges.

**Check with Example 15.7.** Start from the *post*-announcement price $S'=\$38.8266$, with $\alpha=0.2$, $\sigma_A=30\%$ and $W_0=0$:

| Iteration | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| $W_k$ | 5.4043 | 5.8298 | 5.8639 | 5.8666 | 5.8668 |

It converges to **\$5.8669**, the \$5.87 obtained directly from the pre-announcement price. The two methods are consistent.

#### 10.3.3 Reconciling with "Make No Adjustment"

Plain BSM at $S'=38.83$ with $\sigma=30\%$ gives \$6.49, not \$5.87. Is Hull's rule wrong? No. The *equity* volatility is not 30% after the grant. Options absorb part of the asset risk:

$$\sigma_S=\sigma_A\,\frac{A}{S'}\left(1-\alpha\,\frac{\partial W}{\partial A}\right)=28.4\%$$

Using the observable $S'$ **and** its own volatility gives BSM $=\$5.94$, within about 1.3% of \$5.87. The small residual arises because equity volatility is not constant in this model.

For ATM grants ($S_0=K=40$, $r=5\%$, $\sigma_A=30\%$, 6-year life):

| $m/N$ | Exact $W$ | Post-grant price $S'$ | $\sigma_S$ | BSM$(S',\sigma_S)$ | BSM$(S',30\%)$ |
|---:|---:|---:|---:|---:|---:|
| 2% | 15.63 | 39.69 | 29.8% | 15.63 | 15.70 |
| 5% | 15.18 | 39.24 | 29.4% | 15.19 | 15.35 |
| 10% | 14.49 | 38.55 | 28.9% | 14.51 | 14.82 |
| 20% | 13.29 | 37.34 | 28.0% | 13.31 | 13.90 |

**Conclusion:** with observable, post-grant market inputs, Hull's rule is accurate even for very large grants.

#### 10.3.4 A Second Fixed Point: Strike Set at the Post-Announcement Price

If the strike will equal the price *after* the market reacts, then $K=S'$ and $S'$ depends on $W(K)$. For $m/N=10\%$, iterate

$$S'=40-0.1\,W,\qquad W=\frac{c(40,\,K=S')}{1.1}$$

The iterations 14.493, 15.007, 15.025, 15.026 converge to $W=\$15.03$ and $K=S'=\$38.50$.

### 10.4 Performance-Vesting & Market-Condition Awards

#### 10.4.1 The Accounting Classification

| Condition | Example | In grant-date fair value? | If not satisfied |
|---|---|---|---|
| **Service** | Stay three years | **No**; adjusts the number expected to vest | Expense reversed |
| **Performance** | Cumulative EBITDA above target | **No**; expense recognized only while achievement is *probable*, with true-ups | Expense reversed |
| **Market** | TSR above an index; stock above \$60 | **Yes**, usually by Monte Carlo | Expense **not** reversed if the service is rendered |

**Why the difference?** A market condition depends on stock prices, which a risk-neutral model can price jointly with the payoff. EBITDA is not a traded price and has no comparable risk-neutral distribution, so the uncertainty goes into the *count*. Either way, vesting risk is counted once. IFRS 2 follows the same broad split.

#### 10.4.2 Relative-TSR Hurdle

**Setup.** $S_0=K=\$40$, $\sigma_S=30\%$, index volatility 20%, $\rho=0.5$, $r=5\%$, no dividends. The award vests after 3 years only if the stock's return beats the index's.

**(a) An RSU with this hurdle** has a closed form. Changing to the stock numeraire:

$$V=S_0\,N\!\left(\tfrac12\hat\sigma\sqrt{T_1}\right),\qquad\hat\sigma=\sqrt{\sigma_S^2+\sigma_I^2-2\rho\sigma_S\sigma_I}=26.46\%$$

$$V=40\,N(0.2291)=\mathbf{\$23.62}\qquad(\text{Monte Carlo: }23.63\pm0.01)$$

> **Trap:** the risk-neutral vesting probability is 43.5%, but the value is *not* $0.435\times40=\$17.40$. Vesting occurs precisely when the stock is high, so probability and payoff cannot be multiplied.

**(b) An option with this hurdle**, valued with a 6-year expected life:

| Method | Value |
|---|---:|
| No hurdle (BSM, 6 years) | \$15.94 |
| With hurdle, Monte Carlo (1 million antithetic pairs) | $\$11.83\pm0.01$ |
| With hurdle, one-dimensional quadrature | \$11.82 |

The hurdle removes 26% of the value, much less than the 56% risk-neutral probability of missing it, for the same reason.

**Algorithm:**

```
FOR each path:
   draw correlated normals (z1, z2)
   S3 = S0 exp[(r - sigS^2/2)*3 + sigS*sqrt(3)*z1] ;  I3 similarly with z2
   IF S3/S0 > I3/I0 :  payoff value at year 3 = BSM(S3, K, r, sigS, remaining 3 years)
   ELSE             :  0
fair value = exp(-3r) * average
```

Using BSM at year 3 rather than simulating to year 6 is a conditional Monte Carlo step that reduces variance.

**(c) An absolute hurdle:** the option pays only if $S_6\ge\$60$. This is a gap call:

$$V=S_0N(d_2'+\sigma\sqrt T)-Ke^{-rT}N(d_2'),\qquad d_2'=\frac{\ln(S_0/60)+(r-\sigma^2/2)T}{\sigma\sqrt T}$$

giving **\$14.51**. This is only 9% below \$15.94, although the risk-neutral probability of vesting is just 30.5%. The lost payoffs, between \$40 and \$60, are the small ones.

**(d) A percentile-ranked performance share unit (PSU).** The payout depends on the TSR rank against 19 peers over 3 years: 0% below the 25th percentile; 50% rising to 100% between the 25th and 50th; 100% rising to a 200% cap at the 75th. All volatilities are 30% and all pairwise correlations 0.4. Simulation with 200,000 paths gives $\mathbf{\$53.26\pm0.13}$ per target share, or **133% of the stock price**. Multiplying the average payout (106.3%) by \$40 would give only \$42.53. Payout and stock price are positively correlated, so TSR-based PSUs typically carry fair values above the share price.

#### 10.4.3 Expense Mechanics

**Service condition.** 100,000 options with fair value \$15.94 and three-year cliff vesting. The estimate of options that will vest is 90,000 after year 1, 85,000 after year 2, and 80,000 actually vest.

| Year | Cumulative expense | Charge for the year |
|---:|---|---:|
| 1 | $\tfrac13\times90{,}000\times15.94=478{,}200$ | \$478,200 |
| 2 | $\tfrac23\times85{,}000\times15.94=903{,}267$ | \$425,067 |
| 3 | $80{,}000\times15.94=1{,}275{,}200$ | \$371,933 |

**Same grant, no employee turnover, hurdle missed:**

| Hurdle type | Fair value used | Total expense |
|---|---:|---:|
| Market (relative TSR) | \$11.82 | **\$1,182,000**, even though nothing vests |
| Performance (EBITDA) | \$15.94 | **\$0** after reversal |

*(U.S. rules also let companies account for forfeitures as they occur rather than estimating them. These illustrations show principles, not accounting advice.)*

### 10.5 Model Selection Guide

| Situation | Suggested approach |
|---|---|
| Plain ATM grants, reasonable history | BSM with expected life; test sensitivity to $L$ and $\sigma$ |
| Significant dividends, long lives, or good exercise data | Hull–White tree with estimated $e$ and $M$ |
| Rich data on exercise by moneyness and time | Tree with node-specific probabilities (Example 16.2) |
| Relative or absolute TSR hurdles | Monte Carlo |
| Large surprise grant | $N/(N+m)$ adjustment |
| Designing pay, not reporting it | Utility-based subjective value alongside shareholder cost |

---

## 11. Complete Worked Solutions to All Practice Questions (16.1–16.12)

Questions are paraphrased closely from pp. 382–383. Numerical answers were computed with unrounded intermediate values.

---

### Question 16.1
**Problem:** "Stock option grants are good because they motivate executives to act in the best interests of shareholders." Discuss.

**Solution:** The statement is partly true but too strong.

**For:**
- Executives gain when the stock price rises, as shareholders do.
- For start-ups, options conserve cash and motivate employees to work long hours for a shared success.
- Vesting encourages employees to stay.

**Against:**
1. **Asymmetric payoff.** If the stock falls, shareholders lose; option holders merely fail to gain.
2. **Risk-taking.** Option value rises with volatility, so executives may take risks shareholders would not want, especially with out-of-the-money options.
3. **Short-termism.** The focus can shift to the price around exercise dates rather than long-term performance.
4. **Manipulation.** Executives may time news, move earnings between quarters, or depress the price before a grant.
5. **Repricing** removes the penalty for poor performance.
6. **Rewards for luck.** A rising market lifts most stocks, including underperformers.
7. **Distraction.** Senior management may spend too much time thinking about compensation.

**Conclusion:** options align interests on the *upside* only. RSUs give symmetric exposure, and indexed options remove the reward for general market moves.

---

### Question 16.2
**Problem:** "Granting stock options to executives is like allowing a professional footballer to bet on the outcome of games." Discuss.

**Solution:**

**Where the analogy works.** Both people can influence the outcome on which their payoff depends, and both have inside information. A footballer allowed to bet might play to win the bet, not to serve the team. Similarly, an executive can influence announcements, the timing of earnings and the riskiness of projects, and may act to maximize option payoffs.

**Where it breaks down.**
- A footballer could bet on their team to **lose**, a direct conflict. A call option pays only if the stock price *rises*, so it resembles a bet on one's own team to **win**, which is broadly what shareholders want.
- The better comparison is a *free* bet to win: the footballer gains from a win and loses nothing from a defeat. That could encourage reckless tactics, just as options can encourage excessive risk.
- One case *does* resemble betting to lose: just before an at-the-money grant, the executive benefits from a **lower** price.

**Conclusion:** the analogy correctly identifies the conflict created by control plus private information, but overstates it because the bet is normally in the shareholders' direction. Notice periods for trading and symmetric instruments such as RSUs reduce the problem.

---

### Question 16.3
**Problem:** How would the benefits of backdating be reduced if a stock option grant had to be revalued at the end of each quarter?

**Solution:** Backdating pays because the grant-date value is *measured once*. A false date understates that value permanently.

With quarterly revaluation the understatement would be corrected quickly. At the first quarter-end the option is valued using the *true* current stock price and actual strike, and the change goes through income.

**Illustration** (Section 9.1 assumptions: 6-year life, $\sigma=40\%$, $r=5\%$). The grant is reported at \$19.76 when its true value is \$26.26. If the stock remains near \$50, the next revaluation raises the value to about \$26 (ignoring the small time decay) and the missing \$6.50 per option is charged almost immediately.

Over the option's life the cumulative charge equals the payoff $\max(S_\tau-K,0)$, whatever was reported initially (Section 4.4). A lower strike therefore leads to a *higher* cumulative expense.

**Conclusion:** backdating would still give executives a lower strike, but the cost could no longer be hidden, except briefly between the grant and the next quarter-end. The accounting benefit largely disappears, and detection becomes more likely.

---

### Question 16.4
**Problem:** Explain how you would do an analysis similar to that of Yermack and Lie to determine whether backdating was happening.

**Solution:** Conduct an **event study** centered on reported grant dates.

1. **Collect data.** Reported grant dates for many companies, plus daily returns for the stocks and a market index. Exclude or separate *scheduled* grants (such as the same date each year), which cannot easily be backdated and form a natural control group.
2. **Set the event window.** Day 0 is the reported grant date; use days $-30$ to $+30$.
3. **Compute abnormal returns,** removing market moves:
$$AR_{i,t}=R_{i,t}-(\hat\alpha_i+\hat\beta_iR_{m,t})$$
4. **Average across grants and cumulate:**
$$\overline{AR}_t=\frac1n\sum_iAR_{i,t},\qquad CAR_t=\sum_{s=-30}^{t}\overline{AR}_s$$
5. **Look for a "V".** Under the null of no manipulation there should be no pattern. Backdating predicts negative abnormal returns *before* day 0 (Lie) and positive ones *after* it (Yermack).
6. **Test significance.** Use $t$-tests on $CAR(-30,-1)$ and $CAR(+1,+30)$, allowing for clustering of dates.
7. **Add a rank test.** If dates are unrelated to prices, day 0 should be the lowest price in a 21-day window about $1/21=4.8\%$ of the time. Finding 20 of 100 grants at the low, against about 4.8 expected, gives
$$z=\frac{20-4.76}{\sqrt{100\times\frac1{21}\times\frac{20}{21}}}=7.2$$
The exact binomial probability of 20 or more is about $5\times10^{-8}$. (The 1/21 null is approximate, because random-walk lows occur more often near the *ends* of a window than the middle. That makes the test conservative.)
8. **Distinguish backdating from timing.** Following Heron and Lie, compare results before and after the **August 2002** two-day reporting rule, and between timely and late filers. If the pattern vanishes when dates cannot be chosen retrospectively, backdating was the cause; spring-loading would survive.

---

### Question 16.5
**Problem:** On May 31 the stock price is \$70 with 1 million shares outstanding. An executive exercises 100,000 options with a strike of \$50. What is the impact on the stock price?

**Solution:**

**Tempting but wrong:**
$$\frac{1{,}000{,}000\times70+100{,}000\times50}{1{,}100{,}000}=\frac{75{,}000{,}000}{1{,}100{,}000}=\$68.18$$

This treats the exercise as news about options nobody knew existed.

**Correct:** the options were disclosed when granted, and in an efficient market the \$70 price already reflects their expected exercise. **There should be essentially no impact.**

**Balance check.** Suppose the market already carried the options at their exercise value of \$20 each. Total value of shares plus options is $70\text{m}+100{,}000\times20=\$72$ million. After exercise, adding the \$5 million of strike cash:

$$\frac{72+5}{1.1}=\frac{77}{1.1}=\$70.00\ \checkmark$$

**Refinements:** The price could move slightly if the exercise surprises the market. (i) *Early* exercise abandons time value, a small gain to shareholders. (ii) It may be read as a signal that an insider wants to sell. The \$68.18 figure would apply only if the market had known nothing about the options.

**Answer: no material impact; dilution is already in the \$70 price.**

---

### Question 16.6
**Problem:** A company's notes say: "Our executive stock options last 10 years and vest after 4 years. We valued the options granted this year using the Black–Scholes–Merton model with an expected life of 5 years and a volatility of 20%." What does this mean? Discuss the approach.

**Solution:**

**What it means.** The options can be exercised only between years 4 and 10. The company estimates that, on average, they will be exercised or expire after **5 years**. It has used the *European* BSM formula with $T=5$ (not 10) and $\sigma=20\%$. This gives the grant-date fair value for expensing.

**What is reasonable:**
- It is a common approach, accepted under accounting standards.
- Using less than 10 years recognizes that early exercise and departures reduce value. For an ATM option with $S_0=K=100$, $r=5\%$ and no dividends, BSM gives \$29.14 at 5 years against \$45.19 at 10 years.
- The inputs are disclosed, so analysts can test them.

**What is questionable:**
- **No theoretical validity.** A European option maturing at the average exercise time need not have the same value as the ESO.
- **Expected life is hard to estimate.** It depends on the stock's historical path. Here a 1-year change matters: \$25.21 at 4 years, \$32.78 at 6 years.
- **An expected life of 5 years with 4-year vesting** implies exercise very soon after vesting. The company should be able to support this with data.
- **Volatility of 20%** is low for many single stocks. A low estimate reduces the reported expense, so it deserves scrutiny.

**Better alternatives:** a tree with vesting, exit and exercise probabilities (Example 16.2), or the Hull–White exercise multiple model.

---

### Question 16.7
**Problem:** Dutch auction of 10,000 options. Bids: A \$30 for 3,000; B \$33 for 2,500; C \$29 for 5,000; D \$40 for 1,000; E \$22 for 8,000; F \$35 for 6,000. Who buys how many, and at what price?

**Solution:** Rank bids from highest to lowest:

| Rank | Bidder | Bid | Quantity | Cumulative | Allocation |
|---:|---|---:|---:|---:|---:|
| 1 | D | \$40 | 1,000 | 1,000 | **1,000** |
| 2 | F | \$35 | 6,000 | 7,000 | **6,000** |
| 3 | B | \$33 | 2,500 | 9,500 | **2,500** |
| 4 | A | **\$30** | 3,000 | 12,500 | **500** |
| 5 | C | \$29 | 5,000 | 17,500 | 0 |
| 6 | E | \$22 | 8,000 | 25,500 | 0 |

At \$33 cumulative demand is 9,500, not enough. At \$30 it reaches 12,500, at least 10,000. **The clearing price is \$30.** A, the clearing bidder, receives the remainder: $10{,}000-9{,}500=500$.

**Answer: D buys 1,000, F buys 6,000, B buys 2,500 and A buys 500, all at \$30.** C and E receive nothing. Total proceeds are \$300,000.

---

### Question 16.8
**Problem:** 500,000 options; $S_0=K=\$40$; 12-year life; 4-year vesting; expected life 5 years; $\sigma=30\%$; no dividends; $r=4\%$. What expense is reported?

**Solution:** Use BSM with $T=5$. The 12-year life and 4-year vesting period do not enter directly.

$$d_1=\frac{\ln(40/40)+(0.04+0.3^2/2)\times5}{0.3\sqrt5}=0.6336,\qquad d_2=0.6336-0.3\sqrt5=-0.0373$$

$$N(d_1)=0.7368,\qquad N(d_2)=0.4851$$

$$c=40(0.7368)-40e^{-0.04\times5}(0.4851)=\$13.58\quad(13.5847\text{ unrounded})$$

$$\text{Expense}=500{,}000\times13.5847=\$6{,}792{,}360$$

**Answer: about \$6.79 million.** (Using the 12-year contractual life would give \$21.67 per option, 60% higher. In practice the charge would be spread over the 4-year service period, about \$1.70 million a year before forfeitures.)

---

### Question 16.9
**Problem:** A CFO says: "The accounting treatment of stock options is crazy. We granted 10,000,000 at-the-money stock options last year when the stock price was \$30. We estimated each option to be worth \$5 on the grant date. At year-end the stock price had fallen to \$4, but we were still stuck with a \$50 million charge to the P&L." Discuss.

**Solution:** The arithmetic is right: $10{,}000{,}000\times\$5=\$50$ million. The question is whether the rule is unreasonable.

**The CFO has a point.** With the stock at \$4 and a strike of \$30, the options are almost worthless. Even assuming 4 years remaining, 50% volatility and $r=4\%$, BSM gives about \$0.11 each. Under grant-date accounting there is no adjustment for the decline. If options were **revalued periodically**, as Hull and White suggest, nearly all of the \$50 million would be reversed, and the cumulative cost would be zero if the options expired unexercised.

**The defense of current rules.** The \$50 million measures the value of what was *given to employees at the time*. They presumably accepted lower cash pay in return. If the company had paid \$50 million in cash and the employees had bought stock that then fell, no one would suggest reversing the salary expense.

**The CFO should be careful.** Revaluation is symmetric. Had the stock risen to \$60, each option would have been worth more than \$30, and the charge would have exceeded **\$300 million**. Critics who want relief when prices fall must accept larger charges when prices rise.

**Conclusion:** the treatment is not crazy, but there is a respectable argument for revaluation. It would align the cumulative charge with the actual cost, at the price of income-statement volatility.

---

### Question 16.10
**Problem:** What is the (risk-neutral) expected life of the option in Example 16.2? What value results from using it in Black–Scholes–Merton?

**Solution:** Roll back through the tree asking at each node: *what is the expected time at which the option ends, given that this node is reached?* If the option ends at the node (exercise or forfeiture), the answer is the node's time; otherwise it is the probability-weighted average of the next two nodes. Final nodes have life 8. We assume **employees may leave at 2, 4 and 6 years, but not at time zero**.

**Time 6** (an exit ends the option even when it is worthless):

| Node | $P(\text{ends here})$ | Expected life |
|---|---:|---:|
| G | 0.81 | $0.81(6)+0.19(8)=6.38$ |
| H | 0.335 | $0.335(6)+0.665(8)=7.33$ |
| I, J | 0.05 | $0.05(6)+0.95(8)=7.90$ |

**Time 4:**

$$D:\ 0.43(4)+0.57\,[0.5158(6.38)+0.4842(7.33)]=5.62$$
$$E:\ 0.05(4)+0.95\,[0.5158(7.33)+0.4842(7.90)]=7.43$$
$$F:\ 0.05(4)+0.95(7.90)=7.71$$

**Time 2:**

$$B:\ 0.05(2)+0.95\,[0.5158(5.62)+0.4842(7.43)]=6.27$$
$$C:\ 0.05(2)+0.95\,[0.5158(7.43)+0.4842(7.71)]=7.28$$

**Time 0:**

$$0.5158(6.27)+0.4842(7.28)=\mathbf{6.76\text{ years}}$$

**Cross-check from the distribution of ending times:**

| Ending time | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|
| Risk-neutral probability | 0.0500 | 0.1435 | 0.1829 | 0.6235 |

The probabilities sum to 1, and the weighted average is 6.76. ✓

**BSM with $T=6.76$,** $S_0=K=40$, $r=5\%$, $\sigma=30\%$:

$$d_1=0.8233,\quad d_2=0.0433,\quad N(d_1)=0.7948,\quad N(d_2)=0.5173$$

$$c=40(0.7948)-40e^{-0.05\times6.76}(0.5173)=\mathbf{\$17.04}$$

**Comparison:** BSM gives \$17.04, the tree \$14.97. Two sources of the gap besides the coarse four-step tree: BSM treats every option as surviving to 6.76 years, ignoring forfeitures; and the tree value includes a 5% exit at time zero that the life calculation excludes. On a consistent no-exit-at-zero basis the tree value is \$15.76. If instead 5% also leave at time zero, the expected life is $0.95\times6.76=6.42$ years and BSM gives \$16.56. Either way the expected-life method **overstates** value here.

**Answer: 6.76 years; \$17.04.**

---

### Question 16.11
**Problem:** 2,000,000 options; $S_0=K=\$60$; 8-year life; 2-year vesting; expected life 6 years; $\sigma=22\%$; dividends of \$1 per year payable halfway through each year; $r=5\%$. What expense is reported?

**Solution:**

**Step 1 — PV of dividends during the expected life.** Six payments, at 0.5, 1.5, …, 5.5 years:

| Time | 0.5 | 1.5 | 2.5 | 3.5 | 4.5 | 5.5 | **Total** |
|---|---:|---:|---:|---:|---:|---:|---:|
| $e^{-0.05t}$ | 0.9753 | 0.9277 | 0.8825 | 0.8395 | 0.7985 | 0.7596 | **5.1831** |

**Step 2 — Adjusted stock price:** $60-5.1831=54.8169$.

**Step 3 — BSM with $T=6$:**

$$d_1=\frac{\ln(54.8169/60)+(0.05+0.22^2/2)\times6}{0.22\sqrt6}=0.6585,\qquad d_2=0.1196$$

$$N(d_1)=0.7449,\qquad N(d_2)=0.5476$$

$$c=54.8169(0.7449)-60e^{-0.05\times6}(0.5476)=\$16.49\quad(16.4921\text{ unrounded})$$

**Step 4 — Expense:** $2{,}000{,}000\times16.4921=\$32{,}984{,}220$.

**Answer: about \$33.0 million.** *(Common error: including all eight dividends. Only those within the 6-year expected life count.)*

---

### Question 16.12
**Problem:** (a) Hedge funds earn a management fee plus an incentive fee that is a percentage of profits, if any. How is a fund manager motivated to behave? (b) "Granting options to an executive gives the executive the same type of compensation package as a hedge fund manager and motivates him or her to behave in the same way." Discuss.

**Solution:**

**(a)** With assets $A_0$ at the start of the year, management fee rate $f$ and incentive rate $g$, a typical fee is

$$fA_0+g\max(A_T-A_0,0)$$

(ignoring hurdle rates and whether the incentive fee is calculated after the management fee). The incentive fee is $g$ **call options on the fund's assets**, struck at their starting value. For a "2 plus 20" fund, the manager receives 20% of profits and bears none of the losses.

The manager is motivated to:
- **take risks:** the call's value increases with asset volatility;
- **gamble when behind:** after losses, the option is out of the money and extra volatility is worth proportionately more (Section 3.2). With a high-water mark the manager may instead close the fund and start a new one, much like repricing;
- **lock in gains when ahead,** possibly reducing risk late in the year;
- **grow assets,** because the management fee depends on size.

**Restraints:** the manager's own money in the fund, reputation, high-water marks, risk limits and investor withdrawals.

**(b)** The comparison is largely valid:

| Hedge fund manager | Executive with options |
|---|---|
| Management fee | Salary |
| Incentive fee = call on fund assets | Options = call on the company's stock |
| No share of losses | No share of losses |
| Benefits from volatility | Benefits from volatility |

Both have a **fixed payment plus a call option**, so both have an incentive to take more risk than the investors might choose.

**Differences:**
- *Horizon:* incentive fees are typically annual; ESOs last about 10 years, with vesting.
- *Speed of control:* a fund manager can change risk in minutes; an executive changes it through investment, acquisition and financing decisions.
- *Diversification:* an executive's career, stock and options are concentrated in one firm, and risk aversion can offset the option incentive (Section 10.2).
- *Who bears the risk:* fund investors expect aggressive strategies; a public company's shareholders, lenders and employees may not.
- *Career risk:* fund managers can often start again more easily.

**Conclusion:** the *type* of incentive is the same, so the statement is fair as a warning. The *strength* of the resulting behavior may differ. RSUs or clawbacks move executives closer to true ownership.

---

## 12. Mastery Checklist & Self-Test Synthesis

Before moving to **Chapter 17 (Options on Stock Indices and Currencies)**, make sure you can answer these without notes:

1. **Contract:** List the five common features. What happens to an option when an employee leaves before vesting, after vesting in the money, and after vesting out of the money?
2. **Early exercise:** Why is early exercise rational for an ESO on a non-dividend-paying stock but not for a traded call? Why is "exercise and hold the stock" normally a mistake?
3. **Incentives:** Explain the asymmetric payoff, repricing, and how RSUs, MSUs and indexed options change the incentives. Compute an indexed strike.
4. **Accounting:** Trace the move from intrinsic value to fair value. Show that the cumulative charge under revaluation equals the payoff.
5. **Expected-life method:** Reproduce \$6.31 (Example 16.1). Explain why the method has no theoretical validity.
6. **Tree method:** Reproduce \$14.97 (Example 16.2). Why is $P=h+(1-h)x$, and why is node B not exercisable?
7. **Exercise multiple:** Write the four roll-back rules. Why place nodes at $MK$? Why is $M$ easier to estimate than expected life?
8. **Dilution:** Why does exercise not move the stock price? When do you use $N/(N+m)$?
9. **Backdating:** When is a low strike legal? Why does the August 2002 rule separate backdating from spring-loading?
10. **Advanced:** Write the pre- and post-vesting PDEs. Explain why the subjective value is usually below the shareholder cost, and give a case where it is not. Why are TSR hurdles in fair value but EBITDA hurdles are not?

### Key Formulas at a Glance

| Concept | Formula |
|---|---|
| Expense, expected-life method | $n_{\text{options}}\times c_{\text{BSM}}(S_0-PV(D),K,r,\sigma,T=L)$ |
| Unvested node | $(1-x)f_{\text{cont}}$ |
| Vested, in the money | $P(S-K)+(1-P)f_{\text{cont}},\ \ P=h+(1-h)x$ |
| Hull–White voluntary exercise | $S\ge MK$ after vesting |
| Surprise grant: value per option | $\dfrac{N}{N+m}c$ |
| Surprise grant: price drop | $\dfrac{m}{N+m}c$ |
| Rational early exercise requires | $S\ge rK/q$ |
| RSU with relative-TSR hurdle | $S_0N\!\left(\tfrac12\hat\sigma\sqrt{T_1}\right)$ |

### Top Traps

1. Using the **contractual** life in BSM.
2. Including dividends paid **after** the expected life.
3. Allowing exercise at an **unvested** node.
4. Giving employees who leave the **continuation value**.
5. Counting pre-vesting forfeiture **twice**, in the value and in the option count.
6. Applying dilution **again** at exercise.
7. In a Dutch auction, charging winners **their own bids** instead of the clearing price.
8. Multiplying payoff by vesting **probability** for a market condition.
