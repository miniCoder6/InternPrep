# Design specification: Quantitative Finance Mastery Monograph

A4, 37 chapters, one PDF per chapter, printed from HTML by Chrome. Based on what is in the manuscripts: 2,962 displayed equations, 1,535 tables (up to 13 columns), 187 code or text-diagram blocks, and no images.

| File | What it is |
|---|---|
| `monograph.css` | The page design. Styles plain Pandoc output; a few classes are listed in section 4 |
| `monograph_style.py` | The Matplotlib house style: `figure`, `plate`, `label`, `end_label`, `point`, `reference`, `zero_line`, `save` |
| `example_figures.py` | Seven reference figures, all computed from formulas |
| `specimen.html`, `specimen.pdf` | Every component, set with real Chapter 15 content |
| `fonts/`, `vendor/katex/` | Local copies with licences. Nothing loads from the network |

## 1. The idea

**The computation pad.** Quants work on pale green engineering paper, so green paper means one thing here: *numbers are being worked*. Examples and solutions sit on it. Theory stays on white. A reader flipping through can find every calculation by colour.

**The plate.** Each chapter opens with one full-bleed curve on that paper: the shape the chapter is about. This is the only loud element in the book.

**The margin column.** Section numbers, Hull references and note types hang in a 34 mm column. The text edge stays unbroken, and wide tables have somewhere to go.

**The double rule.** Final answers are ruled off twice, as accountants rule a total.

## 2. Colour

| Name | Hex | Use |
|---|---|---|
| Ink | `#000000` | All text. Pure black prints without colour fringing |
| Quiet | `#565956` | Running heads, Hull references, equation numbers, code comments |
| Rule | `#BFC5B8` | Code block rules |
| Pad | `#EEF4E0` | Worked numbers, plate ground, profit areas |
| Pad line | `#D3DFBC` | Plate grid only |
| Plum | `#5B1A4A` | Section numbers, links, plate curve |

Data colours belong to the entity in every chapter. A call is never orange.

| Name | Hex | Options | Rates | Credit and XVA | Risk and volatility |
|---|---|---|---|---|---|
| `CALL` | `#1F63C6` | Call | Zero rate | Default probability | Implied, model |
| `PUT` | `#C75B00` | Put | Forward rate | Recovery, exposure | Realized, loss tail |
| `HEDGE` | `#12946F` | Underlying, hedge | Par or swap rate | Hedged position | Underlying, returns |
| `OTHER` | `#9B3FA0` | Comparison model | Volatility | Funding | Comparison model |
| `TOTAL` | `#000000` | Net position | Net | Net | Portfolio |

- The four hues pass colour-blindness, contrast and separation checks in this order, on white and on pad. For five or more series, use small multiples.
- Use `SEQ` (plum, light to dark) for ordered things such as tranches, tenors and densities. Use `DIV` (orange, grey, blue) for signed values centred on zero.
- Text is never set in a data colour.

## 3. Type

| Role | Face | Setting |
|---|---|---|
| Text | Literata | 10/15 pt, ragged right, 136 mm measure |
| Headings, tables, notes, captions | Archivo | 19, 12 and 10 pt at weight 640. Tables 8.5 pt at 88% width; dense tables 7.4 pt at 75% |
| Mathematics | KaTeX | 1.13 × text size, left-aligned with a 5 mm indent, number at right |
| Code and text diagrams | Iosevka | 8.3 pt; 8 pt when wide |
| Figures | Monograph Sans | Archivo at 88% width, so figures match the tables. 8 pt, ticks 7.5 pt |

Archivo's width axis is why one family can handle both headings and 13-column tables. Iosevka is narrow and contains every box-drawing character in the manuscripts. Figures are lining throughout, so text and equation digits match.

## 4. Page and components

```
|<-20->|<--- 34 --->|<------------ 136 ------------>|<-20->|   mm
        running head                    chapter title
        5            Volatility
        Hull 15.4
        5.3          Estimating volatility
                     Text, equations, figures ...    (15.4)
        [ Example 15.6   green pad, full 170 mm            ]
        Trap         Note text
        [ wide tables and figures use all 170 mm           ]
                                                      15–23
```

Page numbers are chapter–page (15–23), so one chapter can be reissued without renumbering the rest.

| In the manuscript | Set as |
|---|---|
| `# Chapter 15: Title — Complete Mastery Guide` | `.opener`: plate, number, title. Drop "Complete Mastery Guide" |
| `> **Chapter Thesis:**` | `.thesis` on the opener. Long ones: first three or four sentences there, the rest opens section 1 |
| `## Table of Contents` | `.contents` on the opener, without "Section 15.x" |
| `## 5. Section 15.4 — Volatility` | `<h2><span class="num">5<span class="hull">Hull 15.4</span></span>Volatility</h2>` |
| `### 5.3 Title` | `<h3><span class="num">5.3</span>Title</h3>` |
| `### … Example 15.6 — Title` | `<section class="pad">` with "Example 15.6" as the number |
| `### Question 15.6` | `.problem` on white, then the solution in `<div class="pad">` |
| `> **Trap:** …`, also Common error, Units trap | `<div class="note trap" data-kind="Trap">`, heavy rule |
| `> **Rule:** …` and other labels of 1 to 2 words | `<div class="note" data-kind="Rule">` |
| `>` with a longer bold opening | Plain `blockquote`, unchanged |
| Final `\mathbf{…}` in a solution | `\answer{…}`. One per part; intermediate values lose their bold |
| `\boxed{…}` | `.key` around the equation, `\boxed` removed |
| Table, 8 to 10 columns / 11 or more / over 25 rows | `.wide` / `.wide.dense` / add `.long` |
| `**Sum**` row | `<tr class="total">` |
| Text plot of a curve, payoff or tree | Matplotlib figure |
| Other text diagram | `pre.diagram` |
| `---` | Hidden |

**Section numbers.** The guide's own numbering collides with Hull's: Chapter 15 has a guide section 15.1 and a Hull Section 15.1. The guide number stays large, because cross-references depend on it, and Hull's always carries the word "Hull".

**Figure numbers.** The text cites Hull's figures by number, so new figures take letters: Figure 15-A, 15-B. The same applies to new tables.

**Equations.** Up to 136 mm: no action. From 136 to 170 mm: add `.wide` to the `.katex-display`. Over 170 mm: split at a relation sign. Inside a pad the limit is 131 mm.

**Mermaid** (13 blocks): theme `base`, white nodes, 0.6 pt black strokes, Archivo 8 pt, no fills.

## 5. Matplotlib rules

1. **Draw at final size.** Widths are `half` 65, `text` 136 and `wide` 170 mm. Never rescale in HTML, or 8 pt stops being 8 pt.
2. **Name lines at their ends** with `end_label`. Use a legend only when the ends converge or panels share a key.
3. **The y label goes above the axis**, horizontal, as the panel title with its unit: "Profit ($)".
4. **Dashes mean a reference level** (strike, barrier, mean). Data lines are always solid.
5. **Combined positions:** legs 1.1 pt in their own colours, the total 2.2 pt in black.
6. **Profit areas are pad green and loss areas grey**, with `zero_line` at break-even.
7. **One y scale per panel.** Two measures need two panels.
8. **Captions say what to notice**, then list the parameters. No title inside the figure repeats the caption.
9. **Simulated data says "simulated"** in the caption, with the seed.
10. Mark at most three values. Save SVG as `ch15_a_lognormal_centres.svg`, and give each image alt text.

## 6. Chapter plates

One curve, no text, 210 × 118 mm, made with `ms.plate(x, y, mark=…)`. Built so far: 10, 15 and 19.

| Ch | Curve | Ch | Curve |
|---|---|---|---|
| 1 | Forward payoff, a straight line through K | 20 | Implied volatility smile |
| 2 | Margin balance with calls to initial margin | 21 | Binomial price converging as steps increase |
| 3 | Hedged variance against hedge ratio, minimum marked | 22 | Loss distribution, VaR marked |
| 4 | Upward-sloping zero curve | 23 | GARCH variance decaying to its long-run level |
| 5 | Futures price converging to spot | 24 | Survival probability |
| 6 | Bond price against yield | 25 | Tranche loss against portfolio loss |
| 7 | Swap value over its life, zero at both ends | 26 | Up-and-out call value, barrier marked |
| 8 | Mezzanine tranche loss against pool loss | 27 | Path with jumps |
| 9 | Expected exposure of a swap | 28 | Density under two measures (`second`) |
| 10 | Long call profit, with value before expiry (`second`) | 29 | Caplet value against forward rate |
| 11 | American put value meeting intrinsic value | 30 | Bond price curve and its tangent (`second`) |
| 12 | Butterfly profit | 31 | Mean reversion to the long-run rate |
| 13 | Terminal binomial probabilities, as steps | 32 | Humped initial forward curve |
| 14 | One Wiener path | 33 | Humped forward-rate volatility |
| 15 | Lognormal density, mean marked | 34 | CMS convexity adjustment against maturity |
| 16 | Option value with early exercise, vesting marked | 35 | Seasonal gas forward curve |
| 17 | Currency call value with foreign yield | 36 | Project value with option to abandon |
| 18 | Black's model call against futures price | 37 | Cumulative P&L that collapses |

Paths (2, 14, 27, 37) are simulated with the chapter number as the seed.

## 7. Known exceptions in the manuscripts

Measured by typesetting all 37 chapters with this stylesheet.

- **52 equations are wider than 170 mm** and must be split. Another 296 need `.wide`. No table overflows.
- **Chapter 4, line 520** has two `\tag`s in one equation, which KaTeX rejects. Split it in two.
- **Five blocks are too wide even at full width**, in chapters 2, 6, 24, 32 and 37. Redraw or rewrap them.

## 8. Checks before a chapter is released

- No KaTeX errors, and nothing past the 170 mm measure.
- The plate reaches all three page edges. If it does not, something on another page is too wide and Chrome has shrunk the whole chapter.
- No heading, table header or `.given` line is stranded at the foot of a page.
- Figures are legible in greyscale: every line is named, not just coloured.

Print command (Chrome 131 or later, for the running heads):

```
chrome --headless=new --allow-file-access-from-files --no-pdf-header-footer --virtual-time-budget=20000 --print-to-pdf=specimen.pdf specimen.html
```

The running title and chapter prefix are set per chapter in the small `<style>` block at the top of `specimen.html`.
