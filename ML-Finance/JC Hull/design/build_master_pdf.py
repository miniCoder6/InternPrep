"""Build monograph cover & clickable Master TOC, then merge all 37 chapter PDFs into one bookmarked compendium."""
import json
import re
from pathlib import Path
import fitz
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DESIGN = Path(__file__).resolve().parent
PDF_DIR = ROOT / "pdfs"
OUT_MASTER = ROOT / "JC_Hull_11e_Complete_Mastery_Compendium.pdf"

PARTS = [
    ("Part I", "Markets, Futures, Rates, Swaps & XVA", range(1, 10)),
    ("Part II", "Options Foundations, BSM & the Greeks", range(10, 20)),
    ("Part III", "Volatility Surfaces, Numerical Methods, VaR & Credit", range(20, 26)),
    ("Part IV", "Exotics, Term Structure, Commodities, Real Options & Crises", range(26, 38)),
]


def build_cover_toc_html(chapters_info):
    by_ch = {c["chapter"]: c for c in chapters_info}
    sections_html = []
    for p_num, p_title, ch_range in PARTS:
        rows = []
        for ch in ch_range:
            c = by_ch[ch]
            rows.append(
                f'<a class="toc-row" data-ch="{ch}" href="#ch{ch:02d}">'
                f'<span class="ch-num">{ch:02d}</span>'
                f'<span class="ch-title">{c["title"]}</span>'
                f'<span class="ch-meta">{c["pages"]} pp.</span>'
                f'<span class="ch-page">p. {c["start_page"]}</span>'
                f'</a>'
            )
        sections_html.append(
            f'<div class="part-block">'
            f'<div class="part-head"><span>{p_num}</span>{p_title}</div>'
            f'<div class="part-rows">{"".join(rows)}</div>'
            f'</div>'
        )

    total_ch_pages = sum(c["pages"] for c in chapters_info)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Options, Futures, and Other Derivatives (11e) — Complete Mastery Compendium</title>
<link rel="stylesheet" href="../monograph.css">
<style>
@page{{size:A4;margin:18mm 20mm 18mm 20mm;
  @top-left{{content:"QUANTITATIVE FINANCE MASTERY MONOGRAPH";font:500 7pt Archivo;letter-spacing:.08em;color:#565956}}
  @top-right{{content:"Contents — Chapters 1–37";font:400 7.5pt Archivo;color:#565956}}
  @bottom-right{{content:counter(page, lower-roman);font:400 7.5pt Archivo;color:#565956}}
}}
@page :first{{margin:0;@top-left{{content:none}}@top-right{{content:none}}@bottom-right{{content:none}}}}
body{{width:auto;margin:0;padding:0;font-family:Literata,Georgia,serif;color:#111211}}

.cover{{
  position:relative;width:210mm;height:296.5mm;overflow:hidden;
  page-break-after:always;background:#FFFFFF;display:flex;flex-direction:column;justify-content:space-between;
}}
.cover-band{{
  position:relative;height:112mm;background:#F3F2EE;border-bottom:.8pt solid #D4D1C7;overflow:hidden;
}}
.cover-band svg{{width:100%;height:100%;display:block}}
.cover-body{{padding:18mm 22mm 16mm 22mm;flex:1;display:flex;flex-direction:column}}
.kicker{{font:600 8.5pt/1.2 Archivo;letter-spacing:.14em;text-transform:uppercase;color:#5B2340;margin-bottom:5mm}}
.cover h1{{font:700 30pt/1.08 Archivo;letter-spacing:-.025em;margin:0 0 6mm;color:#111211}}
.cover .sub{{font:400 13.5pt/1.45 Literata;color:#333633;max-width:148mm;margin:0 0 10mm}}
.cover-rule{{height:1.4pt;width:44mm;background:#5B2340;margin:0 0 8mm}}
.stats{{display:grid;grid-template-columns:repeat(4,1fr);gap:6mm;border-block:.8pt solid #111211;padding:4.5mm 0;margin-top:auto}}
.stat b{{display:block;font:700 16pt/1.1 Archivo;color:#5B2340;font-variant-numeric:lining-nums tabular-nums}}
.stat span{{display:block;font:400 7.8pt/1.3 Archivo;color:#565956;margin-top:1mm}}
.colophon{{font:400 8pt/1.45 Archivo;color:#565956;margin-top:7mm}}

.toc-wrap{{padding:0}}
.toc-head{{margin:0 0 6mm;padding-bottom:3mm;border-bottom:1.2pt solid #111211}}
.toc-head h2{{margin:0;font:700 18pt/1.15 Archivo;position:static}}
.toc-head p{{margin:1.5mm 0 0;font:400 9pt/1.35 Archivo;color:#565956}}
.part-block{{margin-bottom:5.5mm;break-inside:avoid}}
.part-head{{font:650 9.5pt/1.3 Archivo;color:#5B2340;border-bottom:.6pt solid #D4D1C7;padding-bottom:1.2mm;margin-bottom:1.8mm}}
.part-head span{{text-transform:uppercase;letter-spacing:.08em;margin-right:3mm;font-size:8pt;color:#565956}}
.toc-row{{
  display:grid;grid-template-columns:9mm 1fr 14mm 16mm;gap:3mm;align-items:baseline;
  padding:1.05mm 0;text-decoration:none;color:#111211;border-bottom:.3pt solid #EAE8E0;
  font:400 9pt/1.32 Archivo;font-variant-numeric:lining-nums tabular-nums;
}}
.toc-row .ch-num{{font-weight:700;color:#5B2340}}
.toc-row .ch-title{{font-family:Literata,serif;font-size:9.3pt}}
.toc-row .ch-meta{{text-align:right;color:#565956;font-size:8pt}}
.toc-row .ch-page{{text-align:right;font-weight:600}}
</style>
</head>
<body>
<section class="cover">
  <div class="cover-band">
    <svg viewBox="0 0 800 420" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <pattern id="g" width="25" height="25" patternUnits="userSpaceOnUse">
          <path d="M 25 0 L 0 0 0 25" fill="none" stroke="#E0DDD3" stroke-width="0.8"/>
        </pattern>
      </defs>
      <rect width="800" height="420" fill="url(#g)"/>
      <line x1="0" y1="300" x2="800" y2="300" stroke="#9B9990" stroke-width="1"/>
      <line x1="380" y1="300" x2="380" y2="70" stroke="#B6B3A8" stroke-width="1" stroke-dasharray="4 4"/>
      <path d="M 40 300 L 380 300 L 760 95" fill="none" stroke="#9B9990" stroke-width="1.6"/>
      <path d="M 40 299 C 190 298, 275 268, 380 205 C 495 135, 620 82, 760 40" fill="none" stroke="#1F63C6" stroke-width="3"/>
      <path d="M 40 165 C 180 218, 300 262, 410 282 C 530 299, 640 300, 760 300" fill="none" stroke="#C75B00" stroke-width="2.4" opacity="0.85"/>
      <path d="M 40 298 C 120 295, 175 180, 235 90 C 285 18, 340 85, 420 198 C 505 292, 620 299, 760 300" fill="none" stroke="#5B2340" stroke-width="3.2"/>
      <circle cx="380" cy="205" r="4.5" fill="#1F63C6"/>
      <circle cx="235" cy="90" r="4.5" fill="#5B2340"/>
    </svg>
  </div>
  <div class="cover-body">
    <div class="kicker">Complete Analytical &amp; Practitioner Treatise</div>
    <h1>Options, Futures, and Other Derivatives</h1>
    <p class="sub">Complete Mastery Compendium for John C. Hull’s 11th Edition — Chapters 1 through 37, combining rigorous derivations, worked computation pads, empirical &amp; quantitative figures, Python implementations, and full practice solutions.</p>
    <div class="cover-rule"></div>
    <div class="stats">
      <div class="stat"><b>37</b><span>Complete Chapters</span></div>
      <div class="stat"><b>81</b><span>Plates &amp; Quantitative Figures</span></div>
      <div class="stat"><b>{total_ch_pages:,}</b><span>Chapter Pages</span></div>
      <div class="stat"><b>11e</b><span>Hull Global Edition Concordance</span></div>
    </div>
    <div class="colophon">Typeset in Literata, Archivo, Iosevka, and KaTeX with colorblind-safe vector graphics · Companion single-PDF edition with clickable directory and hierarchical bookmarks.</div>
  </div>
</section>

<section class="toc-wrap">
  <div class="toc-head">
    <h2>Table of Contents</h2>
    <p>Click any chapter entry below or use the PDF bookmark sidebar to jump directly to its opening plate.</p>
  </div>
  {"".join(sections_html)}
</section>
</body>
</html>
"""


def main():
    report = json.loads((DESIGN / "build_report.json").read_text(encoding="utf-8"))
    # Measure actual PDF page counts cleanly first
    chapters_info = []
    for item in sorted(report, key=lambda x: x["chapter"]):
        pdf_path = Path(item["pdf"])
        with fitz.open(pdf_path) as d:
            pages = len(d)
        chapters_info.append({
            "chapter": item["chapter"],
            "title": item["title"],
            "pdf": pdf_path,
            "pages": pages,
            "start_page": 1,  # placeholder for first pass to count TOC pages
        })

    front_html = DESIGN / "html" / "_cover_toc.html"
    front_pdf = DESIGN / "html" / "_cover_toc.pdf"

    def render_front(ch_infos):
        front_html.write_text(build_cover_toc_html(ch_infos), encoding="utf-8")
        with sync_playwright() as p:
            b = p.chromium.launch()
            pg = b.new_page(viewport={"width": 794, "height": 1123})
            pg.goto(front_html.resolve().as_uri(), wait_until="load")
            pg.evaluate("async () => { if (document.fonts) await document.fonts.ready; }")
            pg.pdf(path=str(front_pdf), format="A4", print_background=True, prefer_css_page_size=True)
            b.close()

    # Pass 1: find how many front-matter pages exist (Cover + TOC pages)
    render_front(chapters_info)
    with fitz.open(front_pdf) as d:
        front_pages = len(d)

    # Assign exact 1-based page numbers in final merged PDF
    cur_p = front_pages + 1
    for c in chapters_info:
        c["start_page"] = cur_p
        cur_p += c["pages"]

    # Pass 2: re-render front matter with exact target page numbers & capture link rects
    render_front(chapters_info)

    # Merge into OUT_MASTER
    master = fitz.open()
    master.insert_pdf(fitz.open(front_pdf))

    def extract_chapter_h2_toc(ch_num, ch_doc):
        html_p = DESIGN / "html" / f"ch{ch_num:02d}.html"
        h2_titles = []
        if html_p.exists():
            txt = html_p.read_text(encoding="utf-8")
            for m in re.finditer(r"<h2\b[^>]*>(.*?)</h2>", txt, flags=re.S):
                plain = re.sub(r"<span class=\"hull\">.*?</span>", " ", m.group(1), flags=re.S)
                plain = re.sub(r"<[^>]+>", " ", plain)
                plain = re.sub(r"\s+", " ", plain).strip()
                if plain:
                    h2_titles.append(plain)
        # Map each H2 title sequentially to its 1-based page inside ch_doc
        out = []
        cur_pg = 1  # page 1 is opener plate
        for full_h in h2_titles:
            # Remove leading section number for cleaner text match in PDF
            short_h = re.sub(r"^\d+[A-Z]?\s+", "", full_h).strip()
            needle = short_h[:42]
            found_pg = cur_pg
            for pi in range(cur_pg, len(ch_doc)):
                if needle in " ".join(ch_doc[pi].get_text().split()):
                    found_pg = pi + 1
                    cur_pg = pi
                    break
            out.append([1, full_h, found_pg])
        return out

    toc_bookmarks = [[1, "Cover & Table of Contents", 1]]
    for p_num, p_title, ch_range in PARTS:
        first_ch = next(c for c in chapters_info if c["chapter"] in ch_range)
        toc_bookmarks.append([1, f"{p_num}: {p_title}", first_ch["start_page"]])
        for ch in ch_range:
            c = next(x for x in chapters_info if x["chapter"] == ch)
            start_1based = len(master) + 1
            with fitz.open(c["pdf"]) as ch_doc:
                ch_subtoc = extract_chapter_h2_toc(ch, ch_doc)
                master.insert_pdf(ch_doc)
            toc_bookmarks.append([2, f"Chapter {ch}: {c['title']}", start_1based])
            for _, stitle, spage in ch_subtoc:
                toc_bookmarks.append([3, stitle, start_1based + max(0, spage - 1)])

    # Inject clickable TOC links on front_pages using exact leading chapter-number column coordinates
    ch_map = {f"{c['chapter']:02d}": c["start_page"] for c in chapters_info}
    for pg_i in range(1, front_pages):  # skip cover page 0
        page = master[pg_i]
        for w in page.get_text("words"):
            x0, y0, x1, y1, txt = w[0], w[1], w[2], w[3], w[4].strip()
            if x0 < 95 and txt in ch_map:
                row_rect = fitz.Rect(45, y0 - 2, 550, y1 + 2)
                page.insert_link({
                    "kind": fitz.LINK_GOTO,
                    "from": row_rect,
                    "page": ch_map[txt] - 1,
                })

    master.set_toc(toc_bookmarks)
    master.set_metadata({
        "title": "Options, Futures, and Other Derivatives (11e) — Complete Mastery Compendium",
        "author": "Quantitative Finance Mastery Monograph (Companion to John C. Hull 11e)",
        "subject": "Chapters 1-37 Analytical Treatise, Figures, Python Code & Practice Solutions",
    })
    master.save(str(OUT_MASTER), garbage=4, deflate=True)
    master.close()
    print(f"Saved combined master PDF: {OUT_MASTER} ({cur_p - 1} total pages, front={front_pages})")


if __name__ == "__main__":
    main()
