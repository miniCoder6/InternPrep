"""Convert all 37 JC Hull Mastery Markdown files to Monograph HTML and crisp A4 PDFs."""
import html as htmllib
import json
import re
import sys
from pathlib import Path
import markdown
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
DESIGN = Path(__file__).resolve().parent
HTML_DIR = DESIGN / "html"
PDF_DIR = ROOT / "pdfs"
HTML_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)


def load_manifests():
    m = {}
    for p in [DESIGN / "manifest_part1.json", DESIGN / "manifest_part2.json"]:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for k, v in data.items():
                m.setdefault(int(k), []).extend(v)
    return m


def slugify(text):
    s = re.sub(r"<[^>]+>", "", text)
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:60] or "sec"


def protect_currency_and_inline_math(text):
    """Split line-by-line (never pairing $ across lines) and turn literal currency $ into <span class='dlr'>$</span>."""
    out_lines = []
    for line in text.splitlines(keepends=True):
        # Never pair $ across markdown table column separators
        if line.lstrip().startswith("|"):
            parts = line.split("|")
            out_lines.append("|".join(_process_inline_line(p) for p in parts))
        else:
            out_lines.append(_process_inline_line(line))
    return "".join(out_lines)


def _process_inline_line(s):
    res = []
    i = 0
    n = len(s)
    math_tokens = []

    def is_unescaped_dollar(pos):
        if s[pos] != "$":
            return False
        bs = 0
        k = pos - 1
        while k >= 0 and s[k] == "\\":
            bs += 1
            k -= 1
        return (bs % 2) == 0

    while i < n:
        if s[i] == "$" and is_unescaped_dollar(i):
            # Look for closing unescaped $
            j = i + 1
            found = -1
            while j < n:
                if s[j] == "$" and is_unescaped_dollar(j):
                    found = j
                    break
                j += 1
            if found == -1:
                res.append('<span class="dlr">&#36;</span>')
                i += 1
                continue
            inner = s[i + 1 : found]
            next_char = s[found + 1] if found + 1 < n else ""
            # Detect literal currency $ rather than LaTeX math:
            # 1) empty or whitespace padding inside delimiters
            # 2) closing $ immediately followed by a digit (e.g. "$100 grows to $105")
            # 3) multi-word English prose not inside \text{...} or \mathrm{...}
            cleaned = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname|textbf)\{[^}]*\}", "", inner)
            has_prose = bool(re.search(r"(?<![\\A-Za-z])[a-z]{2,}\s+[a-z]{2,}", cleaned))
            is_curr = (
                not inner
                or inner[0].isspace()
                or inner[-1].isspace()
                or next_char.isdigit()
                or (inner[0].isdigit() and has_prose)
                or (has_prose and "\\" not in inner and "^" not in inner and "_" not in inner)
            )
            if is_curr:
                res.append('<span class="dlr">&#36;</span>')
                i += 1
            else:
                res.append(s[i : found + 1])
                i = found + 1
        else:
            res.append(s[i])
            i += 1
    return "".join(res)


def highlight_python(code):
    esc = htmllib.escape(code)
    kws = r"\b(import|from|as|def|return|if|elif|else|for|while|in|not|and|or|with|try|except|raise|class|True|False|None|lambda|yield)\b"
    out_lines = []
    for line in esc.splitlines():
        m = re.match(r"^(.*?)(\s*#.*)$", line)
        if m:
            body, com = m.group(1), f'<span class="co">{m.group(2)}</span>'
        else:
            body, com = line, ""
        body = re.sub(kws, r'<span class="kw">\1</span>', body)
        out_lines.append(body + com)
    return "\n".join(out_lines)


def split_multi_tag_math(expr):
    """Split display blocks containing 2+ \\tag{...} calls (e.g. Ch 4 eqs 4.11 & 4.12)."""
    tags = list(re.finditer(r"\\tag\{[^}]+\}", expr))
    if len(tags) < 2:
        return [expr]
    # Split right after each \tag{...} (except the last)
    parts = []
    prev = 0
    for idx, t in enumerate(tags[:-1]):
        end = t.end()
        chunk = expr[prev:end].strip()
        # Strip trailing separator spacing
        chunk = re.sub(r"(?:\\qquad|\\quad|[,;])\s*$", "", chunk).strip()
        parts.append(chunk)
        prev = end
        # Skip separator commands after tag
        rest = expr[prev:]
        m_sep = re.match(r"^\s*(?:\\qquad|\\quad|\\,|[,;])+\s*", rest)
        if m_sep:
            prev += m_sep.end()
    last = expr[prev:].strip()
    if last:
        parts.append(last)
    return parts


def unwrap_top_boxed(expr):
    """If expr (with optional trailing \\tag{...}) is wrapped in \\boxed{...}, return (unwrapped, True)."""
    s = expr.strip()
    tag = ""
    m_tag = re.search(r"(\\tag\{[^}]+\})\s*$", s)
    if m_tag:
        tag = " " + m_tag.group(1)
        s = s[: m_tag.start()].strip()
    if not s.startswith(r"\boxed{"):
        return expr, False
    depth = 0
    i = len(r"\boxed")
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                if i == len(s) - 1:
                    inner = s[len(r"\boxed{") : -1].strip()
                    return inner + tag, True
                return expr, False
        i += 1
    return expr, False


def extract_opener(md_text, ch_num):
    """Extract chapter title, thesis blockquote, top TOC list, and return remaining body."""
    lines = md_text.splitlines()
    title = f"Chapter {ch_num}"
    body_start = 0
    # 1. Find H1
    for idx, l in enumerate(lines[:20]):
        if l.startswith("# "):
            raw_t = l[2:].strip()
            raw_t = re.sub(rf"^Chapter\s+{ch_num}\s*[:—\-]\s*", "", raw_t, flags=re.I)
            raw_t = re.sub(r"\s*[—\-]\s*(Complete\s+)?Mastery(\s+Guide)?\s*$", "", raw_t, flags=re.I)
            title = raw_t.strip()
            body_start = idx + 1
            break

    # 2. Look for first Thesis / intro blockquote and Table of Contents block
    thesis_lines = []
    toc_items = []
    skip_ranges = []
    i = body_start
    while i < len(lines) and i < 120:
        l = lines[i].strip()
        if l.startswith(">") and not thesis_lines and not re.match(r"^##\s+(?!Table of Contents)", l):
            q_start = i
            q_buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q_buf.append(re.sub(r"^>\s?", "", lines[i]).strip())
                i += 1
            full_q = " ".join(q_buf)
            if "Thesis" in full_q or len(toc_items) == 0:
                full_q = re.sub(r"^\*\*Chapter Thesis[^*]*\*\*\s*[:—\-]?\s*", "", full_q, flags=re.I)
                thesis_lines = [full_q]
                skip_ranges.append((q_start, i))
                continue
        if re.match(r"^##\s+Table of Contents\b", l, re.I):
            t_start = i
            i += 1
            while i < len(lines):
                cur = lines[i].strip()
                if cur.startswith("## "):
                    break
                m_item = re.match(r"^(?:\d+\.|[-*])\s+\[([^\]]+)\]\([^)]+\)", cur)
                if m_item:
                    txt = m_item.group(1)
                    txt = re.sub(r"^\d+[A-Z]?\.\s*", "", txt)
                    txt = re.sub(r"\s*\([^)]+\)\s*$", "", txt) if len(txt) > 58 else txt
                    toc_items.append(txt.strip())
                i += 1
            skip_ranges.append((t_start, i))
            break
        if re.match(r"^##\s+1\.", l):
            break
        i += 1

    # Rebuild remaining lines excluding title, thesis, TOC, and leading --- dividers
    skip_set = set(range(0, body_start))
    for a, b in skip_ranges:
        skip_set.update(range(a, b))
    kept = []
    started = False
    for idx, l in enumerate(lines):
        if idx in skip_set:
            continue
        if not started and (not l.strip() or l.strip() == "---"):
            continue
        started = True
        kept.append(l)

    # Fallback TOC if markdown omitted explicit ## Table of Contents
    if not toc_items:
        for l in kept:
            if l.startswith("## "):
                h = re.sub(r"^##\s+\d+[A-Z]?\.\s*", "", l).lstrip("# ").strip()
                toc_items.append(h)

    thesis = " ".join(thesis_lines) if thesis_lines else f"Complete analytical mastery guide to Hull Chapter {ch_num}: {title}."
    return title, thesis, toc_items[:20], "\n".join(kept)


def convert_inline_md(s):
    """Lightweight inline converter for thesis / captions / TOC while preserving $...$ math."""
    s = protect_currency_and_inline_math(s)
    math_keep = {}
    def _keep(m):
        k = f"@@IK_{len(math_keep)}@@"
        math_keep[k] = htmllib.escape(m.group(0), quote=False)
        return k
    s = re.sub(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", _keep, s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    for k, v in math_keep.items():
        s = s.replace(k, v)
    return s


def classify_and_polish_html(raw_html, ch_num, manifest_figs):
    """Post-process converted body HTML: H2/H3 numbers, callouts, .pad, .key, tables, figures."""
    # 1. Replace headings with .num + .hull spans
    def repl_h2(m):
        inner = m.group(1).strip()
        # Pattern: "2. Section 15.1 — Title" or "13. Complete Worked Solutions..."
        m_sec = re.match(r"^(\d+[A-Z]?)\.\s+Section\s+(\d+\.\d+)\s*[—–\-:]\s*(.+)$", inner)
        if m_sec:
            num, hull, txt = m_sec.group(1), f"Hull {m_sec.group(2)}", m_sec.group(3)
            return f'<h2 id="{slugify(inner)}"><span class="num">{num}<span class="hull">{hull}</span></span>{txt}</h2>'
        m_num = re.match(r"^(\d+[A-Z]?)\.\s+(.+)$", inner)
        if m_num:
            num, txt = m_num.group(1), m_num.group(2)
            return f'<h2 id="{slugify(inner)}"><span class="num">{num}</span>{txt}</h2>'
        return f'<h2 id="{slugify(inner)}">{inner}</h2>'

    def repl_h3(m):
        inner = m.group(1).strip()
        m_q = re.match(r"^(Question|Problem)\s+(\d+\.\d+)(.*)$", inner, re.I)
        if m_q:
            num = m_q.group(2)
            rest = re.sub(r"^[\s—–\-:]+", "", m_q.group(3)) or f"Practice {m_q.group(1)} {num}"
            return f'<h3 class="is-question" id="{slugify(inner)}"><span class="num">{num}</span>{rest}</h3>'
        m_ex = re.match(r"^(?:[\d.]+\s+)?(?:Worked\s+)?Example\s+(\d+\.\d+)\s*[—–\-:]?\s*(.*)$", inner, re.I)
        if m_ex:
            ex_id = m_ex.group(1)
            rest = m_ex.group(2).strip() or f"Worked example"
            return f'<h3 class="is-example" id="{slugify(inner)}"><span class="num">Ex {ex_id}</span>{rest}</h3>'
        m_n = re.match(r"^(\d+\.\d+)\s+(.+)$", inner)
        if m_n:
            num, txt = m_n.group(1), m_n.group(2)
            return f'<h3 id="{slugify(inner)}"><span class="num">{num}</span>{txt}</h3>'
        return f'<h3 id="{slugify(inner)}">{inner}</h3>'

    raw_html = re.sub(r"<h2>(.*?)</h2>", repl_h2, raw_html, flags=re.S)
    raw_html = re.sub(r"<h3>(.*?)</h3>", repl_h3, raw_html, flags=re.S)

    # 2. Wrap blockquotes into .note / .note.trap
    def repl_bq(m):
        inner = m.group(1).strip()
        m_lead = re.match(r"^<p>\s*<strong>([^<:]+?)(?::|\.)?</strong>[:\s]*(.*)$", inner, flags=re.S)
        if m_lead:
            kind_raw = re.sub(r"<[^>]+>", "", m_lead.group(1)).strip()
            rest_first = m_lead.group(2).strip()
            # Clean trailing rest inside first paragraph
            rest_body = inner[m_lead.end():] if False else re.sub(
                r"^<p>\s*<strong>[^<]+</strong>[:.\s]*", "<p>", inner, count=1, flags=re.S
            )
            # If kind is too long (> 26 chars), keep compact label
            kind = kind_raw if len(kind_raw) <= 26 else "Note"
            is_trap = bool(re.search(r"trap|warning|error|mistake|pitfall|caution|wrong|do not", kind_raw, re.I))
            cls = "note trap" if is_trap else "note"
            if kind != kind_raw:
                rest_body = rest_body.replace("<p>", f"<p><strong>{htmllib.escape(kind_raw)}.</strong> ", 1)
            return f'<div class="{cls}" data-kind="{htmllib.escape(kind)}">{rest_body}</div>'
        return f'<div class="note" data-kind="Note">{inner}</div>'

    raw_html = re.sub(r"<blockquote>(.*?)</blockquote>", repl_bq, raw_html, flags=re.S)

    # 3. Tables: detect .numeric, .wide, .dense, .long, tr.total
    def repl_table(m):
        tbl = m.group(0)
        rows = re.findall(r"<tr>(.*?)</tr>", tbl, flags=re.S)
        if not rows:
            return tbl
        cols = len(re.findall(r"<th\b|<td\b", rows[0]))
        cls = []
        # Check if columns 2..end are mostly numeric
        num_cells, tot_cells = 0, 0
        for r in rows[1:]:
            tds = re.findall(r"<td>(.*?)</td>", r, flags=re.S)
            for td in tds[1:]:
                t = re.sub(r"<[^>]+>", "", td).strip()
                if t:
                    tot_cells += 1
                    if re.match(r"^[+\-−$€£¥%().,\d\s\\]+$", t):
                        num_cells += 1
        if tot_cells > 0 and num_cells / tot_cells >= 0.55:
            cls.append("numeric")
        if cols >= 6:
            cls.append("wide")
        if cols >= 9:
            cls.append("dense")
        if len(rows) >= 18:
            cls.append("long")

        # Mark total / sum final row
        if len(rows) >= 3:
            last_r = rows[-1]
            first_td = re.search(r"<td>(.*?)</td>", last_r, flags=re.S)
            if first_td and re.match(r"^\s*(?:Total|Sum|Portfolio|Net)\b", re.sub(r"<[^>]+>", "", first_td.group(1)), re.I):
                tbl = tbl.rsplit("<tr>", 1)[0] + '<tr class="total">' + tbl.rsplit("<tr>", 1)[1]

        if cls:
            tbl = tbl.replace("<table>", f'<table class="{" ".join(cls)}">', 1)
        return tbl

    raw_html = re.sub(r"<table>.*?</table>", repl_table, raw_html, flags=re.S)

    # 4. Wrap Question X.Y solution blocks into <p class="problem"> + <div class="pad">
    # Split cleanly at heading boundaries
    parts = re.split(r"(<h[23]\b[^>]*>.*?</h[23]>)", raw_html, flags=re.S)
    rebuilt = []
    idx = 0
    while idx < len(parts):
        chunk = parts[idx]
        if chunk.startswith('<h3 class="is-question"'):
            rebuilt.append(chunk)
            body = parts[idx + 1] if idx + 1 < len(parts) else ""
            # Look for **Solution** or **Answer** or first split
            m_sol = re.search(r"(<p>\s*<strong>Solution[^<]*</strong>.*|<p>\s*<em>Solution.*)", body, flags=re.S | re.I)
            if m_sol:
                prob_html = body[: m_sol.start()].strip()
                sol_html = m_sol.group(1).strip()
                prob_html = re.sub(r"^<p>", '<p class="problem">', prob_html, count=1)
                sol_html = re.sub(r"^<p>\s*<strong>Solution[:.\s]*</strong>\s*", "<p>", sol_html, count=1, flags=re.I)
                rebuilt.append(f'{prob_html}\n<div class="pad">{sol_html}</div>')
            else:
                # No explicit Solution label: keep first paragraph as problem if multiple paragraphs exist
                p_match = re.match(r"^\s*(<p>.*?</p>)(.+)$", body, flags=re.S)
                if p_match:
                    prob_html = p_match.group(1).replace("<p>", '<p class="problem">', 1)
                    sol_html = p_match.group(2).strip()
                    rebuilt.append(f'{prob_html}\n<div class="pad">{sol_html}</div>')
                else:
                    rebuilt.append(f'<div class="pad">{body}</div>')
            idx += 2
            continue
        elif chunk.startswith('<h3 class="is-example"'):
            body = parts[idx + 1] if idx + 1 < len(parts) else ""
            # Put worked examples (<= 7000 chars) on computation pad
            if len(body) < 8000 and '<div class="mermaid"' not in body:
                rebuilt.append(f'<section class="pad">{chunk}{body}</section>')
            else:
                rebuilt.append(chunk + body)
            idx += 2
            continue
        else:
            rebuilt.append(chunk)
            idx += 1
    out_html = "".join(rebuilt)

    # 5. Inject chapter figures at their matching anchors
    heading_pat = re.compile(r"<h[23]\b[^>]*>.*?</h[23]>", re.I | re.S)
    for fig in manifest_figs:
        anchor = fig.get("anchor", "").strip()
        wcls = ' class="wide"' if fig.get("width") == "wide" else ""
        alt = htmllib.escape(fig.get("alt", ""))
        cap = fig.get("caption", "")
        src = "../" + fig["file"]
        fig_html = f'\n<figure{wcls}><img src="{src}" alt="{alt}"><figcaption>{cap}</figcaption></figure>\n'

        placed = False
        if anchor:
            target = anchor.lower()
            for hm in heading_pat.finditer(out_html):
                plain_h = re.sub(r"<[^>]+>", " ", hm.group(0)).lower()
                plain_h = re.sub(r"\s+", " ", plain_h)
                if target in plain_h:
                    pos = hm.end()
                    # Do not insert wide figures directly inside an open .pad/.is-example block
                    if fig.get("width") == "wide":
                        # Check if immediately preceded by <section class="pad">
                        ins = pos
                        pad_ctx = out_html[max(0, hm.start() - 30) : hm.start()]
                        if '<section class="pad">' in pad_ctx:
                            end_pad = out_html.find("</section>", pos)
                            if end_pad != -1:
                                ins = end_pad + len("</section>")
                    else:
                        m_p = re.match(r"\s*<p\b[^>]*>.*?</p>", out_html[pos:], flags=re.S)
                        ins = pos + (m_p.end() if m_p else 0)
                    out_html = out_html[:ins] + fig_html + out_html[ins:]
                    placed = True
                    break
        if not placed:
            m_pq = re.search(r"<h2[^>]*>.*?Worked Solutions", out_html, re.I | re.S)
            ins = m_pq.start() if m_pq else len(out_html)
            out_html = out_html[:ins] + fig_html + out_html[ins:]

    # 6. Merge adjacent .key theorem boxes into one ruled block (matching specimen.html 15.20/15.21)
    out_html = re.sub(r"</div>\s*<div class=\"key\">", "\n", out_html)

    return out_html


def md_to_html(md_path: Path, ch_num: int, manifest_figs: list):
    raw = md_path.read_text(encoding="utf-8")
    title, thesis, toc_items, body_md = extract_opener(raw, ch_num)

    # Shield fenced code blocks (python, mermaid, ascii diagrams)
    code_store = {}
    def repl_fence(m):
        lang = (m.group(1) or "").strip().lower()
        code = m.group(2).rstrip("\n")
        key = f"@@CODEBLOCK_{len(code_store)}@@"
        lines = code.splitlines() or [""]
        max_len = max(len(l) for l in lines)
        if lang == "mermaid":
            code_store[key] = f'<figure class="mermaid-fig"><div class="mermaid">{htmllib.escape(code)}</div></figure>'
        elif lang == "python":
            cls = ["sourceCode"]
            if max_len > 74:
                cls.append("wide")
            if max_len > 98:
                cls.append("softwrap")
            code_store[key] = f'<pre class="{" ".join(cls)}"><code>{highlight_python(code)}</code></pre>'
        else:
            is_diag = any(ch in code for ch in ["┌", "┐", "└", "┘", "─", "│", "├", "+--", "-->", "═"])
            cls = ["diagram"] if is_diag else []
            if max_len > 74:
                cls.append("wide")
            if max_len > 98 and not is_diag:
                cls.append("softwrap")
            c_attr = f' class="{" ".join(cls)}"' if cls else ""
            code_store[key] = f"<pre{c_attr}><code>{htmllib.escape(code)}</code></pre>"
        return f"\n\n{key}\n\n"

    body_md = re.sub(r"```([^\n`]*)\n(.*?)```", repl_fence, body_md, flags=re.S)

    # Shield inline code spans
    inline_code = {}
    def repl_icode(m):
        key = f"@@ICODE_{len(inline_code)}@@"
        inline_code[key] = f"<code>{htmllib.escape(m.group(1))}</code>"
        return key
    body_md = re.sub(r"`([^`\n]+)`", repl_icode, body_md)

    # Shield display math $$...$$ (split multi-tag, handle \boxed -> .key)
    disp_store = {}
    def repl_disp(m):
        expr = m.group(1).strip()
        chunks = split_multi_tag_math(expr)
        rendered_chunks = []
        for c in chunks:
            unwrapped, was_boxed = unwrap_top_boxed(c)
            wide_hint = ' wide' if len(unwrapped) > 108 and r"\begin{array}" not in unwrapped else ''
            esc_expr = htmllib.escape(unwrapped, quote=False)
            if was_boxed:
                rendered_chunks.append(f'<div class="key">$${esc_expr}$$</div>')
            else:
                rendered_chunks.append(f'<div class="math-block{wide_hint}">$${esc_expr}$$</div>')
        key = f"@@DISPMATH_{len(disp_store)}@@"
        disp_store[key] = "\n".join(rendered_chunks)
        return f"\n\n{key}\n\n" if "\n" in m.group(0) or len(chunks) > 1 or r"\boxed{" in m.group(1) else key

    body_md = re.sub(r"\$\$(.*?)\$\$", repl_disp, body_md, flags=re.S)

    # Protect inline $ vs literal currency $ AND shield valid inline $...$ from markdown underscore/asterisk mangling!
    body_md = protect_currency_and_inline_math(body_md)
    imath_store = {}
    def repl_imath(m):
        key = f"@@IMATH_{len(imath_store)}@@"
        imath_store[key] = m.group(0)
        return key
    body_md = re.sub(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", repl_imath, body_md)

    # Ensure tight bullet/numbered lists following prose lines render as proper HTML lists
    body_md = re.sub(r"([^\n>])\n([-*] |\d+\. )", r"\1\n\n\2", body_md)

    # Convert remaining clean Markdown to HTML
    md_conv = markdown.Markdown(extensions=["tables", "sane_lists", "nl2br" if False else "extra"])
    body_html = md_conv.convert(body_md)

    # Restore tokens cleanly (removing <p> wrappers around block placeholders)
    for key, val in code_store.items():
        body_html = body_html.replace(f"<p>{key}</p>", val).replace(key, val)
    for key, val in disp_store.items():
        body_html = body_html.replace(f"<p>{key}</p>", val).replace(key, val)
    for key, val in imath_store.items():
        body_html = body_html.replace(key, htmllib.escape(val, quote=False))
    for key, val in inline_code.items():
        body_html = body_html.replace(key, val)

    body_html = classify_and_polish_html(body_html, ch_num, manifest_figs)

    # Build opener
    toc_li = "\n".join(f"<li><span>{i+1}</span>{convert_inline_md(t)}</li>" for i, t in enumerate(toc_items))
    toc_cls = ' class="contents compact"' if len(toc_items) > 16 else ' class="contents"'
    safe_title = htmllib.escape(title)
    running = f"{ch_num}  {safe_title}"
    if len(running) > 56:
        running = running[:53] + "..."

    full_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chapter {ch_num}: {safe_title}</title>
<link rel="stylesheet" href="../vendor/katex/katex.min.css">
<link rel="stylesheet" href="../monograph.css">
<style>
@page{{
  @top-right{{content:"{running}";font:400 7.5pt Archivo;color:#565956;vertical-align:bottom;padding:0 20mm 6mm 0}}
  @bottom-right{{content:"{ch_num}–" counter(page)}}
}}
.opener{{display:flex;flex-direction:column;justify-content:flex-start;overflow:hidden}}
.opener .contents{{position:static;left:auto;right:auto;bottom:auto;margin:auto 20mm 15mm calc(20mm + var(--hang));padding-top:4mm;font-size:8.4pt;line-height:1.42}}
.opener .contents.compact{{font-size:7.8pt;line-height:1.34;margin-bottom:13mm}}
.opener .thesis{{margin-bottom:3mm}}
.math-block{{margin:0}}
.math-block.wide .katex-display{{margin-left:calc(-1*var(--hang));width:calc(var(--hang) + var(--text))}}
.math-block.wide .katex-display>.katex{{padding-left:0}}
.pad .math-block.wide .katex-display,.key .katex-display.wide,.pad .katex-display.wide{{margin-left:0 !important;width:100% !important}}
.pad .math-block.wide .katex-display>.katex{{padding-left:5mm}}
figure.mermaid-fig{{margin:5mm 0 6mm;break-inside:avoid}}
figure.mermaid-fig.wide{{margin-left:calc(-1*var(--hang));width:calc(var(--hang) + var(--text))}}
figure.mermaid-fig svg{{max-width:100%;height:auto;display:block}}
pre.softwrap{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:7.3pt;line-height:1.34}}
table{{max-width:100%}}
.pad table.wide,.pad figure.wide,.pad pre.wide{{margin-left:0;width:100%}}
@media print{{
  .opener{{page-break-after:always}}
}}
</style>
<script defer src="../vendor/katex/katex.min.js"></script>
<script defer src="../vendor/katex/auto-render.min.js"></script>
<script defer src="../vendor/mermaid/mermaid.min.js"></script>
</head>
<body>
<section class="opener">
<img class="plate" src="../figures/ch{ch_num:02d}_plate.svg" alt="Chapter {ch_num} geometric motif">
<header><div class="chapter">{ch_num}</div><h1>{convert_inline_md(title)}</h1></header>
<p class="thesis">{convert_inline_md(thesis)}</p>
<ol{toc_cls}>
{toc_li}
</ol>
</section>
{body_html}
<script>
window.__renderReady = false;
window.addEventListener('DOMContentLoaded', async () => {{
  try {{
    if (window.mermaid && document.querySelectorAll('.mermaid').length) {{
      mermaid.initialize({{
        startOnLoad: false,
        theme: 'base',
        securityLevel: 'loose',
        flowchart: {{ useMaxWidth: true, htmlLabels: true, curve: 'basis' }},
        themeVariables: {{
          background: '#FFFFFF',
          primaryColor: '#F3F2EE',
          primaryBorderColor: '#111211',
          primaryTextColor: '#111211',
          lineColor: '#111211',
          secondaryColor: '#EEF4E0',
          tertiaryColor: '#FAF9F5',
          fontFamily: 'Archivo, sans-serif',
          fontSize: '11px'
        }}
      }});
      await mermaid.run({{ querySelector: '.mermaid' }});
    }}
  }} catch (e) {{ window.__mermaidErr = String(e); }}

  if (window.renderMathInElement) {{
    renderMathInElement(document.body, {{
      delimiters: [
        {{left: '$$', right: '$$', display: true}},
        {{left: '$', right: '$', display: false}}
      ],
      macros: {{'\\\\answer': '\\\\htmlClass{{answer}}{{\\\\mathbf{{#1}}}}'}},
      trust: c => c.command === '\\\\htmlClass',
      strict: false
    }});
  }}
  if (document.fonts && document.fonts.ready) await document.fonts.ready;

  // Auto-promote overflowing display equations, tables, pre blocks, and mermaid diagrams to .wide or scale gently
  const mmToPx = 96 / 25.4;
  const textPx = 136 * mmToPx;
  const widePx = 170 * mmToPx;

  document.querySelectorAll('.katex-display').forEach(kd => {{
    const k = kd.querySelector('.katex');
    const htmlEl = kd.querySelector('.katex-html');
    if (!k || !htmlEl) return;
    const base = htmlEl.querySelector('.base');
    const tag = htmlEl.querySelector('.tag');
    const contentW = (base ? base.getBoundingClientRect().width : htmlEl.scrollWidth) + (tag ? tag.getBoundingClientRect().width + 24 : 0) + 24;
    const canWide = !kd.closest('.key') && !kd.closest('.pad');
    if (contentW > textPx && canWide) kd.classList.add('wide');
    const maxW = kd.classList.contains('wide') || kd.closest('.wide') ? widePx : textPx;
    if (contentW > maxW) {{
      const scale = Math.max(0.65, (maxW - 6) / contentW);
      k.style.fontSize = (1.13 * scale).toFixed(3) + 'em';
    }}
  }});

  document.querySelectorAll('figure.mermaid-fig').forEach(f => {{
    const svg = f.querySelector('svg');
    if (svg) {{
      const rect = svg.getBoundingClientRect();
      if (rect.width > textPx + 4) f.classList.add('wide');
    }}
  }});

  document.querySelectorAll('table').forEach(t => {{
    if (t.scrollWidth > textPx + 4 && !t.closest('.pad')) t.classList.add('wide');
    if (t.scrollWidth > widePx + 2) t.classList.add('dense');
  }});

  document.querySelectorAll('pre').forEach(p => {{
    if (p.scrollWidth > textPx + 4 && !p.closest('.pad')) p.classList.add('wide');
    if (p.scrollWidth > widePx + 2) p.classList.add('softwrap');
  }});

  window.__renderReady = true;
}});
</script>
</body>
</html>
"""
    return ch_num, safe_title, full_html


def main():
    manifests = load_manifests()
    md_files = sorted(ROOT.glob("Chapter_*.md"))
    only_chs = {int(a) for a in sys.argv[1:]} if len(sys.argv) > 1 else None

    metadata = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 794, "height": 1123})
        for md_path in md_files:
            ch_num = int(md_path.name.split("_")[1])
            if only_chs and ch_num not in only_chs:
                continue
            _, ch_title, html_str = md_to_html(md_path, ch_num, manifests.get(ch_num, []))
            html_file = HTML_DIR / f"ch{ch_num:02d}.html"
            html_file.write_text(html_str, encoding="utf-8")

            pdf_name = md_path.stem.replace("_Mastery", "") + ".pdf"
            pdf_path = PDF_DIR / pdf_name

            page.goto(html_file.resolve().as_uri(), wait_until="load")
            page.wait_for_function("window.__renderReady === true", timeout=30000)
            stats = page.evaluate("""() => {
              const errs = [...document.querySelectorAll('.katex-error')].map(e => e.textContent.slice(0, 80));
              const bodyRect = document.body.getBoundingClientRect();
              const maxRight = bodyRect.right + 6;
              const overflows = [];
              document.querySelectorAll('.katex-display, table, pre, figure svg, h2, h3').forEach(el => {
                if (el.closest('.opener')) return;
                const r = el.getBoundingClientRect();
                if (r.right > maxRight) overflows.push(el.tagName + ':' + Math.round(r.right - bodyRect.right) + 'px');
              });
              return { katexErrors: errs.length, errSamples: errs.slice(0, 3), overflows: overflows.slice(0, 5), mErr: window.__mermaidErr || '' };
            }""")
            page.pdf(path=str(pdf_path), format="A4", print_background=True, prefer_css_page_size=True)
            print(f"Ch {ch_num:02d} -> {pdf_name} | katexErr={stats['katexErrors']} | overflow={len(stats['overflows'])} {stats['overflows'][:2]} {stats['errSamples'][:2]}", flush=True)
            metadata.append({"chapter": ch_num, "title": ch_title, "pdf": str(pdf_path), "stats": stats})
        browser.close()

    if not only_chs:
        (DESIGN / "build_report.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print("Done building all 37 chapter PDFs.")


if __name__ == "__main__":
    main()
