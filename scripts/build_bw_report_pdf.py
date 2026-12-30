#!/usr/bin/env python3
"""
Strict Monochrome Black-Text-on-White Academic & Report PDF Compiler.

Design rules strictly enforced:
  - Pure #000000 black text on #FFFFFF white page background for ALL prose, headings,
    abstracts, callouts, headers, footers, AND ALL TABLES.
  - Tables use uniform monochrome black-and-white academic booktabs styling (bold black
    headers on white/light-neutral grey, crisp 1.2pt top/bottom black rules, 0.7pt header
    rule, subtle neutral grey row dividers, zero coloured headers or tinted highlight rows).
  - Restrained professional colour is permitted STRICTLY inside embedded charts and data
    visualisations (<figure><img ...>).
  - Automated pre-compile QA gate fails on any em dash, unescaped XML character, or
    (optionally) inline bold bloat / mid-essay bullet lists in narrative prose.

Usage:
  python3 build_bw_report_pdf.py --html report.html --pdf report.pdf
  python3 build_bw_report_pdf.py --html report.html --pdf report.pdf --strict
"""

import argparse
import base64
import re
import subprocess
from pathlib import Path


BW_ACADEMIC_CSS = """
@page {
  size: A4 portrait;
  margin: 22mm 20mm 22mm 20mm;
  @top-left {
    content: "";
    font-family: "Georgia", "Liberation Serif", "Times New Roman", serif;
    font-size: 8.5pt;
    color: #333333;
    border-bottom: 0.5pt solid #CCCCCC;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }
  @top-right {
    content: "";
    font-family: "Georgia", "Liberation Serif", "Times New Roman", serif;
    font-size: 8.5pt;
    color: #333333;
    border-bottom: 0.5pt solid #CCCCCC;
    padding-bottom: 4pt;
    margin-bottom: 8pt;
  }
  @bottom-left {
    content: "";
    font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 7.5pt;
    color: #444444;
    border-top: 0.5pt solid #CCCCCC;
    padding-top: 4pt;
  }
  @bottom-right {
    content: "Page " counter(page) " of " counter(pages);
    font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 8pt;
    font-weight: 600;
    color: #000000;
    border-top: 0.5pt solid #CCCCCC;
    padding-top: 4pt;
  }
}

@page :first {
  @top-left { content: none; border: none; }
  @top-right { content: none; border: none; }
}

* { box-sizing: border-box; }

html, body {
  background: #FFFFFF;
  color: #000000;
  font-family: "Georgia", "Liberation Serif", "DejaVu Serif", "Times New Roman", serif;
  font-size: 10.2pt;
  line-height: 1.52;
  margin: 0;
  padding: 0;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}

/* Title Header Block: Pure black ink on white paper */
.title-block {
  border-top: 2pt solid #000000;
  border-bottom: 1pt solid #000000;
  padding: 10pt 0 9pt 0;
  margin-bottom: 11pt;
}

.doc-type-kicker {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 8.2pt;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #000000;
  margin-bottom: 4pt;
}

h1.paper-title {
  font-family: "Georgia", "Liberation Serif", serif;
  font-size: 16.5pt;
  font-weight: 700;
  line-height: 1.22;
  color: #000000;
  margin: 0 0 6pt 0;
}

.paper-subtitle {
  font-size: 10.3pt;
  font-style: italic;
  color: #000000;
  margin: 0 0 7pt 0;
}

.meta-line {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 8.5pt;
  color: #000000;
  line-height: 1.40;
  margin: 1.5pt 0;
}

/* Abstract / Executive Summary Box: Pure black border and ink on white */
.abstract-box {
  border: 0.8pt solid #000000;
  padding: 9pt 11pt;
  margin: 9pt 0 13pt 0;
  background: #FFFFFF;
}

.abstract-box .abstract-heading {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 8.8pt;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #000000;
  margin-bottom: 4pt;
}

.abstract-box p {
  font-size: 9.2pt;
  line-height: 1.42;
  color: #000000;
  margin: 0 0 5pt 0;
  text-align: justify;
}

.abstract-box .keywords {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 8.5pt;
  color: #000000;
  margin-top: 6pt;
  border-top: 0.5pt solid #CCCCCC;
  padding-top: 5pt;
}

/* Section Headings: Strict pure black on white */
h1, h2, h3, h4 {
  color: #000000;
  break-after: avoid;
  page-break-after: avoid;
}

h2 {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 12.2pt;
  font-weight: 700;
  border-bottom: 0.9pt solid #000000;
  padding-bottom: 3pt;
  margin: 18pt 0 8pt 0;
}

h3 {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 10.6pt;
  font-weight: 700;
  margin: 13pt 0 5pt 0;
}

h4 {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 9.8pt;
  font-weight: 700;
  font-style: italic;
  margin: 9pt 0 3pt 0;
}

p {
  color: #000000;
  margin: 0 0 7.5pt 0;
  text-align: justify;
  orphans: 3;
  widows: 3;
}

sup {
  font-size: 0.70em;
  line-height: 0;
  vertical-align: super;
  color: #000000;
}

strong, b { color: #000000; font-weight: 700; }
em, i { color: #000000; font-style: italic; }

blockquote {
  border-left: 1.8pt solid #000000;
  padding: 4pt 10pt;
  margin: 9pt 0;
  color: #000000;
  background: #FFFFFF;
  font-size: 9.6pt;
  break-inside: avoid;
}

code {
  font-family: "DejaVu Sans Mono", "Liberation Mono", monospace;
  font-size: 8.8pt;
  color: #000000;
  background: #F4F4F4;
  padding: 1pt 3pt;
  border-radius: 2pt;
}

.eq-block {
  font-family: "Georgia", "Liberation Serif", serif;
  font-size: 10pt;
  text-align: center;
  margin: 9pt 0;
  padding: 6pt 10pt;
  border-top: 0.5pt solid #000000;
  border-bottom: 0.5pt solid #000000;
  color: #000000;
  break-inside: avoid;
}

/* Tables: Strict monochrome black-and-white booktabs uniformity (zero colour!) */
.table-wrap {
  margin: 12pt 0 14pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}

.table-caption {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 9.2pt;
  font-weight: 700;
  color: #000000;
  margin-bottom: 4pt;
}

table {
  width: 100%;
  border-collapse: collapse;
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 8.2pt;
  font-variant-numeric: tabular-nums;
  line-height: 1.32;
  color: #000000;
  background-color: #FFFFFF;
  border-top: 1.2pt solid #000000;
  border-bottom: 1.2pt solid #000000;
}

thead th {
  background-color: #F2F2F2;
  color: #000000;
  font-weight: 700;
  text-align: left;
  padding: 5.5pt 6pt;
  border-bottom: 0.8pt solid #000000;
  border-left: none;
  border-right: none;
}

thead th.num, tbody td.num {
  text-align: right;
}

tbody td {
  padding: 4.5pt 6pt;
  border-bottom: 0.4pt solid #CCCCCC;
  border-left: none;
  border-right: none;
  color: #000000;
  background-color: #FFFFFF;
  vertical-align: top;
}

tbody tr:nth-child(even) td {
  background-color: #FAFAFA;
}

tbody tr.highlight-row td,
tbody tr.total-row td {
  background-color: #EFEFEF;
  font-weight: 700;
  border-top: 0.6pt solid #000000;
  border-bottom: 0.6pt solid #000000;
}

.table-note {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 7.7pt;
  color: #000000;
  margin-top: 3.5pt;
  line-height: 1.35;
}

/* Figures: Restrained colour permitted strictly inside chart images; pure black captions */
figure {
  margin: 13pt 0 14pt 0;
  padding: 0;
  break-inside: avoid;
  page-break-inside: avoid;
  text-align: center;
}

figure img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto;
  border: 0.4pt solid #CCCCCC;
}

figcaption {
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  font-size: 8.2pt;
  color: #000000;
  text-align: left;
  margin-top: 5pt;
  line-height: 1.38;
}

/* References: Clean hanging indent, pure black on white */
.references p {
  padding-left: 20pt;
  text-indent: -20pt;
  font-size: 8.8pt;
  line-height: 1.42;
  margin-bottom: 5pt;
  text-align: left;
}

.page-break {
  page-break-before: always;
  break-before: page;
}
"""


def inline_images_base64(html_str: str, base_dir: Path) -> str:
    """Embed local PNG/SVG/JPG image srcs as base64 data URIs so HTML is self-contained."""
    def repl(match):
        src = match.group(1)
        if src.startswith("data:") or src.startswith("http"):
            return match.group(0)
        p = Path(src)
        if not p.is_absolute():
            p = (base_dir / src).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Embedded image not found: {p}")
        ext = p.suffix.lower().lstrip(".")
        mime = "image/png" if ext == "png" else ("image/jpeg" if ext in ("jpg", "jpeg") else "image/svg+xml")
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return f'src="data:{mime};base64,{b64}"'

    return re.sub(r'src="([^"]+)"', repl, html_str)


def validate_html_strict(html_text: str, check_prose_rules: bool = True) -> None:
    """Fail compilation on em dashes, unescaped XML characters, or (in strict mode) prose bloat."""
    errors = []
    em_hits = re.findall(r"(?:\u2014|&mdash;|&#8212;| -- )", html_text)
    if em_hits:
        errors.append(f"Em dashes forbidden ({len(em_hits)} found)")

    body_only = re.sub(r"<style>.*?</style>", "", html_text, flags=re.S)
    valid_tag_re = re.compile(
        r"</?(?:!doctype\s+html|html|head|meta|title|body|div|h1|h2|h3|h4|p|ol|ul|li|strong|em|b|i|code|sub|sup|br|table|thead|tbody|tr|th|td|figure|img|figcaption|blockquote|span|a)(?:\s+[^<>]*)?/?>",
        flags=re.I,
    )
    stripped = valid_tag_re.sub("", body_only)
    if re.search(r"<", stripped):
        errors.append("Unescaped '<' found outside valid HTML tags")
    if re.search(r">", stripped):
        errors.append("Unescaped '>' found outside valid HTML tags")
    bad_amp = re.findall(r"&(?![A-Za-z]+;|#\d+;|#x[0-9a-fA-F]+;)", stripped)
    if bad_amp:
        errors.append(f"Unescaped '&' found outside valid HTML entities ({len(bad_amp)})")

    if check_prose_rules:
        ref_pos = body_only.find(">References<")
        prose_area = body_only[:ref_pos] if ref_pos > 0 else body_only
        prose_area = re.sub(r"<table.*?</table>", "", prose_area, flags=re.S)
        prose_area = re.sub(r"<figure.*?</figure>", "", prose_area, flags=re.S)
        bold_in_p = sum(len(re.findall(r"<(?:strong|b)\b", m.group(1))) for m in re.finditer(r"<p[^>]*>(.*?)</p>", prose_area, flags=re.S))
        li_in_prose = len(re.findall(r"<li\b", prose_area))
        if bold_in_p > 0:
            errors.append(f"Inline bold tags inside narrative <p> paragraphs ({bold_in_p}); strip bold out of body prose")
        if li_in_prose > 0:
            errors.append(f"Bullet/numbered list items (<li>) in narrative prose ({li_in_prose}); convert to prose paragraphs or tables")

    if errors:
        raise ValueError("PDF PRE-COMPILE QA FAILED:\n  - " + "\n  - ".join(errors))


def compile_html_to_pdf(html_path: Path, pdf_path: Path, strict: bool = False):
    raw_html = html_path.read_text(encoding="utf-8")
    validate_html_strict(raw_html, check_prose_rules=strict)
    inlined = inline_images_base64(raw_html, html_path.parent)
    standalone_path = html_path.with_suffix(".standalone.html")
    standalone_path.write_text(inlined, encoding="utf-8")

    cmd = [
        "google-chrome",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        f"file://{standalone_path.resolve()}",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    pages = [line for line in info.splitlines() if line.startswith("Pages:")]
    pg_str = pages[0] if pages else "Pages: ?"
    print(f"Compiled B&W PDF: {pdf_path} ({pdf_path.stat().st_size // 1024} KB, {pg_str})")


def main():
    ap = argparse.ArgumentParser(description="Compile pure black-on-white HTML manuscript (with B&W tables and colour-only charts) to PDF.")
    ap.add_argument("--html", required=True, help="Input HTML path")
    ap.add_argument("--pdf", required=True, help="Output PDF path")
    ap.add_argument("--strict", action="store_true", help="Enforce zero inline bold and zero bullet lists in narrative prose")
    args = ap.parse_args()
    compile_html_to_pdf(Path(args.html), Path(args.pdf), strict=args.strict)


if __name__ == "__main__":
    main()
