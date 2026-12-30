# Strict Black-Text-on-White PDF Design Specification (Monochrome Tables, Colour Strictly in Charts)

Use this specification alongside `scripts/build_bw_report_pdf.py` whenever compiling publication-ready research papers, policy reports, white papers, or executive briefs to PDF.

---

## 1. Visual Hierarchy & Colour Discipline

1. **Pure Black Text on White Background (`#000000` on `#FFFFFF`):**
   - Body prose, section headings (`h1`–`h4`), title block, abstract/executive summary box, blockquotes, running headers/footers, equations, captions, footnotes, and References MUST all render in pure black ink (`#000000`, with subtle `#333333`/`#444444` permitted only for quiet running header/footer text) on a pure `#FFFFFF` white page.
   - Zero coloured section headings, zero coloured callout banners, zero multicolour text accents.
2. **Tables MUST Also Be Strictly Black and White (Uniform Monochrome Booktabs):**
   - **No coloured table headers** (no navy, teal, blue, or green fills).
   - **No coloured highlight rows** (no light blue or green row tints).
   - Use classic academic **booktabs monochrome styling** (already built into `BW_ACADEMIC_CSS` in `scripts/build_bw_report_pdf.py`):
     - `1.2pt solid #000000` top and bottom table rules.
     - `0.8pt solid #000000` rule beneath `<thead>`, with bold `#000000` text on `#F2F2F2` neutral light grey (or `#FFFFFF` white).
     - `0.4pt solid #CCCCCC` horizontal dividers between body rows; zero vertical cell borders.
     - Subtle neutral `#FAFAFA` alternating rows and `#EFEFEF` neutral grey with bold `#000000` text + `0.6pt solid #000000` rules for total/summary rows (`tr.total-row` or `tr.highlight-row`).
     - Tabular numerals (`font-variant-numeric: tabular-nums`) and right-aligned numeric columns (`class="num"`).
3. **Restrained Colour Strictly in Charts & Data Visualisations:**
   - Charts, maps, diagrams, and plots (`<figure><img ...>`) MAY use restrained, colourblind-safe professional palettes (e.g., muted navy `#1B365D`, teal `#0F766E`, slate `#475569`, muted crimson `#B91C1C`, ochre `#B45309`) on pure `#FFFFFF` white chart backgrounds.
   - Render charts at high resolution (**300 DPI PNG** or crisp vector SVG), with pure black (`#000000`) axis labels, clear titles, zero text collisions, and explicit `"Author's computation"` tags whenever plotted values are derived.
   - Never include em dashes inside chart titles, axis labels, legends, or chart footers.

---

## 2. Print Pagination & HTML Safety Rules

- **Page geometry:** A4 portrait (`22mm 20mm 22mm 20mm`), static CSS `@page` running headers and `"Page X of Y"` counter in `@bottom-right`, suppressed header on `:first` page. (Avoid CSS `string-set` / `string()`, which headless Chrome does not render reliably.)
- **Break hygiene:** Apply `break-after: avoid` on all headings (`h1`–`h4`), `break-inside: avoid` on `.table-wrap`, `figure`, `.eq-block`, and `blockquote`, and `orphans: 3; widows: 3` on `<p>`. Start `References` on a fresh page (`class="page-break"`) when appropriate.
- **Strict HTML entity & currency hygiene:**
  - Always escape `<`, `>`, and `&` inside prose and tables (`&lt;`, `&gt;`, `&amp;`).
  - Use explicit ISO currency codes (`USD`, `EUR`, `GBP`, `NGN`) rather than ambiguous bare `$` symbols (prevents accidental KaTeX/Markdown math rendering and clarifies currency across international audiences).
  - Use proper typographic minus (`&minus;`, U+2212) for negative numbers, en dash (`&ndash;`, U+2013) for numeric ranges (`2020–2025`, `4–7%`), and multiplication sign (`&times;`) for multiples (`3.80×`).
  - **Zero em dashes** anywhere in HTML, CSS `@page` strings, tables, captions, or References.

---

## 3. Mandatory Post-Compile Visual Verification

Never hand off a compiled PDF without visually checking rendered pages:
1. Run `pdfinfo <output.pdf>` to verify page count and zero build errors.
2. Run `pdftotext <output.pdf> - | rg "—"` to verify **zero em dashes** inside the compiled binary PDF text.
3. Render Page 1, at least one table page, one chart page, and the References page to PNGs using `pdftoppm -png -r 140 -f <N> -l <N> <output.pdf> preview` and visually inspect every rendered PNG via `view_file` to confirm:
   - Pure black text on white background across prose and tables (zero accidental colour in tables or headings).
   - No clipped charts, overlapping axis labels, orphaned headings, or awkward page splits.
   - Clean citation rendering (superscripts/brackets/author-date) and aligned References.
