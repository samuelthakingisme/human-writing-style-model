# Document Design, Typography, Table & Slide Master Guide

Distilled from **69 official styling manuals, typography treatises, data-visualisation guides, and consulting presentation standards** collected in the Document Design Corpus (Butterick's *Practical Typography*, Simon Fear's *booktabs* manual, World Bank Group Publications Editorial Style Guide 2020 & 2016, European Commission DGT English Style Guide, EU Interinstitutional Style Guide, EIB Style Guide 2024, OSCE Editorial Style Guide, Global Partnership for Education Editorial Style Guide 2026, U.S. GPO Style Manual, Tufte-LaTeX Handout & Book Design Guides, KOMA-Script, Microtype, Level 27 Chambers Legal Typography Guide, Claus Wilke's *Fundamentals of Data Visualization*, McKinsey/BCG/Bain MBB Consulting Slide Standards, USWDS, GOV.UK Design System, MDN CSS `@page`, UN Editorial Manual, and Nature Portfolio Formatting Guide).

All design prescriptions below integrate institutional best practices with the **Strict Monochrome Publication Standard**: pure `#000000` black ink on `#FFFFFF` white paper for all prose, headings, metadata, headers, footers, AND **all tables**, keeping restrained colour strictly inside charts and data visualisations, with **zero em dashes**.

---

## 1. Typography Foundations (Butterick, World Bank, Legal & Academic Manuals)

1. **Four Governing Parameters of Body Text** (Butterick):
   - **Point size:** `10pt to 11.5pt` for printed PDFs and Word reports (`10.5pt` is the institutional sweet spot; `12pt` only for legacy legal/Word templates; `12pt to 16pt` for presentation slide body copy; `15px to 20px` on web). Never drop prose below `9pt`.
   - **Line spacing (leading):** `120% to 145%` of body point size (`line-height: 1.32 to 1.42` in CSS; `Exactly 14pt to 15.5pt` or `Multiple 1.15` in Word, avoiding Word's single/1.5/double defaults which map to `117%`, `175%`, and `233%`).
   - **Line length (measure):** `45 to 90` characters per line including spaces, with the reading sweet spot at `62 to 78` characters per line in single-column reports and `42 to 55` characters per line in two-column journals.
   - **Typeface restraint:** Limit any document to **at most 2 complementary font families** (e.g., high-legibility serif body such as Georgia / Source Serif 4 / Liberation Serif paired with clean sans-serif headings/tables such as Inter / Source Sans 3 / Liberation Sans). Never mix 5+ typefaces ("font soup"), never underline non-link text, and never combine bold and italic on the same phrase.
2. **Visual Hierarchy & Heading Scale:**
   - Establish crisp, unmistakable typographic steps: `H1 / body >= 1.45x to 2.0x` (e.g., `17pt to 20pt` for `10.5pt` body), `H2 / body >= 1.20x to 1.40x` (`13pt to 14pt`), `H3 / body >= 1.08x to 1.15x` (`11.5pt` bold).
   - Add **more space above a heading than below it** (e.g., `18pt` top margin, `6pt` bottom margin) so each heading visually binds to the section it introduces.
   - Always apply `break-after: avoid` / `page-break-after: avoid` (Word: "Keep with next") on headings, table titles, and figure titles, plus `widows: 3; orphans: 3` on body paragraphs.
   - Restrict ALL CAPS strictly to short labels under one line (`<= 40` chars) with `5% to 10%` letter-spacing (`0.05em to 0.08em`).
3. **Micro-Typography & Clean Prose:**
   - Use typographic quotation marks and single spaces after sentences.
   - Avoid bold walls (`bold_ratio <= 0.12` in prose; `0` inline `<strong>` inside narrative paragraphs) and avoid centered multi-line prose.
   - Enforce **zero em dashes** (`U+2014`) across every element: headings, text, tables, captions, charts, headers, footers, and references.

---

## 2. Page Geometry, Margins & Whitespace Discipline

1. **Standard Page Sizes:**
   - Print reports & policy monographs: **A4** (`210mm x 297mm`, aspect `0.707`) or **US Letter** (`8.5in x 11in`, aspect `0.773`).
   - Consulting & executive slide decks: **16:9 widescreen** (`13.333in x 7.5in`, aspect `1.778`).
2. **Generous, Balanced Margins:**
   - Portrait reports & Word documents: `20mm to 26mm` (`0.8in to 1.0in`) on all sides (`10% to 13%` of page width horizontally, `8% to 10%` vertically), with left/right margin symmetry `>= 0.90`.
   - Wide-margin research memos (Butterick/Tufte): up to `1.25in to 1.5in` left/right to keep the measure inside `65 to 75` characters without switching to two columns.
   - Consulting slides: `0.45in to 0.65in` outer safe zone (`4% to 6%` of slide dimensions) with strict alignment to a 2-column, 3-column, or 12-column grid.
3. **Whitespace & Pacing:**
   - Target `65% to 84%` white background pixels on printed report pages and `>= 55%` clean open whitespace on executive slides.
   - Keep running headers (subtle `8pt to 8.5pt` neutral charcoal `#444444` with thin `0.5pt` hairline rule) and page numbers (`Page X of Y` or centered/right page number in footer) consistent on every interior page, suppressed on page 1 (`@page :first`).

---

## 3. Publication-Quality Monochrome Tables (Simon Fear `booktabs` + User Uniformity Standard)

Simon Fear's two golden rules for publication-quality tables are universal across economics, finance, policy, and STEM:

1. **Never, ever use vertical rules.** Vertical lines create visual cages that slow horizontal eye scanning.
2. **Never use double rules** (and never wrap tables in full boxed grids).

Combined with the **Strict Monochrome Uniformity Standard**:
- **Zero coloured table headers, zero tinted banners, zero coloured text inside tables.** Every table uses `#000000` black text on `#FFFFFF` white background.
- **Exactly three horizontal rule weights:**
  - `\toprule` (`1.5pt solid #000000`) above the header row.
  - `\midrule` (`0.75pt solid #000000`) between header row and table body.
  - `\bottomrule` (`1.5pt solid #000000`) below the last row (with an optional `0.75pt solid #000000` rule above a bold Total/Summary row).
- **Subtle monochrome zebra striping (optional):** Pure `#FFFFFF` and ultra-light neutral grey `#F5F5F5` (or `#F7F7F7`) strictly for wide multi-row tables; never chromatic tints.
- **Numeric typography:** Always enable `font-variant-numeric: tabular-nums;`, right-align every numeric column, left-align text columns, keep units in the column header (`USD/MWh`, `%`, `GW`), and place concise `Source:` and `Note:` lines immediately beneath the bottom rule in `8pt to 8.5pt` black/dark-grey text.
- **Pagination:** Repeat `<thead>` cleanly on multi-page tables (`display: table-header-group;`) and prevent mid-row page splits (`tr { break-inside: avoid; }`).

---

## 4. Charts & Data Visualisations (Claus Wilke + Colour Discipline)

- **Colour lives strictly inside charts and visualisations** (never in prose headings, callout boxes, or table headers).
- **White figure canvas:** Always render charts on pure `#FFFFFF` backgrounds at `>= 300 DPI` (or crisp SVG), framed cleanly without heavy outer boxes or dark backgrounds.
- **Restrained, colourblind-safe palettes** (Wilke): Use at most 3 to 5 muted, perceptually distinct hues (e.g., Okabe-Ito or muted Navy `#1B365D`, Teal `#0072B2`, Amber `#D55E00`, Slate `#6C757D`, Forest `#009E73`), encoding the focal series with a single accent colour and baseline comparators in neutral greys.
- **Proportional ink & zero 3D:** Bar charts always start at zero; never use 3D perspective, pie charts with >4 slices, or cluttered gridlines.
- **Readable labels:** Axis labels and annotations must stay `>= 8pt to 9pt` at final printed width (never microscopic), with direct series labels preferred over detached legends.
- **Attribution:** Every figure carries a numbered black-text caption (`Figure 1. ...`) and explicit source line (`Source: IEA WEO 2026; Author's computation.`).

---

## 5. Consulting & Executive Slide Deck Standards (McKinsey, BCG, Bain MBB Craft)

1. **Pyramid Principle & Answer-First Flow (Barbara Minto):** Lead with the governing recommendation in an Executive Summary slide (slide 2), followed by MECE (Mutually Exclusive, Collectively Exhaustive) supporting sections, detail evidence slides, and backup appendix slides.
2. **Action Titles (The Horizontal-Logic Test):** Every content slide opens with a single-sentence **action title** (1 to 2 lines, `18pt to 22pt` bold) that states the quantified takeaway ("so-what"), NOT a generic topic label ("Market Overview"). Reading the slide titles alone in sequence must narrate the entire argument.
3. **Density & Cognitive Load:** Target `45 to 100` words per content slide (hard ceiling `140` words). Prefer one focal chart, structured 2-to-3-column comparison, or clean table per slide over dense prose blocks.
4. **Source & Footnote Discipline:** Place exact data sources and methodology notes in an `8pt to 9pt` footer bar anchored along the bottom margin of every data slide, paired with consistent slide numbering.

---

## 6. Microsoft Word (`.docx`) Production Standards

- **True Named Styles Only:** Configure `Normal`, `Heading 1`, `Heading 2`, `Heading 3`, `Caption`, and `Table Grid` (modified to remove vertical borders) cleanly rather than applying ad-hoc manual bold/font overrides.
- **Margins & Line Spacing:** `1.0 in` (`25.4mm`) margins on US Letter or A4; `10.5pt to 11pt` Georgia, Cambria, or Calibri in `#000000`; `Multiple 1.15` to `1.20` line spacing (`132% to 140%` visual leading) with `6pt` space after paragraphs and `0pt` before body paragraphs.
- **Headings:** `Keep with next` enabled on all heading styles, `16pt to 18pt` space before `H1`, `12pt` before `H2`, `4pt` after.
- **Tables:** Remove all vertical cell borders (`w:insideV val="none"`, `w:left val="none"`, `w:right val="none"`), set `1.5pt` `#000000` top/bottom borders and `0.75pt` `#000000` header bottom border, keep white background (`#FFFFFF`), enable `Repeat Header Row`, and disable `Allow row to break across pages`.
