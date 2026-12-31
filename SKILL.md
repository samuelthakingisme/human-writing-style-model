---
name: human-writing-review
description: >-
  Review, rewrite, score, design-audit, and compile research papers, policy reports, white papers,
  Word documents (.docx), and consulting slide decks (.pptx/.pdf) in natural human scholarly prose
  with zero Pangram Labs AI-writing tells, zero em dashes, venue-appropriate citations, and strict
  black-text-on-white formatting (monochrome black-and-white booktabs tables, restrained colour
  strictly in charts and visualisations). Includes both a domain-agnostic forensic writing-style
  model (0.9938 ROC-AUC) and a multi-task Document Design & Styling model trained on 1,060 real
  PDFs, Word docs, official reports, consulting decks, and official styling manuals (95.54%
  archetype accuracy, R2=0.9382 quality prediction, 0.9997 monochrome ROC-AUC). Use whenever
  drafting, editing, polishing, auditing writing style or document layout/design, removing AI
  tells, retraining models, or building clean PDFs, DOCX reports, and PPTX decks in any domain.
---

# Human Writing Review, Document Design Model & Monochrome Publishing

Use this skill to produce publication-grade reports, academic papers, Word documents, and consulting slide decks in ANY domain (finance, policy, STEM, healthcare, law, engineering, business, humanities) that read like crisp human scholarship, pass our forensic writing-style ensemble with zero Pangram Labs AI tells, pass our 1,060-document multi-task Document Design & Styling model, use venue-matched citations, and compile into uniform black-text-on-white outputs.

## Bundled Resources

Read these reference files before drafting, styling, or reviewing:
- [Pangram AI-Tells Reference & Elimination Playbook](./references/pangram_ai_tells_guide.md)
- [Human Writing Craft, Stylometric Targets & Citation Standards](./references/human_writing_craft.md)
- [Black-on-White PDF & Monochrome Table Design Spec](./references/bw_pdf_design_spec.md)
- [Document Design, Typography, Table & Slide Master Guide](./references/document_design_master_guide.md) (distilled from 69 official style manuals, Butterick, Simon Fear `booktabs`, World Bank/EU/UN/GPO guides, Claus Wilke, and MBB slide standards)

Executable scripts in `./scripts/`:
- **Writing-Style Model & Forensic Gate:**
  - [pangram_rules.py](./scripts/pangram_rules.py): Zero-tolerance Pangram rule engine + 27 domain-agnostic stylometric features.
  - [style_models.py](./scripts/style_models.py): Forensic function-word/punctuation style skeleton (`normalize_for_style`), `HumanTrigramLM`, and PyTorch `StyleNet`.
  - [score_manuscript.py](./scripts/score_manuscript.py): Universal prose scorer (`--html`, `--md`, `--txt`, `--pdf`) with automatic pre-trained weight download from GitHub (`samuelthakingisme/human-writing-style-model`) and Google Drive fallback.
  - [train_style_model.py](./scripts/train_style_model.py): Domain-agnostic trainer for compressed Wikipedia + human research papers.
- **Document Design & Styling Model (1,060-Document Multi-Task Ensemble):**
  - [design_models.py](./scripts/design_models.py): Shared PyTorch `DocDesignNet` multi-task Residual MLP architecture (5 archetypes, overall 0-100 design score, 4 sub-scores, 10 defect detectors, monochrome-table classifier).
  - [extract_design_features.py](./scripts/extract_design_features.py): Unified 50-feature PDF, DOCX, and PPTX geometry, typography, colour discipline, and table structure extractor.
  - [audit_document_design.py](./scripts/audit_document_design.py): Universal layout & design auditor (`--file <pdf|docx|pptx|html>`) and learned token recommender (`--recommend all`) with automatic GitHub / Google Drive weight download.
  - [train_design_model.py](./scripts/train_design_model.py): Multi-task trainer for PyTorch `DocDesignNet` + LightGBM Ensemble + empirical `DesignPriorModel`.
- **Publication Builders:**
  - [build_bw_report_pdf.py](./scripts/build_bw_report_pdf.py): Strict black-text-on-white PDF compiler with uniform monochrome booktabs tables (colour strictly inside charts/visuals) and pre-compile QA assertions.
  - [build_styled_office.py](./scripts/build_styled_office.py): Monochrome Word (`.docx`) report builder (zero vertical borders, booktabs rules, clean styles) and 16:9 MBB consulting slide deck (`.pptx`) builder.

---

## Mandatory Writing & Design Standards (Non-Negotiable)

1. **Zero Em Dashes Globally:** Literally `0` occurrences of U+2014, `&mdash;`, `&#8212;`, or ` -- ` anywhere in the document (title, abstract, running headers, footers, prose, tables, chart labels, captions, footnotes, and References). Use colons, commas, sparse parentheses, or split sentences instead.
2. **Zero Pangram Labs AI-Writing Tells:**
   - `0` banned AI-slop words (~120 stems: `delve`, `tapestry`, `landscape`, `crucial/ly`, `strikingly`, `profoundly`, `stark/ly`, `underscore`, `underpin`, `foster`, `harness`, `unleash`, `unlock/ed`, `empower/ed`, `pivotal`, `paramount`, `vital`, `compelling`, `imperative`, `moreover`, `furthermore`, `additionally`, `notably`, `exacerbate`, `transformative`, `seamless`, `nuanced`, `myriad`, `plethora`, etc.; see [pangram_ai_tells_guide.md](./references/pangram_ai_tells_guide.md)).
   - `0` banned AI phrases (`not only... but also`, `not just... but`, `is not X; it is Y`, `does not merely`, `serves as a`, `shed light on`, `by stark contrast`, `important/crucial to note`, `in conclusion`, `in summary`, `plays a pivotal/key role`, `the rise of`, `paradigm shift`).
   - `0` unusual Unicode or prose math shortcut glyphs inside running prose. Write plain English (`to`, `about`, `at least`, `up to`) in paragraphs; reserve math operators strictly for equations and numeric table cells.
   - `0` inline `<strong>`/`<b>`/`**bold**` tags inside narrative `<p>` paragraphs. Reserve bold strictly for headings, table headers/totals, title metadata, and `Figure X.`/`Table X.` labels.
   - `0` mid-essay bullet or numbered lists (`<ul>`/`<ol>`/`<li>`) in long-form prose. Write crisp, varied-length prose paragraphs instead, and put structured comparisons into monochrome tables.
3. **Natural Human Academic Cadence:**
   - Target **90 to 145 words per paragraph** (split 200+ word walls).
   - Vary sentence lengths sharply (`cv_sent_len` ~ `0.32 to 0.55`): mix direct 8 to 14 word statements with 24 to 30 word analytical sentences.
   - Keep parentheses restrained (`1 to 2` per paragraph max) and use semicolons sparingly.
   - Avoid trailing participle stacks (`", highlighting..."`, `", demonstrating..."`), habitual three-item triads, throat-clearing openers, and repetitive filler words (`roughly`, `across`).
   - Keep Conclusions brief (one focused synthesis paragraph) without mechanically rehashing every statistic.
4. **Venue-Matched Citations & Attribution:**
   - Match the citation format to the target venue (Nature numbered superscript, IEEE bracketed `[1]`, Elsevier/Harvard Author-Date, APA 7th Author-Date, or Chicago; see [human_writing_craft.md](./references/human_writing_craft.md)).
   - Label every derived metric, modelled output, custom table, and derived chart explicitly as `"Author's computation"` (or `"Authors' computation"`).
5. **Strict Black-Text-on-White Layout with Monochrome Tables & Colour-Only Charts:**
   - Pure `#000000` black text on `#FFFFFF` white background for ALL prose, headings, abstracts, headers, footers, AND **ALL TABLES** (classic monochrome black-and-white Simon Fear booktabs rules: `1.5pt` top/bottom, `0.75pt` header rule, `0` vertical rules, zero coloured headers or tinted cells).
   - Permit restrained, colourblind-safe colour **STRICTLY inside charts and data visualisations** on white backgrounds at 300 DPI.
   - Enforce Butterick typography & geometry: `10pt to 11.5pt` body font, `1.25 to 1.45` leading, `45 to 90` characters per line (`22mm to 26mm` margins on A4/Letter), `<= 2` font families, and clear heading contrast (`H1 / body >= 1.45x`).
   - For 16:9 consulting slide decks (`.pptx`/landscape `.pdf`): answer-first Pyramid Principle, single-sentence quantified action titles (`18pt to 22pt` bold), `45 to 100` words per slide (ceiling `140`), `>= 55%` whitespace, and explicit source footers.

---

## Step-by-Step Workflow

### Phase 1: Ensure Environment & Pre-Trained Model Weights
1. Confirm Python dependencies (`torch`, `lightgbm`, `scikit-learn`, `scipy`, `joblib`, `numpy`, `pymupdf`, `python-docx`, `python-pptx`, `Pillow`) are installed.
2. Both `scripts/score_manuscript.py` (writing style) and `scripts/audit_document_design.py` (document layout/design) automatically download pre-trained model weights from GitHub (`samuelthakingisme/human-writing-style-model`) and seamlessly fall back to the user's private Google Drive weights folder (`Human_Writing_Style_Model_Weights`, ID `1Mj9wP3aNtm-6izw_I0jDpymjzRcIfcXJ`) via `gdrive readonly download`.
3. To inspect the learned optimal layout/typography CSS, DOCX, and PPTX parameters before drafting:
   ```bash
   python3 ./scripts/audit_document_design.py --recommend all
   ```

### Phase 2: Draft or Rewrite the Manuscript / Document
1. Back up any existing draft first (`*_v1_backup.*`) and verify every number and citation against primary sources.
2. Draft or rewrite section by section following all rules in [human_writing_craft.md](./references/human_writing_craft.md) and [document_design_master_guide.md](./references/document_design_master_guide.md).
3. Use `build_bw_report_pdf.py` for HTML-to-PDF reports or `build_styled_office.py` for monochrome `.docx` reports and 16:9 `.pptx` consulting decks.

### Phase 3: Iterative Writing-Style Audit Loop (Hard Gate)
1. Run the forensic writing-style scorer:
   ```bash
   python3 ./scripts/score_manuscript.py --html /path/to/manuscript.html --out /path/to/style_audit.json
   ```
2. Rewrite any paragraph scoring below `0.70` or triggering any Pangram ban until `OVERALL_STYLE_PASS: True` and `offending_paragraphs_count == 0` (`mean_p_human_ensemble >= 0.85`, `global_em_dashes == 0`, zero banned words/phrases/glyphs/inline-bold/lists).

### Phase 4: Compile Output & Run Document Design Audit Loop (Hard Gate)
1. Compile the monochrome PDF (or build the `.docx` / `.pptx`):
   ```bash
   python3 ./scripts/build_bw_report_pdf.py --html /path/to/manuscript.html --pdf /path/to/report.pdf --strict
   ```
2. Run the trained Document Design & Styling model auditor on the compiled output:
   ```bash
   python3 ./scripts/audit_document_design.py --file /path/to/report.pdf
   ```
3. Verify **`passes_publication_gate: True`** (`overall_design_score >= 78.0`, target `>= 88.0`; `monochrome_uniformity_prob >= 0.55` for reports/papers; zero flagged defects; `em_dash_per_1k_words == 0.0`). Fix any flagged margin, line-measure, hierarchy, table-grid, or colour-uniformity defects and re-compile until clean.
4. Visually inspect rendered pages (`pdftoppm -png -r 140`) via `view_file` to confirm crisp black-on-white typography, monochrome booktabs tables, colour-only charts, and zero clipping.
