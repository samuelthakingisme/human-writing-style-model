---
name: human-writing-review
description: >-
  Review, rewrite, score, and compile research papers, policy reports, white papers, and
  long-form analytical documents in natural human scholarly prose with zero Pangram Labs
  AI-writing tells, zero em dashes, venue-appropriate citations, and strict black-text-on-white
  PDF formatting (monochrome black-and-white tables, restrained colour strictly in charts and
  visualisations). Also trains or updates a domain-agnostic local forensic writing-style model
  using compressed Wikipedia and human-written research papers. Use whenever drafting, editing,
  polishing, auditing writing style/tonality, removing AI tells, training a writing-style model,
  or compiling clean black-on-white PDFs for any domain or subject.
---

# Human Writing Review, Forensic Style Model & Black-on-White PDF Publishing

Use this skill to produce publication-grade reports, papers, and memos in ANY domain (finance, policy, STEM, healthcare, law, engineering, business, humanities) that read like crisp human scholarship, pass our locally trained forensic writing-style ensemble with zero Pangram Labs AI tells, use proper venue-matched citations, and compile into uniform black-text-on-white PDFs.

## Bundled Resources

Read these reference files before drafting or reviewing when you need the full rules or CSS specs:
- [Pangram AI-Tells Reference & Elimination Playbook](./references/pangram_ai_tells_guide.md)
- [Human Writing Craft, Stylometric Targets & Citation Standards](./references/human_writing_craft.md)
- [Black-on-White PDF & Monochrome Table Design Spec](./references/bw_pdf_design_spec.md)

Executable scripts in `./scripts/`:
- [pangram_rules.py](./scripts/pangram_rules.py): Zero-tolerance Pangram rule engine + 27 domain-agnostic stylometric features.
- [style_models.py](./scripts/style_models.py): Forensic function-word/punctuation style skeleton (`normalize_for_style`), `HumanTrigramLM`, and PyTorch `StyleNet`.
- [score_manuscript.py](./scripts/score_manuscript.py): Universal scorer (`--html`, `--md`, `--txt`, or `--pdf`) that auto-downloads pre-trained model weights from GitHub (`samuelthakingisme/human-writing-style-model`) and caches them in `~/.cache/human-writing-style-model/`.
- [train_style_model.py](./scripts/train_style_model.py): Domain-agnostic trainer to retrain or fine-tune the 4-component ensemble on any compressed Wikipedia dump + any directory of human-written papers.
- [build_bw_report_pdf.py](./scripts/build_bw_report_pdf.py): Strict black-text-on-white PDF compiler with monochrome black-and-white booktabs tables (restrained colour strictly in charts/figures) and built-in pre-compile QA assertions.

---

## Mandatory Writing & Design Standards (Non-Negotiable)

1. **Zero Em Dashes Globally:** Literally `0` occurrences of `—` (U+2014), `&mdash;`, `&#8212;`, or ` -- ` anywhere in the document (title, abstract, running headers, footers, prose, tables, chart labels, captions, footnotes, and References). Use colons, commas, sparse parentheses, or split sentences instead.
2. **Zero Pangram Labs AI-Writing Tells:**
   - `0` banned AI-slop words (~120 stems: `delve`, `tapestry`, `landscape`, `crucial/ly`, `strikingly`, `profoundly`, `stark/ly`, `underscore`, `underpin`, `foster`, `harness`, `unleash`, `unlock/ed`, `empower/ed`, `pivotal`, `paramount`, `vital`, `compelling`, `imperative`, `moreover`, `furthermore`, `additionally`, `notably`, `exacerbate`, `transformative`, `seamless`, `nuanced`, `myriad`, `plethora`, etc. — see [pangram_ai_tells_guide.md](./references/pangram_ai_tells_guide.md)).
   - `0` banned AI phrases (`not only... but also`, `not just... but`, `is not X; it is Y`, `does not merely`, `serves as a`, `shed light on`, `by stark contrast`, `important/crucial to note`, `in conclusion`, `in summary`, `plays a pivotal/key role`, `the rise of`, `paradigm shift`).
   - `0` unusual Unicode or prose math shortcut glyphs (`→`, `←`, `≈`, `≥`, `≤`, `─`, `⚠`, `✅`, `🚀`) inside running prose. Write plain English (`to`, `about`, `at least`, `up to`) in paragraphs; reserve math operators strictly for equations and numeric table cells.
   - `0` inline `<strong>`/`<b>`/`**bold**` tags inside narrative `<p>` paragraphs. Reserve bold strictly for headings, table headers/totals, title metadata, and `Figure X.`/`Table X.` labels.
   - `0` mid-essay bullet or numbered lists (`<ul>`/`<ol>`/`<li>`) in prose. Write crisp, varied-length prose paragraphs instead, and put structured comparisons into monochrome tables.
3. **Natural Human Academic Cadence:**
   - Target **90 to 145 words per paragraph** (matching pre-2022 human research papers; split 200+ word walls).
   - Vary sentence lengths sharply (`cv_sent_len` ~ `0.32–0.55`): mix direct 8 to 14 word statements with 24 to 30 word analytical sentences.
   - Keep parentheses restrained (`1 to 2` per paragraph max; integrate numbers cleanly into English clauses rather than nested parenthetical data dumps) and use semicolons sparingly.
   - Avoid trailing participle stacks (`", highlighting..."`, `", demonstrating..."`, `", yielding..."`), habitual three-item triads, throat-clearing openers (`"First, ... Second, ... Finally, ..."`), and repetitive filler words (`roughly`, `across`).
   - Keep Conclusions brief (one focused synthesis paragraph) without mechanically rehashing every statistic.
4. **Venue-Matched Citations & Attribution:**
   - Select the citation format that fits the target venue (Nature numbered superscript, IEEE bracketed `[1]`, Elsevier/Harvard Author-Date, APA 7th Author-Date, or Chicago — see [human_writing_craft.md](./references/human_writing_craft.md)). For numbered styles, use a programmatic sequential citation manager in Python so numbers never go out of order.
   - Label every derived metric, modelled output, custom table, and derived chart explicitly as `"Author's computation"` (or `"Authors' computation"`).
5. **Strict Black-Text-on-White PDF with Monochrome Tables & Colour-Only Charts:**
   - Pure `#000000` black text on `#FFFFFF` white background for ALL prose, headings, abstracts, headers, footers, AND **ALL TABLES** (classic monochrome black-and-white booktabs rules and neutral grey shading; zero coloured table headers or tinted cells).
   - Permit restrained, colourblind-safe colour **STRICTLY inside charts and data visualisations** (`<figure><img ...>` on white backgrounds at 300 DPI).

---

## Step-by-Step Workflow

### Phase 1: Ensure Environment & Pre-Trained Style Model Weights
1. Confirm Python dependencies (`torch`, `lightgbm`, `scikit-learn`, `scipy`, `joblib`, `numpy`, `pymupdf`) are installed (`pip install` any missing packages).
2. `scripts/score_manuscript.py` automatically downloads the pre-trained domain-agnostic forensic style ensemble (`stylenet_pytorch.pt` + `style_ensemble_bundle.joblib`, `0.9938` held-out test ROC-AUC) into `~/.cache/human-writing-style-model/` on first run, trying GitHub (`samuelthakingisme/human-writing-style-model`) first and seamlessly falling back to the user's Google Drive weights folder (`Human_Writing_Style_Model_Weights`, ID `1Mj9wP3aNtm-6izw_I0jDpymjzRcIfcXJ`) via `gdrive readonly download`.
3. **Only if the user asks to train or retrain a fresh style model** on a new corpus (e.g., a domain-specific collection of human papers + a compressed Wikipedia dump `.xml.bz2`), run:
   ```bash
   python3 ./scripts/train_style_model.py \
     --wiki-bz2 /path/to/enwiki_chunk.xml.bz2 \
     --human-dirs /path/to/human_papers_folder \
     --ai-drafts /path/to/optional_ai_drafts \
     --out-dir ./style_model_artifacts
   ```
   Then pass `--artifacts-dir ./style_model_artifacts` to `score_manuscript.py`.

### Phase 2: Draft or Rewrite the Manuscript
1. If rewriting an existing draft, back up the original file first (`*_v1_backup.*`) and verify every statistic, model output, and citation against primary sources so zero factual regressions occur.
2. Draft or rewrite section by section following every rule in **Mandatory Writing & Design Standards** above and in [human_writing_craft.md](./references/human_writing_craft.md).
3. Use the `BW_ACADEMIC_CSS` stylesheet from [build_bw_report_pdf.py](./scripts/build_bw_report_pdf.py) so prose, headings, and **all tables** render strictly black-and-white while embedded charts retain restrained colour.

### Phase 3: Iterative Forensic Style Audit Loop (Hard Gate)
1. Run the automated scorer on your HTML, Markdown, TXT, or PDF draft:
   ```bash
   python3 ./scripts/score_manuscript.py --html /path/to/manuscript.html --out /path/to/style_audit.json
   ```
2. Inspect `style_audit.json` (`summary` and `offending_paragraphs`). For every paragraph scoring below `0.70` or triggering any hard ban:
   - Strip em dashes, banned words/phrases, prose glyphs, inline bold, and bullet items.
   - Break long 200+ word paragraphs into two focused 90 to 140 word paragraphs.
   - Unpack dense parentheticals into plain English clauses, vary sentence lengths, and trim trailing participles or throat-clearing openers.
3. Re-run `score_manuscript.py` until **`OVERALL_STYLE_PASS: True`** AND **`offending_paragraphs_count == 0`**:
   - `mean_p_human_ensemble >= 0.85`
   - `min_p_human_ensemble >= 0.60` (aim for `>= 0.70` so zero paragraphs are flagged)
   - `global_em_dashes == 0`
   - `banned_pangram_words == 0` and `banned_pangram_phrases == 0`
   - `unusual_unicode_in_prose == 0` and `prose_math_shortcut_glyphs == 0`
   - `inline_bold_tags_in_prose == 0` and `list_items_in_prose == 0`

### Phase 4: Compile Monochrome Black-on-White PDF & Visually Verify
1. Compile with strict pre-flight QA enabled:
   ```bash
   python3 ./scripts/build_bw_report_pdf.py --html /path/to/manuscript.html --pdf /path/to/report.pdf --strict
   ```
2. Verify zero em dashes inside the compiled binary PDF text:
   ```bash
   pdftotext /path/to/report.pdf - | grep -c "—" || true   # MUST be 0
   ```
3. Render Page 1, a table page, a chart page, and the References page with `pdftoppm -png -r 140 ...` and inspect the PNGs visually via `view_file` to confirm pure black-on-white typography, monochrome black-and-white tables, crisp colour-only charts, clean citation formatting, and zero clipping or page-break defects.
