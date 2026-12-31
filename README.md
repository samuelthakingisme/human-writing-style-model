# Human Writing Style & Document Design Model Suite

A dual-model, domain-agnostic publication intelligence suite combining:
1. **Forensic Human Writing-Style Ensemble (`0.9938` ROC-AUC):** Trained on compressed English Wikipedia + 119 pre-2022 human research papers with a zero-tolerance Pangram Labs AI-tell & zero-em-dash hard gate.
2. **Multi-Task Document Design & Styling Ensemble (`95.54%` archetype accuracy, `R² = 0.9382` quality score, `0.9997` monochrome ROC-AUC, `0.9986` mean 10-defect ROC-AUC):** Trained on **1,060 verified real documents** (`323` official reports, `345` academic papers across 10 disciplines, `242` Word `.docx` reports/memos, `81` consulting & investor slide decks in `.pdf`/`.pptx`, and `69` official styling manuals & formatting articles including Butterick, Simon Fear `booktabs`, World Bank/EU/UN/GPO guides, Claus Wilke, and MBB consulting slide standards).
3. **Strict Monochrome Publication Compilers (PDF, DOCX, PPTX):** Enforces `#000000` black text on `#FFFFFF` white background across prose, headings, AND all tables (monochrome booktabs rules, zero vertical borders), reserving restrained colour strictly for charts and data visualisations, with zero em dashes.

---

## Included Artifacts & Code (~19 MB Total, GitHub-Ready)

### Trained Model Weights (`artifacts/`)
* **Writing-Style Model:**
  * `artifacts/stylenet_pytorch.pt` (217 KB): Pre-trained PyTorch Residual MLP (`StyleNet`).
  * `artifacts/style_ensemble_bundle.joblib` (11.9 MB): LightGBM stylometric classifier, forensic function-word/punctuation N-gram logistic classifier, 64-dim SVD, scaler, and Human Trigram Language Model.
  * `artifacts/training_metrics.json`: Held-out writing-style evaluation (`ROC-AUC 0.9938`, `Accuracy 0.9795`, `F1 0.9838`).
* **Document Design & Styling Model:**
  * `artifacts/docdesign_pytorch.pt` (653 KB): Multi-task PyTorch `DocDesignNet` Residual MLP predicting 5 document archetypes, overall 0-100 design quality, 4 design sub-scores (`typography`, `geometry`, `color_uniformity`, `structure_table`), 10 layout-defect probabilities, and monochrome-uniformity compliance.
  * `artifacts/docdesign_ensemble_bundle.joblib` (6.1 MB): LightGBM multi-task archetype, quality, sub-score, monochrome, and 10-defect ensemble + RobustScaler.
  * `artifacts/design_priors.json` (28 KB): Empirical per-archetype and top-20% elite design distributions learned from the 1,006 binary documents + production CSS/DOCX/PPTX design tokens.
  * `artifacts/design_training_metrics.json`: Verified held-out real-document test metrics (`202` unseen real documents).
  * `artifacts/corpus_manifest_summary.json`: Category, format, and size summary of the 1,060-document training corpus (raw downloaded corpus files are excluded from Git).

### Scripts (`scripts/`)
* `pangram_rules.py`, `style_models.py`, `score_manuscript.py`, `train_style_model.py`: Writing-style scoring & retraining pipeline.
* `design_models.py`, `extract_design_features.py`, `audit_document_design.py`, `train_design_model.py`: 50-feature layout extraction, multi-task design auditing (PDF/DOCX/PPTX/HTML), and model retraining pipeline.
* `build_bw_report_pdf.py`, `build_styled_office.py`: Strict monochrome PDF, monochrome Word (`.docx`), and MBB 16:9 consulting deck (`.pptx`) builders.

### Skill & References
* `SKILL.md` & `references/`: Complete Antigravity custom skill (`human-writing-review`) with 4 authoritative playbooks (`pangram_ai_tells_guide.md`, `human_writing_craft.md`, `bw_pdf_design_spec.md`, `document_design_master_guide.md`).

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Audit writing style & Pangram AI tells (HTML, Markdown, TXT, or PDF)
python3 scripts/score_manuscript.py --html report.html --out style_audit.json

# 2. Audit document design, typography, margins, colour uniformity, and tables (PDF, DOCX, PPTX, HTML)
python3 scripts/audit_document_design.py --file report.pdf

# 3. Inspect learned production design tokens for PDF, DOCX, and PPTX
python3 scripts/audit_document_design.py --recommend all

# 4. Compile a strict black-on-white PDF with monochrome booktabs tables and colour-only charts
python3 scripts/build_bw_report_pdf.py --html report.html --pdf report.pdf --strict
```
