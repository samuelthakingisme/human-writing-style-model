# Human Writing Style Model & Monochrome Report Publisher

A domain-agnostic local forensic writing-style ensemble (`0.9938` held-out test ROC-AUC), Pangram Labs AI-tell hard gate, and strict black-text-on-white academic PDF compiler (monochrome black-and-white tables, restrained colour strictly in charts and data visualisations).

## What Is Included

* `artifacts/stylenet_pytorch.pt` (217 KB): Pre-trained PyTorch Residual MLP (`StyleNet`) weights.
* `artifacts/style_ensemble_bundle.joblib` (12 MB): Pre-trained LightGBM stylometric classifier, domain-agnostic forensic function-word/punctuation N-gram logistic classifier, 64-dim SVD, scaler, and Human Trigram Language Model.
* `artifacts/training_metrics.json`: Verified held-out test performance (`ROC-AUC 0.9938`, `Accuracy 0.9795`, `F1 0.9838`, `94.12%` pass rate on held-out pre-2022 human papers).
* `scripts/pangram_rules.py`: Zero-tolerance Pangram Labs AI-quirk rule engine (zero em dashes, ~120 banned AI-slop stems, 32 AI phrases, prose Unicode/math shortcut bans, and 27 continuous stylometric features).
* `scripts/style_models.py`: Domain-independent forensic style-skeleton projection (`normalize_for_style`), `HumanTrigramLM`, and `StyleNet`.
* `scripts/score_manuscript.py`: Universal CLI scorer for HTML (`--html`), Markdown (`--md`), plain text (`--txt`), or PDF (`--pdf`) with automatic weight download and caching in `~/.cache/human-writing-style-model/`.
* `scripts/train_style_model.py`: Reusable trainer to fit a fresh model on any compressed English Wikipedia dump (`.xml.bz2`) and any directory of human-written research papers.
* `scripts/build_bw_report_pdf.py`: Strict black-text-on-white PDF compiler with uniform monochrome booktabs tables and colour restricted strictly to chart images.
* `SKILL.md` & `references/`: Ready-to-use Antigravity skill package (`human-writing-review`).

## Quick Start

```bash
pip install -r requirements.txt

# Score any HTML, Markdown, TXT, or PDF draft (auto-downloads pre-trained weights if not cached)
python3 scripts/score_manuscript.py --html report.html --out style_audit.json

# Compile a pure black-on-white PDF with monochrome tables and colour-only charts
python3 scripts/build_bw_report_pdf.py --html report.html --pdf report.pdf --strict
```

## Retraining on a Custom Corpus

```bash
python3 scripts/train_style_model.py \
  --wiki-bz2 /path/to/enwiki_chunk.xml.bz2 \
  --human-dirs /path/to/human_papers \
  --out-dir ./artifacts
```
