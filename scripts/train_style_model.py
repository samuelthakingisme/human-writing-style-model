#!/usr/bin/env python3
"""
Domain-Agnostic Writing-Style Ensemble Trainer.

Builds a leak-free stratified dataset from:
  1. Optional compressed English Wikipedia dump (.xml.bz2)
  2. One or more directories of human-written research papers / books (.pdf, .xml, .txt)
  3. Optional directory of AI-written draft examples (.html, .md, .txt) as real negatives
  4. Automated Pangram-quirk synthetic AI negatives (injecting documented AI tells into
     held-out human paragraphs so the classifier learns exact Pangram error modes)

Trains and saves the 4-component domain-independent forensic stylometry ensemble:
  - PyTorch Residual MLP (StyleNet, 40%)
  - LightGBM Stylometric Classifier (35%)
  - Forensic Function-Word / Punctuation N-Gram Logistic Classifier (25%)
  - Human-Corpus Word Trigram Language Model (Fluency / Perplexity)

Example usage:
  python3 train_style_model.py \
    --wiki-bz2 /path/to/enwiki_chunk.xml.bz2 \
    --human-dirs /path/to/human_papers_1 /path/to/human_papers_2 \
    --ai-drafts /path/to/old_ai_drafts \
    --out-dir ./artifacts
"""

import argparse
import bz2
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from pangram_rules import FEATURE_KEYS, WORD_RE, extract_stylometric_features
from style_models import HumanTrigramLM, StyleNet, normalize_for_style

RNG = random.Random(42)

WIKI_CLEAN_RES = [
    (re.compile(r"<!--.*?-->", re.S), ""),
    (re.compile(r"<ref[^>]*>.*?</ref>", re.S), ""),
    (re.compile(r"<ref[^>]*/>"), ""),
    (re.compile(r"<[^>]+>"), ""),
    (re.compile(r"\{\{[^{}]*\}\}"), ""),
    (re.compile(r"\[\[(?:File|Image|Category):[^\]]+\]\]", re.I), ""),
    (re.compile(r"\[\[[^|\]]+\|([^\]]+)\]\]"), r"\1"),
    (re.compile(r"\[\[([^\]]+)\]\]"), r"\1"),
    (re.compile(r"'{2,5}"), ""),
]

SYNTH_TRANSITIONS = [
    "Moreover, ", "Furthermore, ", "Additionally, ", "Notably, ", "Crucially, ",
    "Strikingly, ", "In today's evolving landscape, ", "It is important to note that ",
]
SYNTH_TAILS = [
    ", underscoring the pivotal importance of this dynamic.",
    ", highlighting a transformative shift across the broader landscape.",
    ", serving as a stark testament to these multifaceted intricacies.",
    ", delving into a compelling interplay that fosters seamless progress.",
]


def clean_para(text: str) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    return s


def is_good_human_para(text: str, min_words: int = 55, max_words: int = 280) -> bool:
    words = WORD_RE.findall(text)
    if not (min_words <= len(words) <= max_words):
        return False
    if "\u2014" in text or " -- " in text:
        return False
    alpha_ratio = sum(ch.isalpha() or ch.isspace() for ch in text) / max(len(text), 1)
    if alpha_ratio < 0.80:
        return False
    if text.count("|") >= 2 or text.count("{") >= 2 or text.count("http") >= 1:
        return False
    return True


def stream_wikipedia_paragraphs(bz2_path: Path, max_paras: int = 4500) -> list[dict]:
    """Stream clean human prose paragraphs from a compressed MediaWiki XML dump."""
    rows = []
    in_text = False
    buf = []
    art_id = 0
    with bz2.open(bz2_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "<text" in line:
                in_text = True
                start = line.find(">")
                buf = [line[start + 1:]] if start != -1 else []
                if "</text>" in line:
                    in_text = False
                    raw = buf[0].split("</text>")[0]
                    art_id += 1
                    _collect_wiki_paras(raw, art_id, rows, max_paras)
                    if len(rows) >= max_paras:
                        break
            elif in_text:
                if "</text>" in line:
                    buf.append(line.split("</text>")[0])
                    in_text = False
                    art_id += 1
                    _collect_wiki_paras("".join(buf), art_id, rows, max_paras)
                    buf = []
                    if len(rows) >= max_paras:
                        break
                else:
                    buf.append(line)
    return rows


def _collect_wiki_paras(raw: str, art_id: int, out: list, limit: int):
    if raw.lstrip().upper().startswith("#REDIRECT"):
        return
    txt = raw
    for rx, rep in WIKI_CLEAN_RES:
        txt = rx.sub(rep, txt)
    per_art = 0
    for block in re.split(r"\n\s*\n", txt):
        b = block.strip()
        if not b or b.startswith(("=", "*", "#", ":", ";", "|", "!")):
            continue
        c = clean_para(b)
        if is_good_human_para(c):
            out.append({"text": c, "label": 1, "domain": "wikipedia", "source_id": f"wiki_{art_id}"})
            per_art += 1
            if per_art >= 25 or len(out) >= limit:
                return


def extract_human_papers(dirs: list[Path], max_per_file: int = 35) -> list[dict]:
    """Extract clean human scholarly paragraphs from PDF, JATS XML, and TXT files."""
    import fitz

    rows = []
    for d in dirs:
        if not d.exists():
            continue
        for fp in sorted(d.rglob("*")):
            if not fp.is_file():
                continue
            ext = fp.suffix.lower()
            extracted = []
            try:
                if ext == ".pdf":
                    doc = fitz.open(str(fp))
                    for pno in range(min(len(doc), 35)):
                        txt = doc[pno].get_text("text")
                        for blk in re.split(r"\n\s*\n", txt):
                            c = clean_para(blk)
                            if is_good_human_para(c):
                                extracted.append(c)
                                if len(extracted) >= max_per_file:
                                    break
                        if len(extracted) >= max_per_file:
                            break
                elif ext == ".xml":
                    root = ET.parse(str(fp)).getroot()
                    for p in root.iter():
                        if p.tag.endswith("}p") or p.tag == "p":
                            c = clean_para("".join(p.itertext()))
                            if is_good_human_para(c):
                                extracted.append(c)
                                if len(extracted) >= max_per_file:
                                    break
                elif ext in (".txt", ".md"):
                    raw = fp.read_text(encoding="utf-8", errors="ignore")
                    for blk in re.split(r"\n\s*\n", raw):
                        c = clean_para(blk)
                        if is_good_human_para(c):
                            extracted.append(c)
                            if len(extracted) >= max_per_file:
                                break
            except Exception:
                continue
            for c in extracted:
                rows.append({"text": c, "label": 1, "domain": "human_paper", "source_id": f"paper_{fp.name}"})
    return rows


def extract_ai_drafts(dirs: list[Path]) -> list[dict]:
    """Optional real AI-draft paragraphs (.html/.md/.txt) used as negative class examples."""
    rows = []
    for d in dirs:
        if not d.exists():
            continue
        for fp in sorted(d.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in (".html", ".md", ".txt"):
                continue
            raw = fp.read_text(encoding="utf-8", errors="ignore")
            if fp.suffix.lower() == ".html":
                raw = re.sub(r"<style>.*?</style>", "", raw, flags=re.S)
                blocks = [re.sub(r"<[^>]+>", " ", m.group(1)) for m in re.finditer(r"<p[^>]*>(.*?)</p>", raw, flags=re.S)]
            else:
                blocks = re.split(r"\n\s*\n", raw)
            for b in blocks:
                c = clean_para(b)
                if 45 <= len(WORD_RE.findall(c)) <= 320:
                    rows.append({"text": c, "label": 0, "domain": "ai_draft", "source_id": f"ai_{fp.name}"})
    return rows


def synthesize_pangram_negative(text: str) -> str:
    """Inject realistic Pangram Labs AI-writing quirks into a clean paragraph."""
    s = text
    mode = RNG.randint(0, 3)
    # 1. Inject em dashes around appositives or clauses
    if mode in (0, 1, 2):
        s = re.sub(r",\s+([^,]{8,45}),\s+", " \u2014 \\1 \u2014 ", s, count=1)
        if "\u2014" not in s:
            s = s.replace(", ", " \u2014 ", 1)
    # 2. Inject AI transition opener
    if RNG.random() < 0.70:
        tr = RNG.choice(SYNTH_TRANSITIONS)
        s = tr + (s[0].lower() + s[1:] if len(s) > 2 and s[1].islower() else s)
    # 3. Inject trailing AI participle / buzzword clause
    if RNG.random() < 0.65 and s.endswith("."):
        s = s[:-1] + RNG.choice(SYNTH_TAILS)
    # 4. Occasionally inject prose arrow / approx glyph
    if RNG.random() < 0.25:
        s = s.replace(" to ", " \u2192 ", 1)
    return s


def build_splits(pos_rows: list[dict], real_ai_rows: list[dict]) -> tuple[list, list, list]:
    """Group-stratified split by source_id so zero paragraphs from the same article leak across splits."""
    by_src = {}
    for r in pos_rows:
        by_src.setdefault(r["source_id"], []).append(r)
    src_ids = list(by_src.keys())
    RNG.shuffle(src_ids)

    n = len(src_ids)
    n_tr = int(0.72 * n)
    n_va = int(0.14 * n)
    tr_ids, va_ids, te_ids = set(src_ids[:n_tr]), set(src_ids[n_tr:n_tr + n_va]), set(src_ids[n_tr + n_va:])

    def assemble(ids, ai_subset, oversample_ai: int = 1):
        pos = [r for sid in ids for r in by_src[sid]]
        # Use 35% of positives to synthesize Pangram negatives (never keeping both clean + corrupted copy!)
        RNG.shuffle(pos)
        n_corrupt = int(0.35 * len(pos))
        neg_synth = [
            {"text": synthesize_pangram_negative(r["text"]), "label": 0, "domain": "pangram_synth", "source_id": r["source_id"]}
            for r in pos[:n_corrupt]
        ]
        clean_pos = pos[n_corrupt:]
        out = clean_pos + neg_synth + (ai_subset * oversample_ai)
        RNG.shuffle(out)
        return out

    RNG.shuffle(real_ai_rows)
    m = len(real_ai_rows)
    ai_tr = real_ai_rows[:int(0.70 * m)]
    ai_va = real_ai_rows[int(0.70 * m):int(0.85 * m)]
    ai_te = real_ai_rows[int(0.85 * m):]

    return assemble(tr_ids, ai_tr, oversample_ai=3), assemble(va_ids, ai_va, 1), assemble(te_ids, ai_te, 1)


def featurize_rows(rows: list, lm: HumanTrigramLM) -> np.ndarray:
    feats = []
    for r in rows:
        d = extract_stylometric_features(r["text"])
        vec = [float(d[k]) for k in FEATURE_KEYS] + [lm.cross_entropy(r["text"])]
        feats.append(vec)
    return np.asarray(feats, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser(description="Train a domain-agnostic forensic human-writing-style ensemble.")
    ap.add_argument("--wiki-bz2", default=None, help="Path to compressed English Wikipedia dump (.xml.bz2)")
    ap.add_argument("--max-wiki-paras", type=int, default=4500)
    ap.add_argument("--human-dirs", nargs="*", default=[], help="Directories of human-written papers/books (.pdf/.xml/.txt)")
    ap.add_argument("--ai-drafts", nargs="*", default=[], help="Optional directories of AI-written drafts (.html/.md/.txt)")
    ap.add_argument("--out-dir", required=True, help="Output directory for trained model artifacts")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    pos_rows = []
    if args.wiki_bz2:
        print(f"Streaming Wikipedia paragraphs from {args.wiki_bz2}...", flush=True)
        w = stream_wikipedia_paragraphs(Path(args.wiki_bz2), max_paras=args.max_wiki_paras)
        print(f"  Extracted {len(w)} clean Wikipedia paragraphs.", flush=True)
        pos_rows.extend(w)

    if args.human_dirs:
        print(f"Extracting human scholarly paragraphs from {args.human_dirs}...", flush=True)
        hp = extract_human_papers([Path(x) for x in args.human_dirs])
        print(f"  Extracted {len(hp)} clean human paper paragraphs.", flush=True)
        pos_rows.extend(hp)

    if len(pos_rows) < 200:
        raise SystemExit("Need at least 200 clean human paragraphs (--wiki-bz2 and/or --human-dirs) to train.")

    ai_rows = extract_ai_drafts([Path(x) for x in args.ai_drafts]) if args.ai_drafts else []
    print(f"Real AI draft negatives: {len(ai_rows)}", flush=True)

    tr, va, te = build_splits(pos_rows, ai_rows)
    print(f"Leak-free splits -> train: {len(tr)}, val: {len(va)}, test: {len(te)}", flush=True)

    y_tr = np.array([r["label"] for r in tr], dtype=np.int64)
    y_va = np.array([r["label"] for r in va], dtype=np.int64)
    y_te = np.array([r["label"] for r in te], dtype=np.int64)

    lm = HumanTrigramLM(vocab_max=25000)
    lm.fit([r["text"] for r in tr if r["label"] == 1])
    print(f"Human Trigram LM fitted: {lm.total_tokens:,} tokens, {len(lm.tri):,} trigrams.", flush=True)

    X_sty_tr = featurize_rows(tr, lm)
    X_sty_va = featurize_rows(va, lm)
    X_sty_te = featurize_rows(te, lm)
    feat_names = FEATURE_KEYS + ["human_lm_cross_entropy"]

    tr_norm = [normalize_for_style(r["text"]) for r in tr]
    va_norm = [normalize_for_style(r["text"]) for r in va]
    te_norm = [normalize_for_style(r["text"]) for r in te]

    vec_word = TfidfVectorizer(ngram_range=(1, 3), max_features=30000, sublinear_tf=True, min_df=3)
    vec_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000, sublinear_tf=True, min_df=5)

    X_txt_tr = hstack([vec_word.fit_transform(tr_norm), vec_char.fit_transform(tr_norm)]).tocsr()
    X_txt_va = hstack([vec_word.transform(va_norm), vec_char.transform(va_norm)]).tocsr()
    X_txt_te = hstack([vec_word.transform(te_norm), vec_char.transform(te_norm)]).tocsr()

    clf_lr = LogisticRegression(C=1.5, max_iter=500, class_weight="balanced")
    clf_lr.fit(X_txt_tr, y_tr)
    p_lr_va = clf_lr.predict_proba(X_txt_va)[:, 1]
    p_lr_te = clf_lr.predict_proba(X_txt_te)[:, 1]

    svd = TruncatedSVD(n_components=64, random_state=42)
    X_svd_tr = svd.fit_transform(X_txt_tr).astype(np.float32)
    X_svd_va = svd.transform(X_txt_va).astype(np.float32)
    X_svd_te = svd.transform(X_txt_te).astype(np.float32)

    X_all_tr = np.hstack([X_sty_tr, X_svd_tr])
    X_all_va = np.hstack([X_sty_va, X_svd_va])
    X_all_te = np.hstack([X_sty_te, X_svd_te])

    clf_lgb = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        colsample_bytree=0.8, subsample=0.8, random_state=42, n_jobs=4, verbose=-1,
    )
    clf_lgb.fit(X_all_tr, y_tr, eval_set=[(X_all_va, y_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
    p_lgb_va = clf_lgb.predict_proba(X_all_va)[:, 1]
    p_lgb_te = clf_lgb.predict_proba(X_all_te)[:, 1]

    scaler = StandardScaler()
    X_nn_tr = scaler.fit_transform(X_all_tr).astype(np.float32)
    X_nn_va = scaler.transform(X_all_va).astype(np.float32)
    X_nn_te = scaler.transform(X_all_te).astype(np.float32)

    model = StyleNet(in_dim=X_nn_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    X_t, y_t, X_v = torch.from_numpy(X_nn_tr), torch.from_numpy(y_tr.astype(np.float32)), torch.from_numpy(X_nn_va)

    best_auc, best_state = 0.0, None
    for _ in range(25):
        model.train()
        perm = torch.randperm(len(X_t))
        for i in range(0, len(X_t), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = loss_fn(model(X_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(y_va, torch.sigmoid(model(X_v)).numpy())
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_nn_te = torch.sigmoid(model(torch.from_numpy(X_nn_te))).numpy()

    p_ens_te = 0.40 * p_nn_te + 0.35 * p_lgb_te + 0.25 * p_lr_te
    pred_te = (p_ens_te >= 0.5).astype(int)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "in_dim": X_nn_tr.shape[1]}, out_dir / "stylenet_pytorch.pt")
    joblib.dump(
        {
            "lm": lm, "vec_word": vec_word, "vec_char": vec_char,
            "clf_lr": clf_lr, "svd": svd, "clf_lgb": clf_lgb,
            "scaler": scaler, "feat_names": feat_names,
        },
        out_dir / "style_ensemble_bundle.joblib",
        compress=3,
    )

    metrics = {
        "test_roc_auc": round(float(roc_auc_score(y_te, p_ens_te)), 4),
        "test_accuracy": round(float(accuracy_score(y_te, pred_te)), 4),
        "test_f1": round(float(f1_score(y_te, pred_te)), 4),
        "test_precision": round(float(precision_score(y_te, pred_te)), 4),
        "test_recall": round(float(recall_score(y_te, pred_te)), 4),
        "component_test_aucs": {
            "pytorch_stylenet": round(float(roc_auc_score(y_te, p_nn_te)), 4),
            "lightgbm": round(float(roc_auc_score(y_te, p_lgb_te)), 4),
            "ngram_logistic": round(float(roc_auc_score(y_te, p_lr_te)), 4),
        },
        "splits": {"train": len(tr), "val": len(va), "test": len(te)},
    }
    (out_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
