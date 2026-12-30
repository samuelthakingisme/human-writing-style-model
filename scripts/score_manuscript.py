#!/usr/bin/env python3
"""
Universal Manuscript Writing-Style Scorer & Pangram-Quirk Hard Gate.

Supports HTML (--html), Markdown (--md), plain text (--txt), or compiled PDF (--pdf).
Loads pre-trained weights for the 4-component forensic stylometry ensemble
(PyTorch StyleNet 40% + LightGBM 35% + Forensic Function-Word N-Gram LR 25% + Human Trigram LM).

Weight resolution order:
  1. --artifacts-dir <path> (if provided)
  2. ~/.cache/human-writing-style-model/
  3. Automatic download from GitHub (default: samuelthakingisme/human-writing-style-model)

Usage:
  python3 score_manuscript.py --html report.html --out style_audit.json
  python3 score_manuscript.py --md draft.md --out style_audit.json
  python3 score_manuscript.py --pdf final.pdf --out style_audit.json
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.sparse import hstack

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from pangram_rules import (
    BANNED_PHRASE_RES,
    EM_DASH_PATTERNS,
    FEATURE_KEYS,
    TRAILING_PARTICIPLE_RE,
    WORD_RE,
    extract_stylometric_features,
)
from style_models import HumanTrigramLM, StyleNet, normalize_for_style  # noqa: F401

DEFAULT_GITHUB_REPO = os.environ.get("STYLE_MODEL_GITHUB_REPO", "samuelthakingisme/human-writing-style-model")
DEFAULT_GDRIVE_FILE_IDS = {
    "stylenet_pytorch.pt": "1io6L8FD567rkWz75eDrhgsVYSQFMgk4z",
    "style_ensemble_bundle.joblib": "1pNfII-qTgRU9omvTYum8MCVqjYjUKaoE",
}
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "human-writing-style-model"
REQUIRED_ARTIFACTS = ["stylenet_pytorch.pt", "style_ensemble_bundle.joblib"]


def ensure_artifacts(artifacts_dir: Path | None, github_repo: str = DEFAULT_GITHUB_REPO) -> Path:
    """Locate pre-trained weights locally, or auto-download from GitHub or Google Drive into cache."""
    candidates = []
    if artifacts_dir is not None:
        candidates.append(artifacts_dir)
    candidates.append(SCRIPT_DIR.parent / "artifacts")
    candidates.append(DEFAULT_CACHE_DIR)

    for cand in candidates:
        if all((cand / fn).exists() for fn in REQUIRED_ARTIFACTS):
            return cand

    target = artifacts_dir if artifacts_dir is not None else DEFAULT_CACHE_DIR
    target.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pre-trained style model weights -> {target} ...", flush=True)

    for fn in REQUIRED_ARTIFACTS:
        dest = target / fn
        if dest.exists():
            continue
        downloaded = False
        # 1. Try public GitHub raw URL
        raw_url = f"https://raw.githubusercontent.com/{github_repo}/main/artifacts/{fn}"
        try:
            urllib.request.urlretrieve(raw_url, dest)
            if dest.stat().st_size > 1024:
                downloaded = True
            else:
                dest.unlink()
        except Exception:
            if dest.exists():
                dest.unlink()

        # 2. Try authenticated GitHub CLI (works for private repos)
        if not downloaded:
            res = subprocess.run(
                ["gh", "api", f"repos/{github_repo}/contents/artifacts/{fn}", "-H", "Accept: application/vnd.github.raw+json"],
                capture_output=True,
            )
            if res.returncode == 0 and len(res.stdout) > 1024:
                dest.write_bytes(res.stdout)
                downloaded = True

        # 3. Fallback: download from user's Google Drive backup via gdrive CLI
        if not downloaded and fn in DEFAULT_GDRIVE_FILE_IDS:
            fid = DEFAULT_GDRIVE_FILE_IDS[fn]
            gdrive_bin = "/opt/antigravity/plugins/gdrive/skills/gdrive/scripts/gdrive"
            if not Path(gdrive_bin).exists():
                gdrive_bin = "gdrive"
            res = subprocess.run(
                [gdrive_bin, "readonly", "download", fid, "--out", str(dest)],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and dest.exists() and dest.stat().st_size > 1024:
                downloaded = True
            elif dest.exists():
                dest.unlink()

        if not downloaded:
            raise RuntimeError(
                f"Could not download {fn} from GitHub ({github_repo}) or Google Drive. "
                f"Pass --artifacts-dir <dir> or train locally via train_style_model.py."
            )
    return target


def strip_html(s: str) -> str:
    s = re.sub(r"<sup[^>]*>.*?</sup>", "", s, flags=re.S)
    s = re.sub(r"<[^>]+>", " ", s)
    s = (
        s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&minus;", "-")
        .replace("&ndash;", "-")
        .replace("&nbsp;", " ")
        .replace("&mdash;", "\u2014")
        .replace("&#8212;", "\u2014")
    )
    return re.sub(r"\s+", " ", s).strip()


def load_ensemble(artifacts_dir: Path | None = None, github_repo: str = DEFAULT_GITHUB_REPO):
    art = ensure_artifacts(artifacts_dir, github_repo=github_repo)
    bundle = joblib.load(art / "style_ensemble_bundle.joblib")
    ckpt = torch.load(art / "stylenet_pytorch.pt", map_location="cpu", weights_only=True)
    net = StyleNet(in_dim=ckpt["in_dim"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return bundle, net


def score_paragraphs(texts: list, bundle: dict, net: StyleNet) -> list:
    lm = bundle["lm"]
    X_sty = []
    raw_feats = []
    for t in texts:
        d = extract_stylometric_features(t)
        raw_feats.append(d)
        vec = [float(d[k]) for k in FEATURE_KEYS] + [lm.cross_entropy(t)]
        X_sty.append(vec)
    X_sty = np.asarray(X_sty, dtype=np.float32)

    norm_texts = [normalize_for_style(t) for t in texts]
    X_txt = hstack([bundle["vec_word"].transform(norm_texts), bundle["vec_char"].transform(norm_texts)]).tocsr()
    p_lr = bundle["clf_lr"].predict_proba(X_txt)[:, 1]
    X_svd = bundle["svd"].transform(X_txt).astype(np.float32)
    X_all = np.hstack([X_sty, X_svd])
    p_lgb = bundle["clf_lgb"].predict_proba(X_all)[:, 1]
    X_nn = bundle["scaler"].transform(X_all).astype(np.float32)
    with torch.no_grad():
        p_nn = torch.sigmoid(net(torch.from_numpy(X_nn))).numpy()
    p_ens = 0.40 * p_nn + 0.35 * p_lgb + 0.25 * p_lr

    out = []
    for i, t in enumerate(texts):
        d = raw_feats[i]
        phrase_hits = []
        for rx in BANNED_PHRASE_RES:
            for m in rx.finditer(t):
                phrase_hits.append(m.group(0))
        part_hits = [m.group(0) for m in TRAILING_PARTICIPLE_RE.finditer(t)]
        out.append({
            "idx": i + 1,
            "words": d["n_words"],
            "p_human_ensemble": round(float(p_ens[i]), 4),
            "p_human_pytorch": round(float(p_nn[i]), 4),
            "p_human_lgbm": round(float(p_lgb[i]), 4),
            "p_human_ngram": round(float(p_lr[i]), 4),
            "human_lm_cross_entropy": round(float(X_sty[i, -1]), 3),
            "cv_sent_len": d["cv_sent_len"],
            "em_dashes": d["_raw_em_dashes"],
            "unusual_unicode": d["_raw_unusual_unicode"],
            "prose_glyphs": d["_raw_prose_glyphs"],
            "banned_words": d["_raw_banned_words"],
            "banned_phrases": phrase_hits,
            "trailing_participles": part_hits,
            "triads": d["_raw_triads"],
            "snippet": t[:140] + ("..." if len(t) > 140 else ""),
        })
    return out


def parse_input(path: Path, mode: str) -> tuple[list[str], int, int, int]:
    """Return (paragraphs, global_em_dashes, inline_bold_count, list_item_count)."""
    if mode == "html":
        raw = path.read_text(encoding="utf-8")
        no_style = re.sub(r"<style>.*?</style>", "", raw, flags=re.S)
        global_em = sum(len(re.findall(p, no_style)) for p in EM_DASH_PATTERNS)
        ref_pos = no_style.find(">References<")
        if ref_pos == -1:
            ref_pos = no_style.find(">Notes and References<")
        body_html = no_style[:ref_pos] if ref_pos > 0 else no_style
        prose_html = re.sub(r'<div class="table-wrap">.*?</div>\s*</div>', "", body_html, flags=re.S)
        prose_html = re.sub(r"<table.*?</table>", "", prose_html, flags=re.S)
        prose_html = re.sub(r"<figure.*?</figure>", "", prose_html, flags=re.S)
        paras = []
        bold_cnt = 0
        for m in re.finditer(r"<p[^>]*>(.*?)</p>", prose_html, flags=re.S):
            inner = m.group(1)
            bold_cnt += len(re.findall(r"<(?:strong|b)\b", inner))
            txt = strip_html(inner)
            if len(WORD_RE.findall(txt)) >= 25:
                paras.append(txt)
        li_cnt = len(re.findall(r"<li\b", prose_html))
        return paras, global_em, bold_cnt, li_cnt

    if mode == "md":
        raw = path.read_text(encoding="utf-8")
        global_em = sum(len(re.findall(p, raw)) for p in EM_DASH_PATTERNS)
        ref_m = re.search(r"^##?\s+References\b", raw, flags=re.M)
        body = raw[:ref_m.start()] if ref_m else raw
        body = re.sub(r"```.*?```", "", body, flags=re.S)
        li_cnt = len(re.findall(r"^\s*(?:[-*+]|\d+\.)\s+", body, flags=re.M))
        paras = []
        bold_cnt = 0
        for block in re.split(r"\n\s*\n", body):
            b = block.strip()
            if not b or b.startswith("#") or b.startswith("|") or b.startswith(">") or re.match(r"^(?:[-*+]|\d+\.)\s+", b):
                continue
            bold_cnt += len(re.findall(r"\*\*[^*]+\*\*", b))
            clean = re.sub(r"[*_`]", "", b)
            clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
            clean = re.sub(r"\s+", " ", clean).strip()
            if len(WORD_RE.findall(clean)) >= 25:
                paras.append(clean)
        return paras, global_em, bold_cnt, li_cnt

    if mode == "txt":
        raw = path.read_text(encoding="utf-8")
        global_em = sum(len(re.findall(p, raw)) for p in EM_DASH_PATTERNS)
        paras = []
        for block in re.split(r"\n\s*\n", raw):
            clean = re.sub(r"\s+", " ", block).strip()
            if len(WORD_RE.findall(clean)) >= 25:
                paras.append(clean)
        return paras, global_em, 0, 0

    if mode == "pdf":
        import fitz
        doc = fitz.open(str(path))
        full_text = "\n\n".join(page.get_text("text") for page in doc)
        global_em = sum(len(re.findall(p, full_text)) for p in EM_DASH_PATTERNS)
        ref_m = re.search(r"\nReferences\n", full_text)
        body = full_text[:ref_m.start()] if ref_m else full_text
        paras = []
        for block in re.split(r"\n\s*\n", body):
            clean = re.sub(r"\s+", " ", block).strip()
            if len(WORD_RE.findall(clean)) >= 30:
                paras.append(clean)
        return paras, global_em, 0, 0

    raise ValueError(f"Unsupported mode: {mode}")


def audit_document(
    path: Path,
    mode: str,
    out_path: Path | None = None,
    artifacts_dir: Path | None = None,
    github_repo: str = DEFAULT_GITHUB_REPO,
) -> dict:
    paras, global_em_dashes, inline_bold_tags, li_count = parse_input(path, mode)
    bundle, net = load_ensemble(artifacts_dir=artifacts_dir, github_repo=github_repo)
    scored = score_paragraphs(paras, bundle, net)

    total_words = sum(r["words"] for r in scored)
    mean_p_human = float(np.mean([r["p_human_ensemble"] for r in scored])) if scored else 0.0
    min_p_human = float(np.min([r["p_human_ensemble"] for r in scored])) if scored else 0.0
    pct_above_80 = float(np.mean([r["p_human_ensemble"] >= 0.80 for r in scored]) * 100.0) if scored else 0.0
    para_word_lens = [r["words"] for r in scored]
    para_len_cv = float(np.std(para_word_lens) / max(np.mean(para_word_lens), 1.0)) if para_word_lens else 0.0

    total_banned_words = sum(sum(c for _, c in r["banned_words"]) for r in scored)
    total_banned_phrases = sum(len(r["banned_phrases"]) for r in scored)
    total_unusual_uni = sum(r["unusual_unicode"] for r in scored)
    total_prose_glyphs = sum(r["prose_glyphs"] for r in scored)
    total_trailing_parts = sum(len(r["trailing_participles"]) for r in scored)
    total_triads = sum(r["triads"] for r in scored)
    bold_per_1k = (inline_bold_tags * 1000.0) / max(total_words, 1)

    offenders = [
        r for r in scored
        if (
            r["em_dashes"] > 0
            or r["banned_words"]
            or r["banned_phrases"]
            or r["unusual_unicode"] > 0
            or r["prose_glyphs"] > 0
            or r["p_human_ensemble"] < 0.70
        )
    ]

    hard_pass = (
        len(scored) > 0
        and global_em_dashes == 0
        and total_banned_words == 0
        and total_banned_phrases == 0
        and total_unusual_uni == 0
        and total_prose_glyphs == 0
        and inline_bold_tags == 0
        and li_count == 0
        and mean_p_human >= 0.85
        and min_p_human >= 0.60
        and len(offenders) == 0
    )

    report = {
        "file": str(path),
        "mode": mode,
        "OVERALL_STYLE_PASS": hard_pass,
        "summary": {
            "paragraphs_scored": len(scored),
            "prose_words": total_words,
            "mean_p_human_ensemble": round(mean_p_human, 4),
            "min_p_human_ensemble": round(min_p_human, 4),
            "pct_paragraphs_ge_080": round(pct_above_80, 1),
            "paragraph_length_cv": round(para_len_cv, 3),
            "global_em_dashes": global_em_dashes,
            "banned_pangram_words": total_banned_words,
            "banned_pangram_phrases": total_banned_phrases,
            "unusual_unicode_in_prose": total_unusual_uni,
            "prose_math_shortcut_glyphs": total_prose_glyphs,
            "trailing_participles": total_trailing_parts,
            "triads_count": total_triads,
            "inline_bold_tags_in_prose": inline_bold_tags,
            "inline_bold_per_1k_words": round(bold_per_1k, 2),
            "list_items_in_prose": li_count,
        },
        "offending_paragraphs_count": len(offenders),
        "offending_paragraphs": offenders[:25],
        "lowest_scoring_paragraphs": sorted(scored, key=lambda x: x["p_human_ensemble"])[:8],
    }

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))
    print(f"OVERALL_STYLE_PASS: {hard_pass} | Offending paragraphs: {len(offenders)}")
    return report


def main():
    ap = argparse.ArgumentParser(description="Score any report/manuscript against the forensic human-style model & Pangram hard gate.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--html", help="Path to HTML manuscript")
    g.add_argument("--md", help="Path to Markdown manuscript")
    g.add_argument("--txt", help="Path to plain-text manuscript")
    g.add_argument("--pdf", help="Path to compiled PDF manuscript")
    ap.add_argument("--out", default=None, help="Optional JSON output report path")
    ap.add_argument("--artifacts-dir", default=None, help="Local directory with pre-trained weights")
    ap.add_argument("--github-repo", default=DEFAULT_GITHUB_REPO, help="GitHub owner/repo hosting pre-trained weights")
    args = ap.parse_args()

    mode, fpath = (
        ("html", args.html) if args.html else
        ("md", args.md) if args.md else
        ("txt", args.txt) if args.txt else
        ("pdf", args.pdf)
    )
    audit_document(
        Path(fpath),
        mode=mode,
        out_path=Path(args.out) if args.out else None,
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
        github_repo=args.github_repo,
    )


if __name__ == "__main__":
    main()
