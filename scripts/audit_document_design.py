#!/usr/bin/env python3
"""
Audit any PDF, DOCX, PPTX, or HTML document using the trained 3-component
Document Design & Styling Ensemble (PyTorch DocDesignNet + LightGBM Ensemble
+ Empirical DesignPriorModel).

Usage:
  python3 audit_document_design.py --file report.pdf
  python3 audit_document_design.py --file report.pdf --strict-monochrome --json
  python3 audit_document_design.py --recommend official_report
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from design_models import ARCHETYPES, DEFECT_NAMES, SUBSCORE_NAMES, DocDesignNet
from extract_design_features import FEATURE_NAMES, extract_document_features

# Verified Google Drive backup IDs (automatic fallback behind local / GitHub)
DRIVE_WEIGHT_IDS = {
    "docdesign_pytorch.pt": "1-MFSWt_S3CQKtpLBSJ06QngsxqZtrvRb",
    "docdesign_ensemble_bundle.joblib": "1kORi5QZVFReOmqgiCY-gOgoBcW_W711S",
    "design_priors.json": "1esb1hbS8mmlnehGOhdrHxpiax-ld8u6G",
}

DEFAULT_GITHUB_RAW_BASE = "https://raw.githubusercontent.com/samuelthakingisme/human-writing-style-model/main"

DEFECT_FIXES = {
    "cramped_margins": "Increase margins to >= 20-25mm (0.85-1.0 in) for reports/papers, or >= 0.45 in for slides.",
    "bad_line_measure": "Keep prose line length within 45-90 characters (ideal 65-78 chars; adjust margins or use 2 columns).",
    "bad_body_font_size": "Use 10-11.5pt body text for printed PDFs/Word docs, or 12-16pt for executive slides.",
    "poor_leading": "Set line-height (leading) to 1.25-1.45x body font size (Butterick Practical Typography standard).",
    "font_soup": "Limit typography to at most 2 complementary font families (e.g., serif body + sans headings).",
    "weak_hierarchy": "Establish clear heading scale: H1 >= 1.45x body, H2 >= 1.20x body, with extra space above headings.",
    "multicolor_prose_bloat": "Use strict #000000 text on #FFFFFF background for prose and tables; keep restrained colour strictly inside charts/visuals.",
    "boxed_grid_tables": "Remove vertical cell borders; use monochrome Simon Fear booktabs rules (1.5pt top/bottom, 0.75pt header rule, 0 vertical rules).",
    "overcrowded_layout": "Increase whitespace to >= 55% (and keep slides under 115 words/slide with concise bullet structure).",
    "em_dash_violation": "Eliminate all em dashes (U+2014); replace with commas, colons, parentheses, or sentence breaks.",
}


def resolve_weights_dir(explicit_dir: str = None) -> Path:
    candidates = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    env_dir = os.environ.get("DESIGN_MODEL_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        SCRIPT_DIR.parent / "artifacts",
        Path("/home/antigravity/human-writing-style-model/artifacts"),
        Path("/home/antigravity/doc_design_corpus/artifacts"),
        Path.home() / ".cache" / "human_writing_style_model" / "design_weights",
    ])
    req = ("docdesign_pytorch.pt", "docdesign_ensemble_bundle.joblib", "design_priors.json")
    for c in candidates:
        if all((c / f).exists() for f in req):
            return c

    # Try auto-download from GitHub or Google Drive backup into cache
    cache_dir = Path.home() / ".cache" / "human_writing_style_model" / "design_weights"
    cache_dir.mkdir(parents=True, exist_ok=True)
    gh_base = os.environ.get("STYLE_MODEL_GITHUB_RAW_BASE", DEFAULT_GITHUB_RAW_BASE).rstrip("/")
    for fname in req:
        dest = cache_dir / fname
        if dest.exists():
            continue
        if gh_base:
            try:
                urllib.request.urlretrieve(f"{gh_base}/artifacts/{fname}", dest)
                if dest.exists() and dest.stat().st_size > 200:
                    continue
            except Exception:
                pass
        fid = DRIVE_WEIGHT_IDS.get(fname, "")
        if fid:
            try:
                subprocess.run(
                    ["gdrive", "readonly", "download", fid, "--out", str(dest)],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass

    if all((cache_dir / f).exists() for f in req):
        return cache_dir
    raise FileNotFoundError(
        "Design model weights not found. Pass --weights-dir or set DESIGN_MODEL_DIR."
    )


def render_html_to_temp_pdf(html_path: Path) -> Path:
    tmp_pdf = Path(tempfile.mkstemp(suffix=".pdf")[1])
    try:
        from weasyprint import HTML
        HTML(filename=str(html_path)).write_pdf(str(tmp_pdf))
        return tmp_pdf
    except Exception:
        pass
    # Fallback to headless chromium / google-chrome if available
    for bin_name in ("chromium", "chromium-browser", "google-chrome"):
        if subprocess.run(["which", bin_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            subprocess.run(
                [bin_name, "--headless", "--disable-gpu", f"--print-to-pdf={tmp_pdf}", html_path.resolve().as_uri()],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            return tmp_pdf
    raise RuntimeError("Could not render HTML to PDF (install weasyprint or chromium).")


def load_models(weights_dir: Path):
    ckpt = torch.load(weights_dir / "docdesign_pytorch.pt", map_location="cpu", weights_only=False)
    pt_model = DocDesignNet(
        in_dim=ckpt["in_dim"],
        hidden_dim=ckpt["hidden_dim"],
        n_archetypes=len(ckpt["archetypes"]),
        n_defects=len(ckpt["defect_names"]),
    )
    pt_model.load_state_dict(ckpt["state_dict"])
    pt_model.eval()
    bundle = joblib.load(weights_dir / "docdesign_ensemble_bundle.joblib")
    priors = json.loads((weights_dir / "design_priors.json").read_text(encoding="utf-8"))
    return pt_model, bundle, priors


def score_file(file_path: Path, weights_dir: Path, strict_monochrome: bool = True):
    tmp_pdf = None
    target = file_path
    if file_path.suffix.lower() in (".html", ".htm"):
        tmp_pdf = render_html_to_temp_pdf(file_path)
        target = tmp_pdf

    try:
        feats = extract_document_features(target)
    finally:
        if tmp_pdf and tmp_pdf.exists():
            tmp_pdf.unlink(missing_ok=True)

    pt_model, bundle, priors = load_models(weights_dir)
    x_raw = np.array([[float(feats[k]) for k in FEATURE_NAMES]], dtype=np.float32)
    x_scaled = np.clip(bundle["scaler"].transform(x_raw), -8.0, 8.0).astype(np.float32)

    with torch.no_grad():
        po = pt_model(torch.tensor(x_scaled))
        pt_arch = torch.softmax(po["archetype_logits"], dim=-1).numpy()[0]
        pt_ov = float(po["overall_score"].numpy()[0] * 100.0)
        pt_sub = po["subscores"].numpy()[0] * 100.0
        pt_def = torch.sigmoid(po["defect_logits"]).numpy()[0]
        pt_mono = float(torch.sigmoid(po["monochrome_logit"]).numpy()[0])

    lgb_arch = bundle["lgb_arch"].predict_proba(x_raw)[0]
    lgb_ov = float(np.clip(bundle["lgb_overall"].predict(x_raw)[0], 0.0, 100.0))
    lgb_sub = np.array([
        float(np.clip(bundle["lgb_subscores"][s].predict(x_raw)[0], 0.0, 100.0))
        for s in SUBSCORE_NAMES
    ])
    lgb_mono = float(bundle["lgb_mono"].predict_proba(x_raw)[0, 1])
    lgb_def = np.array([
        float(bundle["lgb_defects"][d].predict_proba(x_raw)[0, 1]) if bundle["lgb_defects"][d] is not None else 0.0
        for d in DEFECT_NAMES
    ])

    ens_arch = 0.35 * pt_arch + 0.65 * lgb_arch
    arch_idx = int(np.argmax(ens_arch))
    pred_arch = ARCHETYPES[arch_idx]
    ens_ov = float(np.clip(0.40 * pt_ov + 0.60 * lgb_ov, 0.0, 100.0))
    ens_sub = np.clip(0.40 * pt_sub + 0.60 * lgb_sub, 0.0, 100.0)
    ens_mono = float(0.40 * pt_mono + 0.60 * lgb_mono)
    ens_def = 0.40 * pt_def + 0.60 * lgb_def

    flagged_defects = []
    for i, dname in enumerate(DEFECT_NAMES):
        prob = float(ens_def[i])
        if prob >= 0.45:
            flagged_defects.append({
                "defect": dname,
                "probability": round(prob, 4),
                "fix": DEFECT_FIXES[dname],
            })
    # Also enforce deterministic hard checks for strict monochrome & zero em dashes
    if feats["em_dash_per_1k_words"] > 0.0 and not any(d["defect"] == "em_dash_violation" for d in flagged_defects):
        flagged_defects.append({
            "defect": "em_dash_violation",
            "probability": 1.0,
            "fix": DEFECT_FIXES["em_dash_violation"],
        })
    if strict_monochrome and pred_arch != "consulting_deck":
        if feats["colored_table_header_flag"] >= 0.5 and not any(d["defect"] == "multicolor_prose_bloat" for d in flagged_defects):
            flagged_defects.append({
                "defect": "multicolor_prose_bloat",
                "probability": 1.0,
                "fix": DEFECT_FIXES["multicolor_prose_bloat"],
            })

    passed = (
        ens_ov >= 78.0
        and feats["em_dash_per_1k_words"] == 0.0
        and (not strict_monochrome or pred_arch == "consulting_deck" or (ens_mono >= 0.55 and feats["colored_table_header_flag"] < 0.5))
    )

    return {
        "file": str(file_path),
        "predicted_archetype": pred_arch,
        "archetype_probabilities": {ARCHETYPES[i]: round(float(ens_arch[i]), 4) for i in range(len(ARCHETYPES))},
        "overall_design_score": round(ens_ov, 2),
        "component_scores": {"pytorch_docdesignnet": round(pt_ov, 2), "lightgbm": round(lgb_ov, 2)},
        "subscores": {SUBSCORE_NAMES[i]: round(float(ens_sub[i]), 2) for i in range(len(SUBSCORE_NAMES))},
        "monochrome_uniformity_prob": round(ens_mono, 4),
        "passes_publication_gate": bool(passed),
        "flagged_defects": flagged_defects,
        "key_measurements": {
            "body_font_size_pt": round(feats["body_font_size_pt"], 2),
            "h1_to_body_ratio": round(feats["h1_to_body_ratio"], 2),
            "leading_ratio": round(feats["leading_ratio"], 2),
            "mean_chars_per_line": round(feats["mean_chars_per_line"], 1),
            "distinct_font_families": int(round(feats["distinct_font_families"])),
            "margins_l_r_t_b": [
                round(feats["margin_left_ratio"], 3),
                round(feats["margin_right_ratio"], 3),
                round(feats["margin_top_ratio"], 3),
                round(feats["margin_bottom_ratio"], 3),
            ],
            "whitespace_ratio": round(feats["whitespace_ratio"], 3),
            "black_text_share": round(feats["black_text_share"], 3),
            "chromatic_text_share": round(feats["chromatic_text_share"], 3),
            "colored_table_header_flag": int(round(feats["colored_table_header_flag"])),
            "booktabs_ratio": round(feats["booktabs_ratio"], 3),
            "visual_colorfulness_hs": round(feats["visual_colorfulness_hs"], 2),
            "words_per_page": round(feats["words_per_page"], 1),
            "em_dash_per_1k_words": round(feats["em_dash_per_1k_words"], 3),
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Audit document layout, typography, colour uniformity, and table styling.")
    ap.add_argument("--file", type=str, help="Path to PDF, DOCX, PPTX, or HTML document to audit.")
    ap.add_argument("--weights-dir", type=str, default=None, help="Directory with trained design model weights.")
    ap.add_argument("--no-strict-monochrome", action="store_true", help="Disable strict black-on-white + monochrome-tables gate.")
    ap.add_argument("--recommend", type=str, default=None, help="Print learned production design tokens for an archetype or 'all'.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = ap.parse_args()

    wdir = resolve_weights_dir(args.weights_dir)
    if args.recommend:
        priors = json.loads((wdir / "design_priors.json").read_text(encoding="utf-8"))
        out = priors["recommended_production_tokens"] if args.recommend == "all" else priors["archetypes"].get(args.recommend, priors["recommended_production_tokens"])
        print(json.dumps(out, indent=2))
        return

    if not args.file:
        ap.error("Provide --file <path> or --recommend <archetype|all>")

    res = score_file(Path(args.file), wdir, strict_monochrome=not args.no_strict_monochrome)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        gate = "PASS" if res["passes_publication_gate"] else "NEEDS REVISION"
        print(f"\n=== DOCUMENT DESIGN AUDIT: {Path(args.file).name} ===")
        print(f"  Verdict:             {gate}")
        print(f"  Overall Score:       {res['overall_design_score']}/100  (PyTorch={res['component_scores']['pytorch_docdesignnet']}, LightGBM={res['component_scores']['lightgbm']})")
        print(f"  Predicted Archetype: {res['predicted_archetype']} ({res['archetype_probabilities'][res['predicted_archetype']]:.2%})")
        print(f"  Monochrome Prob:     {res['monochrome_uniformity_prob']:.4f}")
        print("  Sub-scores:")
        for k, v in res["subscores"].items():
            print(f"    - {k:24s}: {v:.2f}/100")
        m = res["key_measurements"]
        print(f"  Key Metrics:         body={m['body_font_size_pt']}pt, H1/body={m['h1_to_body_ratio']}x, leading={m['leading_ratio']}, "
              f"cpl={m['mean_chars_per_line']}, fonts={m['distinct_font_families']}, ws={m['whitespace_ratio']}, "
              f"black_txt={m['black_text_share']}, chrom_txt={m['chromatic_text_share']}, booktabs={m['booktabs_ratio']}, "
              f"em_dash/1k={m['em_dash_per_1k_words']}")
        if res["flagged_defects"]:
            print("  Flagged Defects & Fixes:")
            for d in res["flagged_defects"]:
                print(f"    * [{d['probability']:.2f}] {d['defect']}: {d['fix']}")
        else:
            print("  Flagged Defects:     None (clean layout!)")


if __name__ == "__main__":
    main()
