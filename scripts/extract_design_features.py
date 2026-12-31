#!/usr/bin/env python3
"""
Unified 50-feature Layout, Typography, Colour Discipline, Table Structure,
and Visual Design Extractor for PDF, DOCX, and PPTX documents.

Used both for:
  1. Extracting the full 1,000+ document training dataset (multiprocessing).
  2. Scoring any new output PDF / DOCX / PPTX / HTML in audit_document_design.py.
"""
import json
import math
import os
import re
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import docx
import numpy as np
import pptx
import pymupdf
from PIL import Image

warnings.filterwarnings("ignore")

FEATURE_NAMES = [
    # Geometry & Whitespace (10)
    "page_count_log",
    "aspect_ratio",
    "is_landscape",
    "is_standard_paper",
    "margin_left_ratio",
    "margin_right_ratio",
    "margin_top_ratio",
    "margin_bottom_ratio",
    "margin_symmetry_lr",
    "content_area_ratio",
    "whitespace_ratio",
    "estimated_columns",
    # Typography & Hierarchy (15)
    "body_font_size_pt",
    "body_font_size_std",
    "h1_to_body_ratio",
    "h2_to_body_ratio",
    "distinct_font_families",
    "distinct_font_sizes",
    "serif_share",
    "sans_share",
    "mono_share",
    "bold_ratio",
    "italic_ratio",
    "all_caps_ratio",
    "leading_ratio",
    "mean_chars_per_line",
    "measure_in_sweet_spot",
    "has_clear_hierarchy",
    # Colour Discipline & Monochrome Uniformity (10)
    "black_text_share",
    "gray_text_share",
    "chromatic_text_share",
    "distinct_text_colors",
    "white_bg_pixel_share",
    "dark_bg_page_share",
    "visual_colorfulness_hs",
    "prose_monochrome_score",
    "colored_table_header_flag",
    "has_color_visuals",
    # Tables, Rules, Visuals & Structural Polish (12)
    "tables_per_page",
    "horiz_rule_per_page",
    "vert_rule_per_page",
    "booktabs_ratio",
    "images_per_page",
    "vector_drawings_per_page",
    "has_running_header",
    "has_running_footer",
    "words_per_page",
    "text_density_cv",
    "bullet_line_ratio",
    "em_dash_per_1k_words",
]

SERIF_HINTS = (
    "serif", "times", "georgia", "garamond", "palatino", "baskerville", "cambria",
    "minion", "caslon", "charter", "century", "bookman", "cmr", "lmr", "nimbusrom",
    "libertin", "ebgaramond", "crimson", "lora", "merriweather", "spectral", "ptserif",
    "source serif", "noto serif", "utopia", "sabon", "bembo", "janson", "equity", "stix",
)
SANS_HINTS = (
    "sans", "arial", "helvetica", "calibri", "segoe", "inter", "roboto", "lato",
    "open sans", "source sans", "noto sans", "fira", "ibm plex", "avenir", "futura",
    "gotham", "proxima", "montserrat", "work sans", "dm sans", "gill", "franklin",
    "myriad", "frutiger", "univers", "verdana", "tahoma", "trebuchet", "cmss", "nimbus",
    "dejavusans", "liberation sans", "aptos", "corbel", "candara",
)
MONO_HINTS = ("mono", "courier", "consolas", "menlo", "monaco", "code", "cmtt", "inconsolata", "jetbrains")


def classify_font_family(name: str) -> str:
    n = (name or "").lower()
    if any(k in n for k in MONO_HINTS):
        return "mono"
    if any(k in n for k in SERIF_HINTS) and "sans" not in n:
        return "serif"
    if any(k in n for k in SANS_HINTS):
        return "sans"
    return "other"


def normalize_font_base(name: str) -> str:
    n = re.sub(r"^[A-Z]{6}\+", "", name or "")
    n = re.split(r"[-,_]", n)[0]
    n = re.sub(r"(Bold|Italic|Oblique|Regular|Medium|Light|Semibold|SemiBold|Black|Thin|Condensed|MT|PS)$", "", n, flags=re.I)
    return n.strip().lower() or "unknown"


def rgb_from_int(c: int):
    r = (c >> 16) & 0xFF
    g = (c >> 8) & 0xFF
    b = c & 0xFF
    return r, g, b


def color_category(r: int, g: int, b: int) -> str:
    sat = max(r, g, b) - min(r, g, b)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if sat <= 18:
        if lum <= 55:
            return "black"
        if lum <= 220:
            return "gray"
        return "white"
    return "chromatic"


def hasler_susstrunk_colorfulness(img_rgb: np.ndarray) -> float:
    """Hasler & Susstrunk (2003) perceptual colourfulness metric (0 = pure B&W, >40 = vivid colour)."""
    R = img_rgb[:, :, 0].astype(np.float32)
    G = img_rgb[:, :, 1].astype(np.float32)
    B = img_rgb[:, :, 2].astype(np.float32)
    rg = R - G
    yb = 0.5 * (R + G) - B
    std_root = math.sqrt(float(np.var(rg) + np.var(yb)))
    mean_root = math.sqrt(float(np.mean(rg) ** 2 + np.mean(yb) ** 2))
    return std_root + 0.3 * mean_root


def is_standard_aspect(aspect: float) -> float:
    # A4 portrait ~0.707, Letter portrait ~0.773, 4:3 ~1.333, A4 landscape ~1.414, 16:10 ~1.6, 16:9 ~1.778
    standards = (0.707, 0.773, 1.294, 1.333, 1.414, 1.600, 1.778)
    return 1.0 if any(abs(aspect - s) / s <= 0.045 for s in standards) else 0.0


def sample_indices(n: int, max_samples: int = 10):
    if n <= max_samples:
        return list(range(n))
    # Include first 2 pages, last page, and evenly spaced interior pages
    idxs = {0, 1, n - 1}
    step = (n - 2) / float(max_samples - 2)
    for k in range(max_samples - 2):
        idxs.add(min(n - 1, max(0, int(round(1 + k * step)))))
    return sorted(idxs)[:max_samples]


# ---------------------------------------------------------------------------
# PDF Feature Extractor (PyMuPDF + PIL thumbnails)
# ---------------------------------------------------------------------------
def extract_pdf_features(path: Path) -> dict:
    doc = pymupdf.open(path)
    n_pages = len(doc)
    if n_pages == 0:
        doc.close()
        raise ValueError("Empty PDF")

    idxs = sample_indices(n_pages, max_samples=10)
    render_idxs = set(sample_indices(n_pages, max_samples=4))

    aspects = []
    margins_l, margins_r, margins_t, margins_b = [], [], [], []
    content_ratios = []
    col_estimates = []
    font_size_weights = Counter()
    font_family_weights = Counter()
    font_base_set = set()
    rounded_sizes = set()
    all_sizes = []
    bold_chars = italic_chars = total_chars = 0
    all_caps_lines = total_lines = bullet_lines = 0
    line_lengths = []
    leading_ratios = []

    color_char_counts = Counter()
    quant_colors = set()
    white_bg_shares = []
    dark_bg_pages = 0
    colorfulness_vals = []
    has_color_visual_pages = 0

    tables_total = 0
    horiz_rules = 0
    vert_rules = 0
    colored_table_headers = 0
    images_total = 0
    drawings_total = 0
    words_per_page_list = []
    em_dashes = 0
    total_words = 0

    top_band_texts = []
    bot_band_texts = []

    for idx in idxs:
        page = doc[idx]
        rect = page.rect
        pw, ph = float(rect.width), float(rect.height)
        if pw <= 10 or ph <= 10:
            continue
        aspects.append(pw / ph)

        # Text dictionary extraction
        tdict = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
        blocks = tdict.get("blocks", [])

        min_x, max_x, min_y, max_y = pw, 0.0, ph, 0.0
        page_words = 0
        line_x_ranges = []
        top_txt_parts = []
        bot_txt_parts = []
        prev_baseline_y = None
        prev_line_size = None

        for b in blocks:
            if b.get("type", 0) != 0:
                continue
            bx0, by0, bx1, by1 = b["bbox"]
            if bx1 > bx0 and by1 > by0:
                min_x = min(min_x, max(0.0, bx0))
                max_x = max(max_x, min(pw, bx1))
                min_y = min(min_y, max(0.0, by0))
                max_y = max(max_y, min(ph, by1))

            for line in b.get("lines", []):
                lx0, ly0, lx1, ly1 = line["bbox"]
                line_text = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
                if not line_text:
                    continue
                total_lines += 1
                words = line_text.split()
                page_words += len(words)
                em_dashes += line_text.count("\u2014")
                if re.match(r"^([\u2022\u25aa\u25cf\u25e6\u2023\-\*]|(\d+|[a-zA-Z])[\.\)])\s+", line_text):
                    bullet_lines += 1
                alpha = [c for c in line_text if c.isalpha()]
                if len(alpha) >= 4 and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.9:
                    all_caps_lines += 1

                if ly1 < ph * 0.11:
                    top_txt_parts.append(re.sub(r"\d+", "#", line_text[:40]))
                elif ly0 > ph * 0.89:
                    bot_txt_parts.append(re.sub(r"\d+", "#", line_text[:40]))
                else:
                    if len(line_text) >= 20:
                        line_lengths.append(len(line_text))
                        line_x_ranges.append((lx0, lx1))

                # Spans inside line
                line_span_sizes = []
                for s in line.get("spans", []):
                    stxt = s.get("text", "")
                    slen = len(stxt.strip())
                    if slen == 0:
                        continue
                    sz = float(s.get("size", 10.0))
                    if sz < 4.0 or sz > 96.0:
                        continue
                    fname = s.get("font", "")
                    flags = int(s.get("flags", 0))
                    col_int = int(s.get("color", 0))

                    total_chars += slen
                    font_size_weights[round(sz * 2) / 2.0] += slen
                    rounded_sizes.add(round(sz))
                    all_sizes.append(sz)
                    line_span_sizes.append(sz)
                    font_family_weights[classify_font_family(fname)] += slen
                    font_base_set.add(normalize_font_base(fname))

                    if (flags & 16) or ("bold" in fname.lower()) or ("black" in fname.lower()):
                        bold_chars += slen
                    if (flags & 2) or ("ital" in fname.lower()) or ("obliq" in fname.lower()):
                        italic_chars += slen

                    r, g, b_col = rgb_from_int(col_int)
                    color_char_counts[color_category(r, g, b_col)] += slen
                    quant_colors.add((r // 32, g // 32, b_col // 32))

                if line_span_sizes:
                    cur_sz = float(np.median(line_span_sizes))
                    cur_y = float(ly1)
                    if prev_baseline_y is not None and prev_line_size is not None:
                        dy = cur_y - prev_baseline_y
                        if 0.85 * cur_sz < dy < 2.6 * cur_sz and abs(cur_sz - prev_line_size) < 1.2:
                            leading_ratios.append(dy / cur_sz)
                    prev_baseline_y = cur_y
                    prev_line_size = cur_sz

        words_per_page_list.append(page_words)
        total_words += page_words
        if top_txt_parts:
            top_band_texts.append(" ".join(top_txt_parts)[:50])
        if bot_txt_parts:
            bot_band_texts.append(" ".join(bot_txt_parts)[:50])

        # Margins & content box
        if max_x > min_x and max_y > min_y:
            margins_l.append(min_x / pw)
            margins_r.append((pw - max_x) / pw)
            margins_t.append(min_y / ph)
            margins_b.append((ph - max_y) / ph)
            content_ratios.append(((max_x - min_x) * (max_y - min_y)) / (pw * ph))

        # Column estimation via horizontal gutter check in middle third of page
        if len(line_x_ranges) >= 8:
            mid_l = pw * 0.46
            mid_r = pw * 0.54
            crossing = sum(1 for (x0, x1) in line_x_ranges if x0 < mid_l and x1 > mid_r)
            left_only = sum(1 for (x0, x1) in line_x_ranges if x1 <= pw * 0.53)
            right_only = sum(1 for (x0, x1) in line_x_ranges if x0 >= pw * 0.47)
            if left_only >= 4 and right_only >= 4 and crossing / len(line_x_ranges) < 0.25:
                col_estimates.append(2.0)
            else:
                col_estimates.append(1.0)
        else:
            col_estimates.append(1.0)

        # Vector drawings, rules, colored table-header boxes
        try:
            drawings = page.get_drawings()
        except Exception:
            drawings = []
        drawings_total += len(drawings)
        p_horiz = 0
        p_vert = 0
        for d in drawings[:500]:
            dr = d.get("rect")
            if not dr:
                continue
            dw, dh = float(dr.width), float(dr.height)
            # Detect horizontal / vertical rules
            if dw > pw * 0.12 and dh <= 3.5:
                p_horiz += 1
            elif dh > ph * 0.04 and dw <= 3.5:
                p_vert += 1
            # Detect wide chromatic banner/table header fill (height 12-45pt, width > 35% page)
            fill = d.get("fill")
            if fill and len(fill) == 3 and dw > pw * 0.35 and 10.0 <= dh <= 45.0:
                fr, fg, fb = int(fill[0] * 255), int(fill[1] * 255), int(fill[2] * 255)
                if color_category(fr, fg, fb) == "chromatic":
                    colored_table_headers += 1
        horiz_rules += p_horiz
        vert_rules += p_vert
        if p_horiz >= 3 or (p_horiz >= 2 and p_vert >= 2):
            tables_total += 1

        # Embedded images
        try:
            imgs = page.get_images(full=False)
            images_total += len(imgs)
        except Exception:
            pass

        # Pixel-level thumbnail inspection (whitespace, dark bg, Hasler-Susstrunk colourfulness)
        if idx in render_idxs:
            try:
                pix = page.get_pixmap(dpi=60, alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                white_mask = (arr[:, :, 0] >= 242) & (arr[:, :, 1] >= 242) & (arr[:, :, 2] >= 242)
                dark_mask = (arr[:, :, 0] <= 45) & (arr[:, :, 1] <= 45) & (arr[:, :, 2] <= 45)
                white_share = float(np.mean(white_mask))
                dark_share = float(np.mean(dark_mask))
                white_bg_shares.append(white_share)
                if dark_share > 0.45:
                    dark_bg_pages += 1
                hs = hasler_susstrunk_colorfulness(arr)
                colorfulness_vals.append(hs)
                if hs > 12.0 and (len(imgs) > 0 or len(drawings) > 25):
                    has_color_visual_pages += 1
            except Exception:
                pass

    doc.close()

    n_samp = max(1, len(aspects))
    aspect = float(np.median(aspects)) if aspects else 0.77
    body_size = float(font_size_weights.most_common(1)[0][0]) if font_size_weights else 10.5
    body_near = [s for s in all_sizes if abs(s - body_size) <= 2.0]
    body_std = float(np.std(body_near)) if len(body_near) > 2 else 0.0
    p99 = float(np.percentile(all_sizes, 99)) if all_sizes else body_size * 1.4
    p90 = float(np.percentile(all_sizes, 92)) if all_sizes else body_size * 1.2
    h1_ratio = min(5.0, p99 / max(body_size, 5.0))
    h2_ratio = min(4.0, p90 / max(body_size, 5.0))

    tc = max(1, total_chars)
    tl = max(1, total_lines)
    ml = float(np.median(margins_l)) if margins_l else 0.12
    mr = float(np.median(margins_r)) if margins_r else 0.12
    mt = float(np.median(margins_t)) if margins_t else 0.10
    mb = float(np.median(margins_b)) if margins_b else 0.10
    sym_lr = 1.0 - abs(ml - mr) / (ml + mr + 1e-4)

    mean_cpl = float(np.median(line_lengths)) if line_lengths else 68.0
    leading = float(np.median(leading_ratios)) if leading_ratios else 1.28

    black_sh = color_char_counts["black"] / tc
    gray_sh = color_char_counts["gray"] / tc
    chrom_sh = color_char_counts["chromatic"] / tc
    white_bg = float(np.mean(white_bg_shares)) if white_bg_shares else 0.85
    dark_bg_sh = dark_bg_pages / max(1, len(white_bg_shares))
    hs_mean = float(np.mean(colorfulness_vals)) if colorfulness_vals else 5.0
    prose_mono = max(0.0, min(1.0, (black_sh + 0.5 * gray_sh) * white_bg * (1.0 - chrom_sh)))

    wpp_mean = float(np.mean(words_per_page_list)) if words_per_page_list else 250.0
    wpp_cv = float(np.std(words_per_page_list) / (wpp_mean + 1.0)) if len(words_per_page_list) > 1 else 0.0

    # Running header/footer consistency
    has_hdr = 1.0 if len(top_band_texts) >= 2 and Counter(top_band_texts).most_common(1)[0][1] >= 2 else 0.0
    has_ftr = 1.0 if len(bot_band_texts) >= 2 and Counter(bot_band_texts).most_common(1)[0][1] >= 2 else 0.0

    feats = {
        "page_count_log": math.log1p(n_pages),
        "aspect_ratio": aspect,
        "is_landscape": 1.0 if aspect > 1.05 else 0.0,
        "is_standard_paper": is_standard_aspect(aspect),
        "margin_left_ratio": min(0.45, max(0.0, ml)),
        "margin_right_ratio": min(0.45, max(0.0, mr)),
        "margin_top_ratio": min(0.45, max(0.0, mt)),
        "margin_bottom_ratio": min(0.45, max(0.0, mb)),
        "margin_symmetry_lr": max(0.0, min(1.0, sym_lr)),
        "content_area_ratio": float(np.median(content_ratios)) if content_ratios else 0.65,
        "whitespace_ratio": white_bg,
        "estimated_columns": float(np.median(col_estimates)) if col_estimates else 1.0,
        "body_font_size_pt": body_size,
        "body_font_size_std": body_std,
        "h1_to_body_ratio": h1_ratio,
        "h2_to_body_ratio": h2_ratio,
        "distinct_font_families": float(min(20, len(font_base_set))),
        "distinct_font_sizes": float(min(25, len(rounded_sizes))),
        "serif_share": font_family_weights["serif"] / tc,
        "sans_share": font_family_weights["sans"] / tc,
        "mono_share": font_family_weights["mono"] / tc,
        "bold_ratio": bold_chars / tc,
        "italic_ratio": italic_chars / tc,
        "all_caps_ratio": all_caps_lines / tl,
        "leading_ratio": min(2.8, max(0.9, leading)),
        "mean_chars_per_line": min(180.0, max(10.0, mean_cpl)),
        "measure_in_sweet_spot": 1.0 if 45.0 <= mean_cpl <= 90.0 else 0.0,
        "has_clear_hierarchy": 1.0 if (1.22 <= h1_ratio <= 3.5 and len(rounded_sizes) >= 3) else 0.0,
        "black_text_share": black_sh,
        "gray_text_share": gray_sh,
        "chromatic_text_share": chrom_sh,
        "distinct_text_colors": float(min(20, len(quant_colors))),
        "white_bg_pixel_share": white_bg,
        "dark_bg_page_share": dark_bg_sh,
        "visual_colorfulness_hs": min(120.0, hs_mean),
        "prose_monochrome_score": prose_mono,
        "colored_table_header_flag": 1.0 if colored_table_headers >= 1 else 0.0,
        "has_color_visuals": 1.0 if has_color_visual_pages >= 1 else 0.0,
        "tables_per_page": tables_total / n_samp,
        "horiz_rule_per_page": min(40.0, horiz_rules / n_samp),
        "vert_rule_per_page": min(40.0, vert_rules / n_samp),
        "booktabs_ratio": horiz_rules / float(horiz_rules + vert_rules + 1.0),
        "images_per_page": min(20.0, images_total / n_samp),
        "vector_drawings_per_page": min(300.0, drawings_total / n_samp),
        "has_running_header": has_hdr,
        "has_running_footer": has_ftr,
        "words_per_page": min(1500.0, wpp_mean),
        "text_density_cv": min(3.0, wpp_cv),
        "bullet_line_ratio": bullet_lines / tl,
        "em_dash_per_1k_words": min(50.0, (em_dashes * 1000.0) / max(1, total_words)),
    }
    return feats


# ---------------------------------------------------------------------------
# DOCX Feature Extractor (python-docx)
# ---------------------------------------------------------------------------
def extract_docx_features(path: Path) -> dict:
    d = docx.Document(path)
    sec = d.sections[0] if d.sections else None
    pw_pt = (sec.page_width.pt if sec and sec.page_width else 612.0)
    ph_pt = (sec.page_height.pt if sec and sec.page_height else 792.0)
    ml = (sec.left_margin.pt / pw_pt) if (sec and sec.left_margin) else 0.118
    mr = (sec.right_margin.pt / pw_pt) if (sec and sec.right_margin) else 0.118
    mt = (sec.top_margin.pt / ph_pt) if (sec and sec.top_margin) else 0.091
    mb = (sec.bottom_margin.pt / ph_pt) if (sec and sec.bottom_margin) else 0.091
    aspect = pw_pt / max(ph_pt, 1.0)

    # Normal style defaults
    default_font = "Calibri"
    default_size = 11.0
    try:
        norm = d.styles["Normal"]
        if norm.font.name:
            default_font = norm.font.name
        if norm.font.size:
            default_size = norm.font.size.pt
    except Exception:
        pass

    font_size_weights = Counter()
    font_family_weights = Counter()
    font_base_set = set()
    rounded_sizes = set()
    all_sizes = []
    bold_chars = italic_chars = total_chars = 0
    all_caps_paras = total_paras = bullet_paras = 0
    color_counts = Counter()
    quant_colors = set()
    leading_vals = []
    heading_sizes = []
    total_words = 0
    em_dashes = 0

    for p in d.paragraphs[:600]:
        txt = p.text.strip()
        if not txt:
            continue
        total_paras += 1
        words = txt.split()
        total_words += len(words)
        em_dashes += txt.count("\u2014")
        sname = (p.style.name if p.style else "") or ""
        if "list" in sname.lower() or re.match(r"^([\u2022\-\*]|\d+[\.\)])\s+", txt):
            bullet_paras += 1
        alpha = [c for c in txt if c.isalpha()]
        if len(alpha) >= 4 and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.9:
            all_caps_paras += 1
        if p.paragraph_format.line_spacing:
            ls = p.paragraph_format.line_spacing
            if isinstance(ls, (int, float)) and 0.9 <= ls <= 2.5:
                leading_vals.append(float(ls) * 1.15)
        is_heading = sname.lower().startswith("heading") or sname.lower() == "title"

        style_sz = default_size
        style_fn = default_font
        try:
            if p.style and p.style.font:
                if p.style.font.size:
                    style_sz = p.style.font.size.pt
                if p.style.font.name:
                    style_fn = p.style.font.name
        except Exception:
            pass
        if is_heading and style_sz == default_size:
            if "1" in sname or "title" in sname.lower():
                style_sz = default_size * 1.45
            elif "2" in sname:
                style_sz = default_size * 1.25
            else:
                style_sz = default_size * 1.12

        for run in p.runs:
            rtxt = run.text.strip()
            if not rtxt:
                continue
            rlen = len(rtxt)
            total_chars += rlen
            sz = run.font.size.pt if (run.font and run.font.size) else style_sz
            fn = run.font.name if (run.font and run.font.name) else style_fn
            font_size_weights[round(sz * 2) / 2.0] += rlen
            rounded_sizes.add(round(sz))
            all_sizes.append(sz)
            if is_heading:
                heading_sizes.append(sz)
            font_family_weights[classify_font_family(fn)] += rlen
            font_base_set.add(normalize_font_base(fn))
            if run.bold or is_heading:
                bold_chars += rlen
            if run.italic:
                italic_chars += rlen
            col_cat = "black"
            rgb_q = (0, 0, 0)
            try:
                if run.font and run.font.color and run.font.color.rgb:
                    rgb = run.font.color.rgb
                    r, g, b = rgb[0], rgb[1], rgb[2]
                    col_cat = color_category(r, g, b)
                    rgb_q = (r // 32, g // 32, b // 32)
            except Exception:
                pass
            color_counts[col_cat] += rlen
            quant_colors.add(rgb_q)

    # Tables & shading/border inspection in OOXML
    n_tables = len(d.tables)
    colored_tbl_hdr = 0
    vert_borders = 0
    horiz_borders = 0
    for tbl in d.tables[:25]:
        xml_str = tbl._tbl.xml
        if re.search(r'w:shd[^>]*w:fill="([0-9A-Fa-f]{6})"', xml_str):
            for hx in re.findall(r'w:shd[^>]*w:fill="([0-9A-Fa-f]{6})"', xml_str)[:12]:
                r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
                if color_category(r, g, b) == "chromatic":
                    colored_tbl_hdr = 1
        if 'w:insideV' in xml_str and 'w:val="none"' not in xml_str:
            vert_borders += 4
        if 'w:insideH' in xml_str or 'w:top' in xml_str:
            horiz_borders += 4

    est_pages = max(1, int(round(total_words / 360.0 + n_tables * 0.35)))
    n_images = len(d.inline_shapes)
    has_hdr = 1.0 if (sec and sec.header and any(p.text.strip() for p in sec.header.paragraphs)) else 0.0
    has_ftr = 1.0 if (sec and sec.footer and any(p.text.strip() for p in sec.footer.paragraphs)) else 0.0

    body_size = float(font_size_weights.most_common(1)[0][0]) if font_size_weights else default_size
    body_near = [s for s in all_sizes if abs(s - body_size) <= 2.0]
    h1_sz = max(heading_sizes) if heading_sizes else (float(np.percentile(all_sizes, 99)) if all_sizes else body_size * 1.3)
    h2_sz = float(np.median(heading_sizes)) if heading_sizes else (float(np.percentile(all_sizes, 92)) if all_sizes else body_size * 1.15)
    h1_ratio = min(5.0, h1_sz / max(body_size, 5.0))
    h2_ratio = min(4.0, h2_sz / max(body_size, 5.0))

    # Estimate chars per line from printable text width & font size
    printable_w_pt = max(100.0, pw_pt * (1.0 - ml - mr))
    est_cpl = printable_w_pt / (body_size * 0.50)

    tc = max(1, total_chars)
    tp = max(1, total_paras)
    black_sh = color_counts["black"] / tc
    gray_sh = color_counts["gray"] / tc
    chrom_sh = color_counts["chromatic"] / tc
    content_area = max(0.2, (1.0 - ml - mr) * (1.0 - mt - mb))
    ws = max(0.55, min(0.95, 1.0 - content_area * 0.32))
    sym_lr = 1.0 - abs(ml - mr) / (ml + mr + 1e-4)

    return {
        "page_count_log": math.log1p(est_pages),
        "aspect_ratio": aspect,
        "is_landscape": 1.0 if aspect > 1.05 else 0.0,
        "is_standard_paper": is_standard_aspect(aspect),
        "margin_left_ratio": min(0.45, max(0.0, ml)),
        "margin_right_ratio": min(0.45, max(0.0, mr)),
        "margin_top_ratio": min(0.45, max(0.0, mt)),
        "margin_bottom_ratio": min(0.45, max(0.0, mb)),
        "margin_symmetry_lr": max(0.0, min(1.0, sym_lr)),
        "content_area_ratio": content_area,
        "whitespace_ratio": ws,
        "estimated_columns": 1.0,
        "body_font_size_pt": body_size,
        "body_font_size_std": float(np.std(body_near)) if len(body_near) > 2 else 0.0,
        "h1_to_body_ratio": h1_ratio,
        "h2_to_body_ratio": h2_ratio,
        "distinct_font_families": float(min(20, max(1, len(font_base_set)))),
        "distinct_font_sizes": float(min(25, max(1, len(rounded_sizes)))),
        "serif_share": font_family_weights["serif"] / tc,
        "sans_share": font_family_weights["sans"] / tc,
        "mono_share": font_family_weights["mono"] / tc,
        "bold_ratio": bold_chars / tc,
        "italic_ratio": italic_chars / tc,
        "all_caps_ratio": all_caps_paras / tp,
        "leading_ratio": float(np.median(leading_vals)) if leading_vals else 1.25,
        "mean_chars_per_line": min(180.0, max(15.0, est_cpl)),
        "measure_in_sweet_spot": 1.0 if 45.0 <= est_cpl <= 90.0 else 0.0,
        "has_clear_hierarchy": 1.0 if (1.22 <= h1_ratio <= 3.5 and len(rounded_sizes) >= 3) else 0.0,
        "black_text_share": black_sh,
        "gray_text_share": gray_sh,
        "chromatic_text_share": chrom_sh,
        "distinct_text_colors": float(min(20, max(1, len(quant_colors)))),
        "white_bg_pixel_share": ws,
        "dark_bg_page_share": 0.0,
        "visual_colorfulness_hs": 4.0 + 35.0 * chrom_sh + 12.0 * colored_tbl_hdr + (8.0 if n_images > 0 else 0.0),
        "prose_monochrome_score": max(0.0, min(1.0, (black_sh + 0.5 * gray_sh) * ws * (1.0 - chrom_sh))),
        "colored_table_header_flag": float(colored_tbl_hdr),
        "has_color_visuals": 1.0 if n_images > 0 else 0.0,
        "tables_per_page": n_tables / float(est_pages),
        "horiz_rule_per_page": min(40.0, horiz_borders / float(est_pages)),
        "vert_rule_per_page": min(40.0, vert_borders / float(est_pages)),
        "booktabs_ratio": horiz_borders / float(horiz_borders + vert_borders + 1.0),
        "images_per_page": min(20.0, n_images / float(est_pages)),
        "vector_drawings_per_page": 0.0,
        "has_running_header": has_hdr,
        "has_running_footer": has_ftr,
        "words_per_page": min(1500.0, total_words / float(est_pages)),
        "text_density_cv": 0.25,
        "bullet_line_ratio": bullet_paras / tp,
        "em_dash_per_1k_words": min(50.0, (em_dashes * 1000.0) / max(1, total_words)),
    }


# ---------------------------------------------------------------------------
# PPTX Feature Extractor (python-pptx)
# ---------------------------------------------------------------------------
def extract_pptx_features(path: Path) -> dict:
    prs = pptx.Presentation(path)
    n_slides = len(prs.slides)
    if n_slides == 0:
        raise ValueError("Empty PPTX")
    sw = float(prs.slide_width)
    sh = float(prs.slide_height)
    aspect = sw / max(sh, 1.0)

    idxs = sample_indices(n_slides, max_samples=15)
    font_size_weights = Counter()
    font_family_weights = Counter()
    font_base_set = set()
    rounded_sizes = set()
    all_sizes = []
    title_sizes = []
    bold_chars = italic_chars = total_chars = 0
    all_caps_lines = total_lines = bullet_lines = 0
    color_counts = Counter()
    quant_colors = set()
    margins_l, margins_r, margins_t, margins_b = [], [], [], []
    content_ratios = []
    words_per_slide = []
    n_tables = n_images = n_charts = 0
    em_dashes = total_words = 0

    for idx in idxs:
        slide = prs.slides[idx]
        min_x, max_x, min_y, max_y = sw, 0.0, sh, 0.0
        s_words = 0
        for shape in slide.shapes:
            if shape.left is not None and shape.width is not None and shape.width > 0:
                min_x = min(min_x, max(0.0, float(shape.left)))
                max_x = max(max_x, min(sw, float(shape.left + shape.width)))
            if shape.top is not None and shape.height is not None and shape.height > 0:
                min_y = min(min_y, max(0.0, float(shape.top)))
                max_y = max(max_y, min(sh, float(shape.top + shape.height)))
            if shape.has_table:
                n_tables += 1
            if shape.has_chart:
                n_charts += 1
            if shape.shape_type == 13:  # PICTURE
                n_images += 1
            if not shape.has_text_frame:
                continue
            is_title = False
            try:
                if shape == slide.shapes.title:
                    is_title = True
            except Exception:
                pass
            for p in shape.text_frame.paragraphs:
                txt = p.text.strip()
                if not txt:
                    continue
                total_lines += 1
                w = txt.split()
                s_words += len(w)
                total_words += len(w)
                em_dashes += txt.count("\u2014")
                if p.level > 0 or re.match(r"^([\u2022\-\*])\s+", txt):
                    bullet_lines += 1
                alpha = [c for c in txt if c.isalpha()]
                if len(alpha) >= 4 and sum(1 for c in alpha if c.isupper()) / len(alpha) > 0.9:
                    all_caps_lines += 1
                for run in p.runs:
                    rtxt = run.text.strip()
                    if not rtxt:
                        continue
                    rlen = len(rtxt)
                    total_chars += rlen
                    sz = run.font.size.pt if (run.font and run.font.size) else (24.0 if is_title else 14.0)
                    fn = run.font.name if (run.font and run.font.name) else "Calibri"
                    font_size_weights[round(sz * 2) / 2.0] += rlen
                    rounded_sizes.add(round(sz))
                    all_sizes.append(sz)
                    if is_title:
                        title_sizes.append(sz)
                    font_family_weights[classify_font_family(fn)] += rlen
                    font_base_set.add(normalize_font_base(fn))
                    if run.font.bold or is_title:
                        bold_chars += rlen
                    if run.font.italic:
                        italic_chars += rlen
                    col_cat = "black"
                    rgb_q = (0, 0, 0)
                    try:
                        if run.font.color and run.font.color.type == 1 and run.font.color.rgb:
                            rgb = run.font.color.rgb
                            col_cat = color_category(rgb[0], rgb[1], rgb[2])
                            rgb_q = (rgb[0] // 32, rgb[1] // 32, rgb[2] // 32)
                    except Exception:
                        pass
                    color_counts[col_cat] += rlen
                    quant_colors.add(rgb_q)
        words_per_slide.append(s_words)
        if max_x > min_x and max_y > min_y:
            margins_l.append(min_x / sw)
            margins_r.append((sw - max_x) / sw)
            margins_t.append(min_y / sh)
            margins_b.append((sh - max_y) / sh)
            content_ratios.append(((max_x - min_x) * (max_y - min_y)) / (sw * sh))

    n_samp = max(1, len(idxs))
    body_size = float(font_size_weights.most_common(1)[0][0]) if font_size_weights else 14.0
    body_near = [s for s in all_sizes if abs(s - body_size) <= 2.5]
    h1_sz = float(np.median(title_sizes)) if title_sizes else (float(np.percentile(all_sizes, 95)) if all_sizes else 24.0)
    h1_ratio = min(5.0, max(1.0, h1_sz / max(body_size, 8.0)))
    h2_ratio = min(4.0, (float(np.percentile(all_sizes, 85)) if all_sizes else body_size * 1.2) / max(body_size, 8.0))
    ml = float(np.median(margins_l)) if margins_l else 0.06
    mr = float(np.median(margins_r)) if margins_r else 0.06
    mt = float(np.median(margins_t)) if margins_t else 0.06
    mb = float(np.median(margins_b)) if margins_b else 0.06
    sym_lr = 1.0 - abs(ml - mr) / (ml + mr + 1e-4)

    tc = max(1, total_chars)
    tl = max(1, total_lines)
    black_sh = color_counts["black"] / tc
    gray_sh = color_counts["gray"] / tc
    chrom_sh = color_counts["chromatic"] / tc
    wpp_mean = float(np.mean(words_per_slide)) if words_per_slide else 60.0
    wpp_cv = float(np.std(words_per_slide) / (wpp_mean + 1.0)) if len(words_per_slide) > 1 else 0.0
    ca = float(np.median(content_ratios)) if content_ratios else 0.72
    ws = max(0.35, min(0.92, 1.0 - ca * 0.45))

    return {
        "page_count_log": math.log1p(n_slides),
        "aspect_ratio": aspect,
        "is_landscape": 1.0 if aspect > 1.05 else 0.0,
        "is_standard_paper": is_standard_aspect(aspect),
        "margin_left_ratio": min(0.45, max(0.0, ml)),
        "margin_right_ratio": min(0.45, max(0.0, mr)),
        "margin_top_ratio": min(0.45, max(0.0, mt)),
        "margin_bottom_ratio": min(0.45, max(0.0, mb)),
        "margin_symmetry_lr": max(0.0, min(1.0, sym_lr)),
        "content_area_ratio": ca,
        "whitespace_ratio": ws,
        "estimated_columns": 2.0 if ca > 0.65 else 1.0,
        "body_font_size_pt": body_size,
        "body_font_size_std": float(np.std(body_near)) if len(body_near) > 2 else 0.0,
        "h1_to_body_ratio": h1_ratio,
        "h2_to_body_ratio": h2_ratio,
        "distinct_font_families": float(min(20, max(1, len(font_base_set)))),
        "distinct_font_sizes": float(min(25, max(1, len(rounded_sizes)))),
        "serif_share": font_family_weights["serif"] / tc,
        "sans_share": font_family_weights["sans"] / tc,
        "mono_share": font_family_weights["mono"] / tc,
        "bold_ratio": bold_chars / tc,
        "italic_ratio": italic_chars / tc,
        "all_caps_ratio": all_caps_lines / tl,
        "leading_ratio": 1.22,
        "mean_chars_per_line": 52.0,
        "measure_in_sweet_spot": 1.0,
        "has_clear_hierarchy": 1.0 if (1.25 <= h1_ratio <= 3.8 and len(rounded_sizes) >= 2) else 0.0,
        "black_text_share": black_sh,
        "gray_text_share": gray_sh,
        "chromatic_text_share": chrom_sh,
        "distinct_text_colors": float(min(20, max(1, len(quant_colors)))),
        "white_bg_pixel_share": ws,
        "dark_bg_page_share": 0.15,
        "visual_colorfulness_hs": 18.0 + 40.0 * chrom_sh + 10.0 * (n_charts > 0),
        "prose_monochrome_score": max(0.0, min(1.0, (black_sh + 0.5 * gray_sh) * ws * (1.0 - chrom_sh))),
        "colored_table_header_flag": 0.0,
        "has_color_visuals": 1.0 if (n_charts > 0 or n_images > 0) else 0.0,
        "tables_per_page": n_tables / float(n_samp),
        "horiz_rule_per_page": 1.0,
        "vert_rule_per_page": 0.0,
        "booktabs_ratio": 0.5,
        "images_per_page": min(20.0, n_images / float(n_samp)),
        "vector_drawings_per_page": min(300.0, n_charts * 15.0 / float(n_samp)),
        "has_running_header": 1.0 if len(title_sizes) >= 2 else 0.0,
        "has_running_footer": 1.0,
        "words_per_page": min(1500.0, wpp_mean),
        "text_density_cv": min(3.0, wpp_cv),
        "bullet_line_ratio": bullet_lines / tl,
        "em_dash_per_1k_words": min(50.0, (em_dashes * 1000.0) / max(1, total_words)),
    }


def extract_document_features(path: Path) -> dict:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf_features(path)
    if ext == ".docx":
        return extract_docx_features(path)
    if ext == ".pptx":
        return extract_pptx_features(path)
    raise ValueError(f"Unsupported format: {ext}")


def _worker(rec):
    fmt = rec.get("format")
    if fmt not in ("pdf", "docx", "pptx"):
        return None
    p = Path(rec["path"])
    if not p.exists():
        return None
    try:
        feats = extract_document_features(p)
        # Sanitize any NaN/Inf
        clean_feats = {}
        for k in FEATURE_NAMES:
            v = float(feats.get(k, 0.0))
            if not math.isfinite(v):
                v = 0.0
            clean_feats[k] = round(v, 5)
        return {
            "file": rec["file"],
            "path": rec["path"],
            "category": rec["category"],
            "format": fmt,
            "source": rec.get("source", ""),
            "features": clean_feats,
        }
    except Exception as e:
        return {"error": str(e)[:120], "file": rec.get("file", "")}


def main():
    t0 = time.time()
    manifest_path = Path("/home/antigravity/doc_design_corpus/artifacts/corpus_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    docs = [d for d in manifest["documents"] if d.get("format") in ("pdf", "docx", "pptx")]
    print(f"Extracting 50 design features from {len(docs)} binary documents (4 workers)...")

    rows = []
    errors = 0
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker, d) for d in docs]
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res is None:
                continue
            if "error" in res:
                errors += 1
            else:
                rows.append(res)
            if i % 100 == 0 or i == len(docs):
                print(f"  progress: {i}/{len(docs)} ({len(rows)} extracted, {errors} errors, {time.time()-t0:.1f}s)")

    out_jsonl = Path("/home/antigravity/doc_design_corpus/artifacts/document_design_features.jsonl")
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Summary stats by category
    by_cat = Counter(r["category"] for r in rows)
    by_fmt = Counter(r["format"] for r in rows)
    print(f"\nDONE feature extraction: {len(rows)} documents extracted in {time.time()-t0:.1f}s ({errors} errors).")
    print("By category:", dict(by_cat))
    print("By format:", dict(by_fmt))


if __name__ == "__main__":
    main()
