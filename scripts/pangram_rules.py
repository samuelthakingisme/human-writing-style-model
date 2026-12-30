#!/usr/bin/env python3
"""
Domain-Agnostic Pangram Labs AI-Writing Quirk & Stylometric Rule Engine.
Encodes empirical AI-writing tells documented by Pangram Labs:
  - Zero-tolerance hard gates: em dashes, unusual Unicode glyphs, prose math shortcuts,
    ~120 AI-slop lexical stems, 32 contrastive/cliche phrases, inline bold prose bloat,
    and mid-essay bullet lists.
  - 27 continuous stylometric features: sentence-length burstiness, clause complexity,
    punctuation cadence, opener diversity, trailing participles, and triads.

Completely domain-independent: works on finance, policy, STEM, medicine, law,
economics, history, engineering, and business reports.
"""

import math
import re
from collections import Counter

# 1. Zero-tolerance punctuation & Unicode tells
EM_DASH_PATTERNS = [
    r"\u2014",       # em dash
    r"&mdash;",
    r"&#8212;",
    r" -- ",         # double-hyphen em-dash substitute
]

# Unusual Unicode glyphs strongly over-represented in LLM prose
UNUSUAL_UNICODE_IN_PROSE = [
    "\u2192",        # right arrow
    "\u2190",        # left arrow
    "\u2248",        # approximately equal
    "\u2500",        # box drawing horizontal
    "\u26a0",        # warning sign
    "\u2705",        # white heavy check mark
    "\u2714",        # heavy check mark
    "\U0001f680",    # rocket
    "\u274c",        # cross mark
]

# Math shortcut glyphs disallowed in running narrative prose (allowed only in equations/table cells)
PROSE_SHORTCUT_GLYPHS = ["\u2265", "\u2264", "\u2248", "\u2192"]

# 2. High-multiplier Pangram AI words & stems
PANGRAM_BANNED_WORDS = [
    "delve", "delves", "delved", "delving",
    "tapestry", "tapestries",
    "kaleidoscope", "kaleidoscopes",
    "symphony", "whimsy", "whimsical",
    "paramount", "pivotal", "pivotally",
    "crucial", "crucially",
    "strikingly", "profoundly", "starkly",
    "underscore", "underscores", "underscored", "underscoring",
    "underpin", "underpins", "underpinned", "underpinning",
    "foster", "fosters", "fostered", "fostering",
    "harness", "harnesses", "harnessed", "harnessing",
    "unleash", "unleashes", "unleashed", "unleashing",
    "unlock", "unlocks", "unlocked", "unlocking",
    "navigate", "navigates", "navigated", "navigating",
    "elevate", "elevates", "elevated", "elevating",
    "elucidate", "elucidates", "elucidated", "elucidating",
    "embark", "embarks", "embarked", "embarking",
    "embody", "embodies", "embodied", "embodying",
    "embrace", "embraces", "embraced", "embracing",
    "empower", "empowers", "empowered", "empowering",
    "endeavor", "endeavors", "endeavour", "endeavours",
    "entwine", "entwines", "entwined", "entwining",
    "intertwine", "intertwines", "intertwined", "intertwining",
    "exacerbate", "exacerbates", "exacerbated", "exacerbating",
    "exemplify", "exemplifies", "exemplified", "exemplifying",
    "facet", "facets", "multifaceted",
    "grapple", "grapples", "grappled", "grappling",
    "groundbreaking", "game-changer", "game-changing",
    "illuminate", "illuminates", "illuminated", "illuminating",
    "interplay", "intricate", "intricacies",
    "landscape", "landscapes",
    "realm", "realms",
    "testament", "testaments",
    "meticulous", "meticulously", "meticulousness",
    "moreover", "additionally", "notably", "furthermore",
    "nuance", "nuanced", "nuances",
    "poignant", "poignantly",
    "relentless", "relentlessly",
    "resonate", "resonates", "resonated", "resonating",
    "reverberate", "reverberates",
    "seamless", "seamlessly",
    "showcase", "showcases", "showcased", "showcasing",
    "timeless", "tireless", "tirelessly",
    "transcend", "transcends", "transcended", "transcending",
    "transformative", "unravel", "unravels", "unraveled", "unraveling",
    "vibrant", "vibrantly", "vital", "vivid", "vividly",
    "compelling", "ever-evolving", "fast-paced",
    "stark", "breathtaking", "unprecedented",
    "catalyse", "catalyze", "catalysing", "catalyzing",
    "imperative", "imperatives", "beacon", "cornerstone",
    "bedrock", "linchpin", "watershed", "myriad", "plethora",
]

# 3. Pangram AI phrases & syntactic templates
PANGRAM_BANNED_PHRASES = [
    r"\bnot only\b[^.?!]{1,80}\bbut also\b",
    r"\bnot just\b[^.?!]{1,60}\bbut\b",
    r"\bis not (?:a |an |simply |merely |just )?[^.?!]{2,50}[,;:]\s*it is\b",
    r"\bdoes not merely\b",
    r"\bbeyond mere\b",
    r"\bshed(?:s|ding)? light on\b",
    r"\bserves? as a\b",
    r"\bpaving the way\b",
    r"\bcautionary tale\b",
    r"\bstark reminder\b",
    r"\bstark contrast\b",
    r"\bby stark contrast\b",
    r"\bvaluable insights?\b",
    r"\bimportant to note\b",
    r"\bcrucial to note\b",
    r"\bit is worth noting\b",
    r"\bit bears noting\b",
    r"\bin conclusion\b",
    r"\bin summary\b",
    r"\boverall,\s+this\b",
    r"\bin today's\b",
    r"\bat the end of the day\b",
    r"\bplays? a (?:crucial|pivotal|vital|key|significant) role\b",
    r"\bhighlights? the importance\b",
    r"\bstands? as a testament\b",
    r"\bfrom\s+\w+\s+to\s+\w+,\s+",
    r"\bcertainly!\b",
    r"\bhere(?:'s| is) what you need to know\b",
    r"\bthis paper presents\b",
    r"\bthe rise of\b",
    r"\bdouble-edged sword\b",
    r"\bparadigm shift\b",
]

TRAILING_PARTICIPLE_RE = re.compile(
    r",\s+(?:highlighting|underscoring|demonstrating|illustrating|revealing|reflecting|"
    r"reinforcing|confirming|suggesting|indicating|creating|driving|making|enabling|"
    r"ensuring|leaving|pushing|cutting|reducing|raising|lifting|yielding|turning)\b",
    re.IGNORECASE,
)

TRIAD_RE = re.compile(
    r"\b[A-Za-z][A-Za-z\-]{2,}(?:\s+[A-Za-z\-]{2,}){0,3},\s+"
    r"[A-Za-z][A-Za-z\-]{2,}(?:\s+[A-Za-z\-]{2,}){0,3},\s+and\s+"
    r"[A-Za-z][A-Za-z\-]{2,}(?:\s+[A-Za-z\-]{2,}){0,3}\b"
)

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

BANNED_WORD_SET = set(PANGRAM_BANNED_WORDS)
BANNED_PHRASE_RES = [re.compile(p, re.IGNORECASE) for p in PANGRAM_BANNED_PHRASES]


def extract_stylometric_features(text: str) -> dict:
    """Compute a 27-feature domain-agnostic stylometric + Pangram-tell vector."""
    clean = re.sub(r"\s+", " ", text).strip()
    words = WORD_RE.findall(clean)
    n_words = max(len(words), 1)
    scale = 1000.0 / n_words

    sents = [s.strip() for s in SENT_SPLIT_RE.split(clean) if len(WORD_RE.findall(s)) >= 3]
    if not sents:
        sents = [clean]
    sent_lens = [len(WORD_RE.findall(s)) for s in sents]
    mean_sl = sum(sent_lens) / len(sent_lens)
    var_sl = sum((x - mean_sl) ** 2 for x in sent_lens) / max(len(sent_lens), 1)
    std_sl = math.sqrt(var_sl)
    cv_sl = std_sl / max(mean_sl, 1.0)
    short_sent_ratio = sum(1 for x in sent_lens if x <= 14) / len(sent_lens)
    long_sent_ratio = sum(1 for x in sent_lens if x >= 32) / len(sent_lens)

    lower_words = [w.lower() for w in words]
    unique_ratio = len(set(lower_words)) / n_words
    avg_word_len = sum(len(w) for w in lower_words) / n_words
    long_word_ratio = sum(1 for w in lower_words if len(w) >= 8) / n_words

    em_dash_cnt = sum(len(re.findall(p, text)) for p in EM_DASH_PATTERNS)
    en_dash_cnt = text.count("\u2013")
    semicolon_cnt = text.count(";")
    colon_cnt = text.count(":")
    paren_cnt = text.count("(")
    comma_cnt = text.count(",")
    quote_cnt = text.count('"') + text.count("\u201c")
    exclam_cnt = text.count("!")

    unusual_uni_cnt = sum(text.count(ch) for ch in UNUSUAL_UNICODE_IN_PROSE)
    prose_glyph_cnt = sum(text.count(ch) for ch in PROSE_SHORTCUT_GLYPHS)

    banned_word_hits = [w for w in lower_words if w in BANNED_WORD_SET]
    banned_phrase_hits = sum(len(rx.findall(clean)) for rx in BANNED_PHRASE_RES)
    trailing_part_cnt = len(TRAILING_PARTICIPLE_RE.findall(clean))
    triad_cnt = len(TRIAD_RE.findall(clean))

    openers = [WORD_RE.findall(s)[0].lower() for s in sents if WORD_RE.findall(s)]
    opener_diversity = len(set(openers)) / max(len(openers), 1)
    throat_openers = sum(
        1 for o in openers
        if o in {
            "first", "second", "third", "fourth", "finally",
            "moreover", "furthermore", "additionally", "crucially",
            "notably", "strikingly", "overall", "consequently",
        }
    ) / max(len(openers), 1)

    conj_start_ratio = sum(1 for o in openers if o in {"but", "and", "yet", "still"}) / max(len(openers), 1)
    adverb_ly_ratio = sum(1 for w in lower_words if w.endswith("ly") and len(w) > 4) / n_words
    passive_aux_ratio = len(re.findall(r"\b(?:is|are|was|were|been|being)\s+[a-z]+ed\b", clean.lower())) / max(len(sents), 1)
    comma_per_sent = comma_cnt / max(len(sents), 1)

    return {
        "n_words": n_words,
        "n_sents": len(sents),
        "mean_sent_len": round(mean_sl, 3),
        "std_sent_len": round(std_sl, 3),
        "cv_sent_len": round(cv_sl, 3),
        "short_sent_ratio": round(short_sent_ratio, 4),
        "long_sent_ratio": round(long_sent_ratio, 4),
        "type_token_ratio": round(unique_ratio, 4),
        "avg_word_len": round(avg_word_len, 4),
        "long_word_ratio": round(long_word_ratio, 4),
        "em_dash_per_1k": round(em_dash_cnt * scale, 4),
        "en_dash_per_1k": round(en_dash_cnt * scale, 4),
        "semicolon_per_1k": round(semicolon_cnt * scale, 4),
        "colon_per_1k": round(colon_cnt * scale, 4),
        "paren_per_1k": round(paren_cnt * scale, 4),
        "comma_per_sent": round(comma_per_sent, 4),
        "quote_per_1k": round(quote_cnt * scale, 4),
        "exclam_per_1k": round(exclam_cnt * scale, 4),
        "unusual_unicode_per_1k": round(unusual_uni_cnt * scale, 4),
        "prose_glyph_per_1k": round(prose_glyph_cnt * scale, 4),
        "banned_words_per_1k": round(len(banned_word_hits) * scale, 4),
        "banned_phrases_per_1k": round(banned_phrase_hits * scale, 4),
        "trailing_participle_per_1k": round(trailing_part_cnt * scale, 4),
        "triad_per_1k": round(triad_cnt * scale, 4),
        "opener_diversity": round(opener_diversity, 4),
        "throat_opener_ratio": round(throat_openers, 4),
        "conj_start_ratio": round(conj_start_ratio, 4),
        "adverb_ly_ratio": round(adverb_ly_ratio, 4),
        "passive_per_sent": round(passive_aux_ratio, 4),
        "_raw_em_dashes": em_dash_cnt,
        "_raw_unusual_unicode": unusual_uni_cnt,
        "_raw_prose_glyphs": prose_glyph_cnt,
        "_raw_banned_words": Counter(banned_word_hits).most_common(15),
        "_raw_banned_phrases": banned_phrase_hits,
        "_raw_trailing_participles": trailing_part_cnt,
        "_raw_triads": triad_cnt,
    }


FEATURE_KEYS = [
    "mean_sent_len", "std_sent_len", "cv_sent_len", "short_sent_ratio", "long_sent_ratio",
    "type_token_ratio", "avg_word_len", "long_word_ratio",
    "em_dash_per_1k", "en_dash_per_1k", "semicolon_per_1k", "colon_per_1k",
    "paren_per_1k", "comma_per_sent", "quote_per_1k", "exclam_per_1k",
    "unusual_unicode_per_1k", "prose_glyph_per_1k",
    "banned_words_per_1k", "banned_phrases_per_1k",
    "trailing_participle_per_1k", "triad_per_1k",
    "opener_diversity", "throat_opener_ratio", "conj_start_ratio",
    "adverb_ly_ratio", "passive_per_sent",
]
