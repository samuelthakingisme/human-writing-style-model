#!/usr/bin/env python3
"""
Domain-Independent Forensic Stylometry Preprocessing, HumanTrigramLM, and PyTorch StyleNet.

Projects text onto a pure forensic style skeleton (English function words, discourse
connectives, modals, hedging adverbs, -ly/-ing stylistic markers, Pangram AI lexicon,
and punctuation) while dropping all topic nouns, proper names, units, and numeric values.
This ensures the trained writing-style ensemble transfers cleanly to any subject domain.
"""

import math
import re
from collections import Counter

import torch.nn as nn

from pangram_rules import BANNED_WORD_SET

TOKEN_RE = re.compile(r"[a-z]+|[0-9]+|[.,;:!?()]")
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b", re.IGNORECASE)
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")

STYLE_VOCAB = {
    "the", "a", "an", "this", "that", "these", "those", "such", "each", "every", "both",
    "either", "neither", "all", "any", "some", "many", "much", "most", "more", "less",
    "few", "several", "other", "another", "same", "own", "no", "none",
    "i", "we", "you", "he", "she", "it", "they", "them", "us", "our", "its", "their",
    "who", "whom", "whose", "which", "what", "where", "when", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "can", "could", "may", "might", "must", "shall", "should",
    "will", "would", "need", "ought",
    "in", "on", "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from", "up",
    "down", "out", "off", "over", "under", "again", "within", "without", "across",
    "behind", "beyond", "among", "around", "near", "toward", "towards", "upon",
    "and", "but", "or", "nor", "for", "yet", "so", "although", "though", "while",
    "whereas", "because", "since", "unless", "until", "if", "whether", "than", "as",
    "however", "therefore", "thus", "hence", "consequently", "meanwhile", "instead",
    "nevertheless", "nonetheless", "otherwise", "indeed", "still", "rather", "even",
    "also", "too", "only", "just", "merely", "simply", "alone", "already", "often",
    "always", "never", "seldom", "rarely", "usually", "generally", "typically",
    "first", "second", "third", "fourth", "finally", "overall", "summary", "conclusion",
    "contrast", "comparison", "addition", "example", "instance", "particular", "fact",
    "important", "significant", "notable", "worth", "noting", "note", "clear", "clearly",
    "evident", "appears", "seems", "suggests", "indicates", "shows", "demonstrates",
    "reveals", "highlights", "reflects", "confirms", "proves", "remains", "becomes",
    "serves", "plays", "role", "key", "central", "main", "major", "primary", "core",
    "today", "evolving", "modern", "contemporary", "recent", "currently", "now", "here",
    "there", "not", "very", "quite", "almost", "nearly", "roughly", "about", "around",
    "least", "best", "well", "better", "far", "too", "enough", "especially", "particularly",
    "specifically", "broadly", "largely", "mostly", "partly", "fully", "directly",
    "indirectly", "simultaneously", "respectively", "accordingly", "similarly", "conversely",
    "unlike", "despite", "given", "provided", "assuming", "regarding", "concerning",
} | set(BANNED_WORD_SET)

SKELETON_TOK_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[\u2014\u2013\u2192\u2248\u2264\u2265.,;:!?()]")


def normalize_for_style(text: str) -> str:
    """Project text onto its domain-independent forensic style skeleton."""
    toks = SKELETON_TOK_RE.findall(text)
    out = []
    for tok in toks:
        low = tok.lower()
        if not tok[0].isalpha():
            out.append(tok)
        elif low in STYLE_VOCAB:
            out.append(low)
        elif low.endswith("ly") and len(low) >= 6:
            out.append("ADVLY_" + low[-4:])
        elif low.endswith("ing") and len(low) >= 6:
            out.append("PARTING")
        else:
            out.append("_")
    collapsed = []
    for t in out:
        if t == "_" and collapsed and collapsed[-1] == "_":
            continue
        collapsed.append(t)
    return " ".join(collapsed)


class HumanTrigramLM:
    """Interpolated Add-k Trigram Language Model trained on clean human Wikipedia + scholarly papers."""

    def __init__(self, vocab_max: int = 25000):
        self.vocab_max = vocab_max
        self.vocab = set()
        self.uni = Counter()
        self.bi = Counter()
        self.tri = Counter()
        self.bi_ctx = Counter()
        self.tri_ctx = Counter()
        self.total_tokens = 0

    def _tokenize(self, text: str) -> list:
        norm = YEAR_RE.sub(" year ", text)
        norm = NUM_RE.sub(" num ", norm)
        return TOKEN_RE.findall(norm.lower())

    def fit(self, texts: list):
        raw_counts = Counter()
        tokenized = []
        for t in texts:
            toks = self._tokenize(t)
            tokenized.append(toks)
            raw_counts.update(toks)
        self.vocab = {w for w, _ in raw_counts.most_common(self.vocab_max)}
        for toks in tokenized:
            mapped = ["<s>", "<s>"] + [w if w in self.vocab else "<unk>" for w in toks] + ["</s>"]
            self.total_tokens += len(mapped) - 2
            for i in range(2, len(mapped)):
                w0, w1, w2 = mapped[i - 2], mapped[i - 1], mapped[i]
                self.uni[w2] += 1
                self.bi[(w1, w2)] += 1
                self.tri[(w0, w1, w2)] += 1
        self.bi = Counter({k: v for k, v in self.bi.items() if v >= 3})
        self.tri = Counter({k: v for k, v in self.tri.items() if v >= 3})
        self.bi_ctx = Counter()
        for (w1, _), v in self.bi.items():
            self.bi_ctx[w1] += v
        self.tri_ctx = Counter()
        for (w0, w1, _), v in self.tri.items():
            self.tri_ctx[(w0, w1)] += v

    def cross_entropy(self, text: str) -> float:
        toks = self._tokenize(text)
        if len(toks) < 10:
            return 10.0
        mapped = ["<s>", "<s>"] + [w if w in self.vocab else "<unk>" for w in toks] + ["</s>"]
        V = len(self.vocab) + 2
        nll = 0.0
        n = 0
        for i in range(2, len(mapped)):
            w0, w1, w2 = mapped[i - 2], mapped[i - 1], mapped[i]
            p_uni = (self.uni.get(w2, 0) + 0.5) / (self.total_tokens + 0.5 * V)
            c_bi = self.bi_ctx.get(w1, 0)
            p_bi = (self.bi.get((w1, w2), 0) + 0.5 * p_uni) / (c_bi + 0.5) if c_bi > 0 else p_uni
            c_tri = self.tri_ctx.get((w0, w1), 0)
            p_tri = (self.tri.get((w0, w1, w2), 0) + 0.5 * p_bi) / (c_tri + 0.5) if c_tri > 0 else p_bi
            p = 0.55 * p_tri + 0.30 * p_bi + 0.15 * p_uni
            nll += -math.log2(max(p, 1e-12))
            n += 1
        return nll / max(n, 1)


class StyleNet(nn.Module):
    """Compact PyTorch Residual MLP fusing stylometric + Pangram + SVD style + LM features."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.block1 = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
        )
        self.head = nn.Sequential(
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        h = self.inp(x)
        h = h + self.block1(h)
        return self.head(h).squeeze(-1)
