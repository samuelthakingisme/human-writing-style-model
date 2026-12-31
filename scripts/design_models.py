#!/usr/bin/env python3
"""
Shared PyTorch Multi-Task Neural Architecture (DocDesignNet) for Document Design,
Typography, Layout Geometry, Colour Discipline, and Table Uniformity Scoring.
"""
import torch
import torch.nn as nn

ARCHETYPES = [
    "official_report",
    "academic_paper",
    "word_document",
    "consulting_deck",
    "style_manual",
]

SUBSCORE_NAMES = [
    "typography_score",      # 0..100: font size, leading, measure, hierarchy, font restraint
    "geometry_score",        # 0..100: margins, symmetry, whitespace, paper ratio, pacing
    "color_uniformity_score",# 0..100: black-on-white prose, monochrome tables, colour discipline
    "structure_table_score", # 0..100: booktabs tables (no vertical cages), headers/footers, zero em-dashes
]

DEFECT_NAMES = [
    "cramped_margins",         # L/R/T/B margin < 0.065 (reports/papers) or < 0.035 (decks)
    "bad_line_measure",        # mean_chars_per_line < 42 or > 96 in prose docs
    "bad_body_font_size",      # body < 8.5pt or > 13.5pt (prose) or < 10pt (slides)
    "poor_leading",            # leading_ratio < 1.12 or > 1.85
    "font_soup",               # distinct_font_families > 5
    "weak_hierarchy",          # h1_to_body_ratio < 1.18
    "multicolor_prose_bloat",  # chromatic_text_share > 0.14 or colored_table_header_flag == 1
    "boxed_grid_tables",       # vert_rule_per_page > 1.5 and booktabs_ratio < 0.65
    "overcrowded_layout",      # whitespace_ratio < 0.55 or (is_landscape and words_per_page > 180)
    "em_dash_violation",       # em_dash_per_1k_words > 0.05
]


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class DocDesignNet(nn.Module):
    """
    Multi-task Residual MLP trained on 1,000+ real documents + typography-manual
    anchors + synthetic layout-defect negatives.

    Outputs:
      - archetype_logits: [B, 5]   (official_report, academic_paper, word_document, consulting_deck, style_manual)
      - overall_score:    [B, 1]   (sigmoid -> 0..1, multiply by 100)
      - subscores:        [B, 4]   (sigmoid -> 0..1 for typography, geometry, color_uniformity, structure_table)
      - defect_logits:    [B, 10]  (BCEWithLogits for 10 concrete layout/styling defects)
      - monochrome_prob:  [B, 1]   (sigmoid -> P(adheres to black-on-white + monochrome-tables standard))
    """

    def __init__(self, in_dim: int, hidden_dim: int = 192, n_archetypes: int = 5, n_defects: int = 10, dropout: float = 0.18):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = ResBlock(hidden_dim, dropout=dropout)
        self.block2 = ResBlock(hidden_dim, dropout=dropout)
        self.head_archetype = nn.Linear(hidden_dim, n_archetypes)
        self.head_overall = nn.Linear(hidden_dim, 1)
        self.head_subscores = nn.Linear(hidden_dim, 4)
        self.head_defects = nn.Linear(hidden_dim, n_defects)
        self.head_monochrome = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        h = self.input_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        return {
            "archetype_logits": self.head_archetype(h),
            "overall_score": torch.sigmoid(self.head_overall(h)).squeeze(-1),
            "subscores": torch.sigmoid(self.head_subscores(h)),
            "defect_logits": self.head_defects(h),
            "monochrome_logit": self.head_monochrome(h).squeeze(-1),
        }
