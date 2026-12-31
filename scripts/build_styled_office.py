#!/usr/bin/env python3
"""
Generate publication-grade monochrome Word (.docx) reports and MBB-style 16:9
consulting slide decks (.pptx) adhering to the learned Document Design Model
priors (Butterick typography, Simon Fear monochrome booktabs tables, strict
#000000-on-#FFFFFF prose/tables, restrained colour strictly in charts, zero em dashes).

Supports JSON spec input or demo self-test (--demo-docx / --demo-pptx).
"""
import argparse
import json
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
import pptx
from pptx.dml.color import RGBColor as PptRGB
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptIn, Pt as PptPt


def _assert_no_em_dash(text: str, where: str = "document"):
    if "\u2014" in (text or ""):
        raise ValueError(f"Em dash (U+2014) detected in {where}. Replace with comma, colon, or sentence break.")


def _set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = tcBorders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            tcBorders.append(el)
        if spec is None:
            el.set(qn("w:val"), "none")
        else:
            val, sz, color = spec
            el.set(qn("w:val"), val)
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)


def _set_cell_shading(cell, hex_color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def build_monochrome_docx(spec: dict, out_path: Path):
    """Build a strict black-on-white Word report with monochrome booktabs tables."""
    doc = docx.Document()
    for sec in doc.sections:
        sec.page_width = Inches(8.27)   # A4 width
        sec.page_height = Inches(11.69) # A4 height
        sec.top_margin = Inches(0.95)
        sec.bottom_margin = Inches(0.95)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
        sec.different_first_page_header_footer = True
        hdr_text = spec.get("running_header", spec.get("title", "Analytical Report"))[:72]
        _assert_no_em_dash(hdr_text, "running_header")
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run(hdr_text)
        hr.font.name = "Liberation Sans"
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run(spec.get("running_footer", "Author's computation and synthesis"))
        fr.font.name = "Liberation Sans"
        fr.font.size = Pt(8.5)
        fr.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

    # Normal style: Butterick 10.5pt serif, 1.20x multiple (~138% visual leading), #000000
    normal = doc.styles["Normal"]
    normal.font.name = "Georgia"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.20
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.widow_control = True

    # Title block
    title = spec["title"]
    _assert_no_em_dash(title, "title")
    tp = doc.add_paragraph()
    tp.paragraph_format.space_after = Pt(4)
    tr = tp.add_run(title)
    tr.font.name = "Liberation Sans"
    tr.font.size = Pt(18)
    tr.font.bold = True
    tr.font.color.rgb = RGBColor(0, 0, 0)

    if spec.get("subtitle"):
        _assert_no_em_dash(spec["subtitle"], "subtitle")
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(8)
        sr = sp.add_run(spec["subtitle"])
        sr.font.name = "Georgia"
        sr.font.size = Pt(11.5)
        sr.font.italic = True
        sr.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    if spec.get("metadata"):
        _assert_no_em_dash(spec["metadata"], "metadata")
        mp = doc.add_paragraph()
        mp.paragraph_format.space_after = Pt(14)
        mr = mp.add_run(spec["metadata"])
        mr.font.name = "Liberation Sans"
        mr.font.size = Pt(9)
        mr.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    for block in spec.get("sections", []):
        h_text = block.get("heading", "")
        level = int(block.get("level", 1))
        if h_text:
            _assert_no_em_dash(h_text, f"heading:{h_text}")
            hp = doc.add_paragraph()
            hp.paragraph_format.space_before = Pt(16 if level == 1 else 12)
            hp.paragraph_format.space_after = Pt(5)
            hp.paragraph_format.keep_with_next = True
            hr = hp.add_run(h_text)
            hr.font.name = "Liberation Sans"
            hr.font.size = Pt(13.5 if level == 1 else 11.5)
            hr.font.bold = True
            hr.font.color.rgb = RGBColor(0, 0, 0)

        for para in block.get("paragraphs", []):
            _assert_no_em_dash(para, "paragraph")
            p = doc.add_paragraph()
            r = p.add_run(para)
            r.font.name = "Georgia"
            r.font.size = Pt(10.5)
            r.font.color.rgb = RGBColor(0, 0, 0)

        if block.get("table"):
            td = block["table"]
            if td.get("caption"):
                _assert_no_em_dash(td["caption"], "table_caption")
                cp = doc.add_paragraph()
                cp.paragraph_format.space_before = Pt(10)
                cp.paragraph_format.space_after = Pt(4)
                cp.paragraph_format.keep_with_next = True
                cr = cp.add_run(td["caption"])
                cr.font.name = "Liberation Sans"
                cr.font.size = Pt(9.5)
                cr.font.bold = True
                cr.font.color.rgb = RGBColor(0, 0, 0)

            headers = td["headers"]
            rows = td["rows"]
            tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = True

            # Header row: strict monochrome booktabs (1.5pt top, 0.75pt bottom, 0 vertical, #FFFFFF bg)
            hdr_row = tbl.rows[0]
            trPr = hdr_row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:tblHeader"))
            for c_idx, hval in enumerate(headers):
                _assert_no_em_dash(str(hval), "table_header")
                cell = hdr_row.cells[c_idx]
                _set_cell_shading(cell, "FFFFFF")
                _set_cell_borders(cell, top=("single", 12, "000000"), bottom=("single", 6, "000000"))
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(3)
                p.paragraph_format.space_after = Pt(3)
                r = p.add_run(str(hval))
                r.font.name = "Liberation Sans"
                r.font.size = Pt(9)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0, 0, 0)

            for r_idx, row_vals in enumerate(rows):
                row = tbl.rows[r_idx + 1]
                r_trPr = row._tr.get_or_add_trPr()
                r_trPr.append(OxmlElement("w:cantSplit"))
                is_last = (r_idx == len(rows) - 1)
                shade = "F6F6F6" if (r_idx % 2 == 1 and not is_last) else "FFFFFF"
                for c_idx, val in enumerate(row_vals):
                    sval = str(val)
                    _assert_no_em_dash(sval, "table_cell")
                    cell = row.cells[c_idx]
                    _set_cell_shading(cell, shade)
                    _set_cell_borders(cell, bottom=("single", 12, "000000") if is_last else None)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(2.5)
                    p.paragraph_format.space_after = Pt(2.5)
                    # Right-align numeric values
                    if c_idx > 0 and any(ch.isdigit() for ch in sval):
                        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    r = p.add_run(sval)
                    r.font.name = "Liberation Sans"
                    r.font.size = Pt(9)
                    r.font.color.rgb = RGBColor(0, 0, 0)

            if td.get("source"):
                _assert_no_em_dash(td["source"], "table_source")
                sp = doc.add_paragraph()
                sp.paragraph_format.space_before = Pt(3)
                sp.paragraph_format.space_after = Pt(10)
                sr = sp.add_run(td["source"])
                sr.font.name = "Liberation Sans"
                sr.font.size = Pt(8)
                sr.font.italic = True
                sr.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

        if block.get("image") and Path(block["image"]).exists():
            ip = doc.add_paragraph()
            ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
            ip.paragraph_format.space_before = Pt(8)
            ip.paragraph_format.space_after = Pt(3)
            ip.add_run().add_picture(str(block["image"]), width=Inches(5.8))
            if block.get("image_caption"):
                _assert_no_em_dash(block["image_caption"], "image_caption")
                cp = doc.add_paragraph()
                cp.paragraph_format.space_after = Pt(10)
                cr = cp.add_run(block["image_caption"])
                cr.font.name = "Liberation Sans"
                cr.font.size = Pt(8.5)
                cr.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def build_consulting_pptx(spec: dict, out_path: Path):
    """Build an MBB-style 16:9 consulting presentation with action titles, generous whitespace, and monochrome tables."""
    prs = pptx.Presentation()
    prs.slide_width = PptIn(13.333)
    prs.slide_height = PptIn(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Clean Title Slide
    s0 = prs.slides.add_slide(blank)
    tbox = s0.shapes.add_textbox(PptIn(0.8), PptIn(2.2), PptIn(11.7), PptIn(1.6))
    tf = tbox.text_frame
    tf.word_wrap = True
    _assert_no_em_dash(spec["title"], "deck_title")
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = spec["title"]
    r.font.name = "Liberation Sans"
    r.font.size = PptPt(34)
    r.font.bold = True
    r.font.color.rgb = PptRGB(0, 0, 0)

    if spec.get("subtitle"):
        _assert_no_em_dash(spec["subtitle"], "deck_subtitle")
        p2 = tf.add_paragraph()
        p2.space_before = PptPt(12)
        r2 = p2.add_run()
        r2.text = spec["subtitle"]
        r2.font.name = "Liberation Sans"
        r2.font.size = PptPt(16)
        r2.font.color.rgb = PptRGB(0x33, 0x33, 0x33)

    # Content slides
    slides_data = spec.get("slides", [])
    for idx, sd in enumerate(slides_data, start=2):
        slide = prs.slides.add_slide(blank)
        # Action title (top band, 20pt bold black, states the takeaway)
        at = sd["action_title"]
        _assert_no_em_dash(at, f"slide_{idx}_title")
        tb = slide.shapes.add_textbox(PptIn(0.6), PptIn(0.4), PptIn(12.1), PptIn(0.9))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = at
        r.font.name = "Liberation Sans"
        r.font.size = PptPt(20)
        r.font.bold = True
        r.font.color.rgb = PptRGB(0, 0, 0)

        # Crisp bullet takeaways (<= 95 words total)
        bullets = sd.get("bullets", [])
        if bullets:
            bb = slide.shapes.add_textbox(PptIn(0.6), PptIn(1.55), PptIn(12.0), PptIn(4.8))
            btf = bb.text_frame
            btf.word_wrap = True
            for bi, btxt in enumerate(bullets):
                _assert_no_em_dash(btxt, f"slide_{idx}_bullet_{bi}")
                bp = btf.paragraphs[0] if bi == 0 else btf.add_paragraph()
                bp.space_after = PptPt(12)
                br = bp.add_run()
                br.text = f"\u2022  {btxt}"
                br.font.name = "Liberation Sans"
                br.font.size = PptPt(14)
                br.font.color.rgb = PptRGB(0x11, 0x11, 0x11)

        # Source + slide number footer
        src_txt = sd.get("source", "Source: Author's computation.")
        _assert_no_em_dash(src_txt, f"slide_{idx}_source")
        fb = slide.shapes.add_textbox(PptIn(0.6), PptIn(6.85), PptIn(10.8), PptIn(0.35))
        fp = fb.text_frame.paragraphs[0]
        fr = fp.add_run()
        fr.text = src_txt
        fr.font.name = "Liberation Sans"
        fr.font.size = PptPt(8.5)
        fr.font.color.rgb = PptRGB(0x44, 0x44, 0x44)

        nb = slide.shapes.add_textbox(PptIn(12.0), PptIn(6.85), PptIn(0.75), PptIn(0.35))
        np_ = nb.text_frame.paragraphs[0]
        np_.alignment = PP_ALIGN.RIGHT
        nr = np_.add_run()
        nr.text = str(idx)
        nr.font.name = "Liberation Sans"
        nr.font.size = PptPt(9)
        nr.font.color.rgb = PptRGB(0x44, 0x44, 0x44)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Build publication-grade monochrome DOCX reports and 16:9 consulting PPTX decks.")
    ap.add_argument("--spec", type=str, help="JSON spec file path.")
    ap.add_argument("--docx", type=str, help="Output .docx path.")
    ap.add_argument("--pptx", type=str, help="Output .pptx path.")
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    if args.docx:
        out = build_monochrome_docx(spec, Path(args.docx))
        print(f"Built monochrome DOCX: {out}")
    if args.pptx:
        out = build_consulting_pptx(spec, Path(args.pptx))
        print(f"Built consulting PPTX: {out}")


if __name__ == "__main__":
    main()
