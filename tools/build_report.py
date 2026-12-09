"""report/rapor.md -> report/rapor.docx -> report/rapor.pdf (LibreOffice).

Desteklenen Markdown alt kümesi: # / ## / ### başlıklar, paragraf, **kalın**, *italik*, `kod`, [metin](url),
- madde listesi, 1. numaralı liste, | tablo |, ![başlık](yol){width=15}, sayfa sonu için <!-- pagebreak -->.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "report" / "rapor.md"
DOCX = ROOT / "report" / "rapor.docx"
BLUE = RGBColor(0x1F, 0x4E, 0x79)

INLINE = re.compile(r"(\*\*.+?\*\*|\*.+?\*|`.+?`|\[.+?\]\(.+?\))")


def add_hyperlink(par, text, url):
    part = par.part
    r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                          is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), r_id)
    r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    c = OxmlElement("w:color"); c.set(qn("w:val"), "1F4E79"); rpr.append(c)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rpr.append(u)
    r.append(rpr); t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve"); r.append(t)
    h.append(r); par._p.append(h)


def add_inline(par, text, size=None, bold=False):
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = par.add_run(tok[2:-2]); run.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            run = par.add_run(tok[1:-1]); run.font.name = "Consolas"; run.font.size = Pt(8.5)
        elif tok.startswith("[") and "](" in tok:
            m = re.match(r"\[(.+?)\]\((.+?)\)", tok); add_hyperlink(par, m.group(1), m.group(2)); continue
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            run = par.add_run(tok[1:-1]); run.italic = True
        else:
            run = par.add_run(tok)
        if size:
            run.font.size = Pt(size)
        if bold:
            run.bold = True


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hex_color)
    tcPr.append(s)


def add_table(doc, rows):
    header, body = rows[0], [r for r in rows[2:]]
    t = doc.add_table(rows=1 + len(body), cols=len(header))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate([header] + body):
        for j, val in enumerate(row):
            cell = t.cell(i, j); cell.text = ""
            p = cell.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
            add_inline(p, val.strip(), size=8, bold=(i == 0))
            if i == 0:
                shade(cell, "DCE6F0")
    # sütun genişliği içerik uzunluğuyla orantılı (uzun açıklama sütunu geniş, kısa sayı sütunları dar)
    import re as _re
    plain = lambda v: _re.sub(r"\[(.*?)\]\(.*?\)|[*`]", lambda m: m.group(1) or "", v.strip())
    # ağırlık: sütundaki ortalama ve en uzun hücre uzunluğunun karışımı (uzun açıklama sütunları geniş olur)
    def _w(j):
        ls = [len(plain(r[j])) for r in [header] + body if j < len(r)]
        return min(0.5 * max(ls) + 0.5 * sum(ls) / len(ls), 90) + 4
    w = [_w(j) for j in range(len(header))]
    total = Cm(17.0)
    t.autofit = False
    tblPr = t._tbl.tblPr; lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    for j in range(len(header)):
        t.columns[j].width = int(total * w[j] / sum(w))
        for cell in t.columns[j].cells:
            cell.width = int(total * w[j] / sum(w))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def build():
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.0); sec.top_margin = sec.bottom_margin = Cm(1.5)
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(4); st.paragraph_format.line_spacing = 1.05
    for lvl, size in ((1, 15), (2, 12.5), (3, 11)):
        hs = doc.styles[f"Heading {lvl}"]; hs.font.size = Pt(size); hs.font.color.rgb = BLUE; hs.font.name = "Calibri"
        hs.paragraph_format.space_before = Pt(8 if lvl > 1 else 4); hs.paragraph_format.space_after = Pt(3)

    lines = SRC.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line:
            i += 1; continue
        if line.strip() == "<!-- pagebreak -->":
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE); i += 1; continue
        if line.startswith("<!--"):
            while not lines[i].rstrip().endswith("-->"):
                i += 1
            i += 1; continue
        m = re.match(r"^(#{1,3}) (.+)", line)
        if m:
            lvl = len(m.group(1))
            if lvl == 1 and i < 3:  # belge başlığı
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(m.group(2)); r.bold = True; r.font.size = Pt(17); r.font.color.rgb = BLUE
            else:
                doc.add_heading(m.group(2), level=min(lvl, 3))
            i += 1; continue
        m = re.match(r"^!\[(.*?)\]\((.+?)\)(\{width=([\d.]+)\})?", line)
        if m:
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0); p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str((SRC.parent / m.group(2)).resolve()), width=Cm(float(m.group(4) or 16)))
            cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(cap, m.group(1), size=8.5)
            for run in cap.runs:
                run.italic = True
            i += 1; continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c for c in lines[i].strip().strip("|").split("|")]); i += 1
            add_table(doc, rows); continue
        m = re.match(r"^(\s*)([-*]|\d+\.) (.+)", line)
        if m:
            style = "List Bullet" if m.group(2) in "-*" else "List Number"
            p = doc.add_paragraph(style=style); p.paragraph_format.space_after = Pt(1)
            add_inline(p, m.group(3)); i += 1; continue
        if line.startswith(">"):
            p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.6)
            add_inline(p, line.lstrip("> ").strip(), size=9.5); i += 1; continue
        # paragraf: ardışık düz satırları birleştir
        buf = [line]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|\s*[-*] |\s*\d+\. |>|<!--)", lines[i]):
            buf.append(lines[i].strip()); i += 1
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        text = " ".join(buf)
        if text.startswith("CENTER:"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER; text = text[7:].strip()
        add_inline(p, text)

    # alt bilgi: sayfa numarası
    fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run(); f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = "PAGE"
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "end")
    r._r.append(f1); r._r.append(it); r._r.append(f2); r.font.size = Pt(8)
    doc.core_properties.author = "Burak"
    doc.core_properties.title = "Bitki Hastalığı Sınıflandırma – Proje Raporu"
    doc.core_properties.comments = ""
    doc.save(DOCX)
    print("yazıldı:", DOCX)


def to_pdf():
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(DOCX.parent), str(DOCX)],
                   check=True, capture_output=True)
    pdf = DOCX.with_suffix(".pdf")
    print("yazıldı:", pdf)
    return pdf


if __name__ == "__main__":
    build()
    if "--no-pdf" not in sys.argv:
        to_pdf()
