"""Small python-docx helpers for the final report."""
from __future__ import annotations

import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

INK = RGBColor(0x19, 0x19, 0x19)
INK2 = RGBColor(0x55, 0x55, 0x55)
ACCENT = RGBColor(0x1B, 0x64, 0xBE)
BODY_FONT = "Calibri"
HEAD_FONT = "Cambria"
TEXT_WIDTH_CM = 15.8          # A4 (21 cm) minus 2 x 2.54 cm margins, rounded down


class Report:
    def __init__(self):
        self.doc = Document()
        self._setup()
        self.fig_no = {}
        self.tab_no = {}
        self.eq_no = {}

    # ------------------------------------------------------------------ setup
    def _setup(self):
        d = self.doc
        sec = d.sections[0]
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.54)
        sec.top_margin = sec.bottom_margin = Cm(2.54)

        st = d.styles
        normal = st["Normal"]
        normal.font.name = BODY_FONT
        normal.font.size = Pt(11)
        normal.font.color.rgb = INK
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
        pf = normal.paragraph_format
        pf.space_after = Pt(6)
        pf.line_spacing = 1.15

        for name, size, before, after in [("Heading 1", 18, 0, 12), ("Heading 2", 14, 14, 6),
                                          ("Heading 3", 12, 10, 4)]:
            s = st[name]
            s.font.name = HEAD_FONT
            s.font.size = Pt(size)
            s.font.bold = True
            s.font.color.rgb = INK if name != "Heading 3" else ACCENT
            rfonts = s.element.rPr.find(qn("w:rFonts"))
            if rfonts is None:
                rfonts = OxmlElement("w:rFonts")
                s.element.rPr.append(rfonts)
            for att in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                rfonts.set(qn(att), HEAD_FONT)
            for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if rfonts.get(qn(att)) is not None:
                    del rfonts.attrib[qn(att)]
            s.paragraph_format.space_before = Pt(before)
            s.paragraph_format.space_after = Pt(after)
            s.paragraph_format.keep_with_next = True

        for name in ("List Bullet", "List Number", "List Bullet 2"):
            s = st[name]
            s.font.name = BODY_FONT
            s.font.size = Pt(11)
            s.paragraph_format.space_after = Pt(3)
            s.paragraph_format.line_spacing = 1.15

        cap = st["Caption"]
        cap.font.name = BODY_FONT
        cap.font.size = Pt(9.5)
        cap.font.italic = False
        cap.font.bold = False
        cap.font.color.rgb = INK2
        cap.paragraph_format.space_after = Pt(10)
        # Separate caption styles so Word can build a List of Figures and a List of Tables.
        from docx.enum.style import WD_STYLE_TYPE
        for name in ("Figure Caption", "Table Caption"):
            s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = cap
            s.quick_style = True

        # No page number on the cover page: the first page has its own (empty) footer.
        sec.different_first_page_header_footer = True
        self._footer_page_numbers(sec)

    def _footer_page_numbers(self, section):
        p = section.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        self._field(run, "PAGE")
        for r in p.runs:
            r.font.size = Pt(9)
            r.font.color.rgb = INK2

    @staticmethod
    def _field(run, instr: str):
        f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
        f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
        t = OxmlElement("w:t"); t.text = "1"
        f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
        for el in (f1, it, f2, t, f3):
            run._r.append(el)

    # ------------------------------------------------------------------ blocks
    def h1(self, text, page_break=True):
        if page_break and len(self.doc.paragraphs) > 0:
            self.page_break()
        return self.doc.add_heading(text, level=1)

    def h2(self, text):
        return self.doc.add_heading(text, level=2)

    def h3(self, text):
        return self.doc.add_heading(text, level=3)

    def page_break(self):
        p = self.doc.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)
        p.paragraph_format.space_after = Pt(0)

    def p(self, *parts, align="justify", style=None, size=None, space_after=None, keep_next=False):
        """Paragraph from strings; wrap text in **...** for bold and __...__ for italic segments."""
        para = self.doc.add_paragraph(style=style)
        if align == "justify":
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif align == "center":
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._runs(para, "".join(parts), size)
        if space_after is not None:
            para.paragraph_format.space_after = Pt(space_after)
        if keep_next:
            para.paragraph_format.keep_with_next = True
        return para

    def _runs(self, para, text, size=None):
        # very small markup: **bold**, __italic__
        import re
        tokens = re.split(r"(\*\*.+?\*\*|__.+?__)", text)
        for tok in tokens:
            if not tok:
                continue
            if tok.startswith("**") and tok.endswith("**"):
                r = para.add_run(tok[2:-2]); r.bold = True
            elif tok.startswith("__") and tok.endswith("__"):
                r = para.add_run(tok[2:-2]); r.italic = True
            else:
                r = para.add_run(tok)
            if size:
                r.font.size = Pt(size)

    def bullets(self, items, numbered=False):
        style = "List Number" if numbered else "List Bullet"
        for it in items:
            para = self.doc.add_paragraph(style=style)
            self._runs(para, it)
        return None

    def equation(self, text, key=None):
        """Centred equation with its number, e.g. (2.1), at the right margin."""
        from docx.enum.text import WD_TAB_ALIGNMENT
        n = self._next(self.eq_no, key or f"_eq{len(self.eq_no)}")
        para = self.doc.add_paragraph()
        pf = para.paragraph_format
        pf.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM / 2), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT)
        pf.space_after = Pt(6)
        para.add_run("\t")
        r = para.add_run(text)
        r.font.name = "Cambria Math"
        r.font.size = Pt(11)
        para.add_run(f"\t({n})")
        return n

    def eq_ref(self, key):
        return f"Equation ({self.eq_no[key]})"

    def code(self, text):
        for line in text.strip("\n").split("\n"):
            para = self.doc.add_paragraph()
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.line_spacing = 1.0
            para.paragraph_format.left_indent = Cm(0.4)
            r = para.add_run(line if line else " ")
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
            self._shade(para, "F3F5F8")
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)

    @staticmethod
    def _shade(para, hex_fill):
        pPr = para._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
        pPr.append(shd)

    def figure(self, path, key, caption, width_cm=15.5):
        n = self._next(self.fig_no, key)
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.paragraph_format.space_after = Pt(2)
        para.add_run().add_picture(str(path), width=Cm(width_cm))
        cap = self.doc.add_paragraph(style="Figure Caption")
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(f"Figure {n}. "); r.bold = True
        cap.add_run(caption)
        return n

    def fig_ref(self, key):
        return f"Figure {self.fig_no[key]}"

    def tab_ref(self, key):
        return f"Table {self.tab_no[key]}"

    def _next(self, store, key):
        chapter = self._chapter
        count = sum(1 for v in store.values() if v.startswith(f"{chapter}.")) + 1
        store[key] = f"{chapter}.{count}"
        return store[key]

    _chapter = 1

    def set_chapter(self, n):
        self._chapter = n

    def table(self, key, caption, header, rows, widths_cm=None, font_size=9, align=None, bold_rows=()):
        n = None
        if caption is not None:  # caption=None: an unnumbered table (e.g. on the cover page)
            n = self._next(self.tab_no, key)
            cap = self.doc.add_paragraph(style="Table Caption")
            cap.paragraph_format.keep_with_next = True
            cap.paragraph_format.space_after = Pt(4)
            r = cap.add_run(f"Table {n}. "); r.bold = True
            cap.add_run(caption)
        t = self.doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._table_borders(t)
        for i, h in enumerate(header):
            c = t.rows[0].cells[i]
            c.text = ""
            run = c.paragraphs[0].add_run(str(h)); run.bold = True; run.font.size = Pt(font_size)
            if align and align[i] == "r":      # headers line up with their column
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            elif align and align[i] == "c":
                c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            self._cell_shade(c, "E8F0FB")
        for ri, row in enumerate(rows):
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                para = cells[i].paragraphs[0]
                self._runs(para, str(v), size=font_size)
                if ri in bold_rows:
                    for rr in para.runs:
                        rr.bold = True
                if align and align[i] == "r":
                    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                elif align and align[i] == "c":
                    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for row in t.rows:
            for c in row.cells:
                for para in c.paragraphs:
                    para.paragraph_format.space_after = Pt(1)
                    para.paragraph_format.line_spacing = 1.0
        self._fix_widths(t, header, rows, widths_cm)
        # repeat header row on page breaks
        trPr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
        # rows never split; short tables (up to 15 rows) are kept on one page
        for ri, row in enumerate(t.rows):
            cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true")
            row._tr.get_or_add_trPr().append(cs)
            if len(t.rows) <= 16 and ri < len(t.rows) - 1:
                for c in row.cells:
                    for para in c.paragraphs:
                        para.paragraph_format.keep_with_next = True
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return n

    @staticmethod
    def _fix_widths(t, header, rows, widths_cm):
        """Fixed layout that never exceeds the text width. Without given widths, columns get
        space in proportion to their longest entry (header words count less, they wrap)."""
        if not widths_cm:
            def length(v):
                return min(max(len(str(v)), 4), 40)
            weights = [max([max(len(w) for w in str(h).split()) + 2 if str(h).split() else 4]
                           + [length(r[i]) for r in rows]) for i, h in enumerate(header)]
            widths_cm = [w / sum(weights) * TEXT_WIDTH_CM for w in weights]
        total = sum(widths_cm)
        if total > TEXT_WIDTH_CM:
            widths_cm = [w * TEXT_WIDTH_CM / total for w in widths_cm]
        tblPr = t._tbl.tblPr
        layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
        tblPr.append(layout)
        t.autofit = False
        grid = t._tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths_cm):
            gc.set(qn("w:w"), str(int(Cm(w).twips)))
        for row in t.rows:
            for i, w in enumerate(widths_cm):
                row.cells[i].width = Cm(w)

    @staticmethod
    def _cell_shade(cell, fill):
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
        tcPr.append(shd)

    @staticmethod
    def _table_borders(table):
        tbl = table._tbl
        tblPr = tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "4"); el.set(qn("w:space"), "0")
            el.set(qn("w:color"), "BFC7D5")
            borders.append(el)
        tblPr.append(borders)

    def toc(self, instr='TOC \\o "1-3" \\h \\z \\u',
            placeholder="Right-click and choose Update Field to build the table of contents."):
        para = self.doc.add_paragraph()
        run = para.add_run()
        f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
        f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
        t = OxmlElement("w:t"); t.text = placeholder
        f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
        for el in (f1, it, f2, t, f3):
            run._r.append(el)

    def list_of_figures(self):
        self.toc('TOC \\h \\z \\t "Figure Caption,1"', "Update fields to build the list of figures.")

    def list_of_tables(self):
        self.toc('TOC \\h \\z \\t "Table Caption,1"', "Update fields to build the list of tables.")

    def hyperlink(self, para, url, text=None):
        part = self.doc.part
        r_id = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                              is_external=True)
        hl = OxmlElement("w:hyperlink"); hl.set(qn("r:id"), r_id)
        new_run = OxmlElement("w:r")
        rPr = OxmlElement("w:rPr")
        color = OxmlElement("w:color"); color.set(qn("w:val"), "1B64BE"); rPr.append(color)
        u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rPr.append(u)
        new_run.append(rPr)
        t = OxmlElement("w:t"); t.text = text or url; t.set(qn("xml:space"), "preserve")
        new_run.append(t)
        hl.append(new_run)
        para._p.append(hl)
        return para

    _TOKEN = re.compile(r"\{(fig|tab|eq|fignum|tabnum):([\w-]+)\}")

    def _resolve_refs(self):
        """Replace {fig:key}, {tab:key}, {eq:key}, {fignum:key}, {tabnum:key} tokens (forward references allowed)."""
        def sub(m):
            kind, key = m.group(1), m.group(2)
            store = {"fig": self.fig_no, "tab": self.tab_no, "eq": self.eq_no}[kind[:3].rstrip("n")]
            if key not in store:
                raise KeyError(f"Unknown reference {m.group(0)}")
            if kind.endswith("num"):
                return store[key]
            if kind == "eq":
                return f"Equation ({store[key]})"
            return f"{'Figure' if kind == 'fig' else 'Table'} {store[key]}"

        paragraphs = list(self.doc.paragraphs)
        for t in self.doc.tables:
            for row in t.rows:
                for c in row.cells:
                    paragraphs += c.paragraphs
        for para in paragraphs:
            for run in para.runs:
                if "{" in run.text:
                    run.text = self._TOKEN.sub(sub, run.text)

    def save(self, path):
        self._resolve_refs()
        self.doc.save(str(path))
