"""python-pptx helpers for the stakeholder deck (16:9, drawn on the blank layout)."""
from __future__ import annotations

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

NAVY = RGBColor(0x0F, 0x2A, 0x44)
ORANGE = RGBColor(0xF4, 0x72, 0x30)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
AQUA = RGBColor(0x00, 0xB8, 0x94)
INK = RGBColor(0x19, 0x19, 0x19)
GRAY = RGBColor(0x5F, 0x5F, 0x5F)
MUTED = RGBColor(0x9C, 0x9C, 0x9C)
LIGHT = RGBColor(0xF1, 0xF4, 0xF8)
ICE = RGBColor(0xCA, 0xDC, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x00, 0x8A, 0x17)
HEAD = "Cambria"
BODY = "Calibri"

W, H = 13.333, 7.5


class Deck:
    def __init__(self, footer: str):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.footer = footer
        self.n = 0

    # ------------------------------------------------------------- slides
    def slide(self, title=None, dark=False, notes=None):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.n += 1
        if dark:
            self.rect(s, 0, 0, W, H, NAVY, name="Background")
        if title:
            self.text(s, title, 0.6, 0.42, 12.1, 0.95, size=30, bold=True, font=HEAD,
                      color=WHITE if dark else NAVY, anchor="top", name="Title")
        if not dark:
            self.text(s, self.footer, 0.6, 7.0, 8, 0.3, size=10, color=MUTED, name="Footer")
            self.text(s, str(self.n), 12.13, 7.0, 0.6, 0.3, size=10, color=MUTED, align="right", name="Slide number")
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    # ------------------------------------------------------------- primitives
    @staticmethod
    def rect(s, x, y, w, h, fill, rounded=False, line=None, name=None, radius=0.08):
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                   Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        if line is None:
            shape.line.fill.background()
        else:
            shape.line.color.rgb = line
            shape.line.width = Pt(1)
        shape.shadow.inherit = False
        if rounded:
            shape.adjustments[0] = radius
        if name:
            shape.name = name
        return shape

    @staticmethod
    def circle(s, x, y, d, fill, label=None, size=14, color=WHITE, name=None):
        c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
        c.fill.solid(); c.fill.fore_color.rgb = fill
        c.line.fill.background(); c.shadow.inherit = False
        if label is not None:
            tf = c.text_frame
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(label)
            r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = color; r.font.name = BODY
        if name:
            c.name = name
        return c

    @staticmethod
    def text(s, content, x, y, w, h, size=16, bold=False, color=INK, font=BODY, align="left",
             anchor="top", italic=False, name=None, line_spacing=1.05, wrap=True):
        """content: str, or list of paragraphs; a paragraph is a str or a list of (text, {opts}) runs."""
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = wrap
        tf.margin_left = tf.margin_right = Inches(0.02)
        tf.margin_top = tf.margin_bottom = Inches(0.02)
        tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[anchor]
        paras = content if isinstance(content, list) else [content]
        for i, para in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
            p.line_spacing = line_spacing
            runs = para if isinstance(para, list) else [(para, {})]
            for txt, opts in runs:
                r = p.add_run(); r.text = txt
                r.font.name = opts.get("font", font)
                r.font.size = Pt(opts.get("size", size))
                r.font.bold = opts.get("bold", bold)
                r.font.italic = opts.get("italic", italic)
                r.font.color.rgb = opts.get("color", color)
            if isinstance(para, list) and para and para[0][1].get("space_after") is not None:
                p.space_after = Pt(para[0][1]["space_after"])
        if name:
            tb.name = name
        return tb

    @staticmethod
    def bullets(s, items, x, y, w, h, size=16, color=INK, space_after=8, name=None):
        """Bulleted list using real paragraph bullets (no literal bullet characters)."""
        from pptx.oxml.ns import qn
        from lxml import etree
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame; tf.word_wrap = True
        tf.margin_left = tf.margin_right = Inches(0.02)
        for i, item in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            runs = item if isinstance(item, list) else [(item, {})]
            for txt, opts in runs:
                r = p.add_run(); r.text = txt
                r.font.name = BODY; r.font.size = Pt(opts.get("size", size))
                r.font.bold = opts.get("bold", False); r.font.color.rgb = opts.get("color", color)
            p.space_after = Pt(space_after)
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Emu(Inches(0.28)))); pPr.set("indent", str(-Emu(Inches(0.24))))
            for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
                for el in pPr.findall(qn(tag)):
                    pPr.remove(el)
            buClr = etree.SubElement(pPr, qn("a:buClr"))
            clr = etree.SubElement(buClr, qn("a:srgbClr")); clr.set("val", "F47230")
            buFont = etree.SubElement(pPr, qn("a:buFont")); buFont.set("typeface", "Arial")
            bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
        if name:
            tb.name = name
        return tb

    @staticmethod
    def picture(s, path, x, y, w=None, h=None, name=None):
        """Place an image inside the box (x, y, w, h) keeping its aspect ratio, centred."""
        with Image.open(path) as im:
            iw, ih = im.size
        ratio = iw / ih
        if w and h:
            if w / h > ratio:
                pw, ph = h * ratio, h
            else:
                pw, ph = w, w / ratio
            px, py = x + (w - pw) / 2, y + (h - ph) / 2
        elif w:
            pw, ph, px, py = w, w / ratio, x, y
        else:
            pw, ph, px, py = h * ratio, h, x, y
        pic = s.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(pw), Inches(ph))
        if name:
            pic.name = name
        return pic

    # ------------------------------------------------------------- charts
    @staticmethod
    def bar_chart(s, categories, values, x, y, w, h, colors=None, number_format='0%', horizontal=True,
                  title=None, font_size=12, max_val=None, name=None, gap_width=60):
        data = CategoryChartData()
        data.categories = categories
        data.add_series("Series 1", values)
        ctype = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        gf = s.shapes.add_chart(ctype, Inches(x), Inches(y), Inches(w), Inches(h), data)
        chart = gf.chart
        chart.has_legend = False
        chart.font.size = Pt(font_size); chart.font.name = BODY; chart.font.color.rgb = GRAY
        if title:
            chart.has_title = True
            chart.chart_title.text_frame.text = title
            tp = chart.chart_title.text_frame.paragraphs[0]
            tp.runs[0].font.size = Pt(font_size + 1); tp.runs[0].font.bold = True; tp.runs[0].font.color.rgb = INK
        else:
            chart.has_title = False
        plot = chart.plots[0]
        plot.gap_width = gap_width
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = number_format; dl.number_format_is_linked = False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        dl.font.size = Pt(font_size); dl.font.color.rgb = INK
        ser = plot.series[0]
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = BLUE
        if colors:
            for i, c in enumerate(colors):
                pt = ser.points[i]
                pt.format.fill.solid(); pt.format.fill.fore_color.rgb = c
        va = chart.value_axis
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = RGBColor(0xE7, 0xE7, 0xE7)
        va.format.line.fill.background()
        va.tick_labels.number_format = number_format; va.tick_labels.number_format_is_linked = False
        va.tick_labels.font.size = Pt(font_size - 1)
        va.minimum_scale = 0
        if max_val:
            va.maximum_scale = max_val
        ca = chart.category_axis
        ca.format.line.color.rgb = RGBColor(0xC2, 0xC2, 0xC2)
        ca.tick_labels.font.size = Pt(font_size)
        ca.has_major_gridlines = False
        if horizontal:
            ca.reverse_order = True  # first category on top
            va.tick_label_position  # keep default
        if name:
            gf.name = name
        return chart

    @staticmethod
    def line_xy(s, series, x, y, w, h, x_title, y_title, font_size=12, name=None):
        """series: list of (name, xs, ys, RGBColor, dashed)."""
        data = XyChartData()
        for nm, xs, ys, _, _ in series:
            ser = data.add_series(nm)
            for a, b in zip(xs, ys):
                ser.add_data_point(a, b)
        gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(x), Inches(y),
                                Inches(w), Inches(h), data)
        chart = gf.chart
        chart.font.size = Pt(font_size); chart.font.name = BODY; chart.font.color.rgb = GRAY
        chart.has_legend = True
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(font_size)
        for (nm, xs, ys, color, dashed), ser in zip(series, chart.plots[0].series):
            ser.format.line.color.rgb = color
            ser.format.line.width = Pt(2.5 if not dashed else 1.5)
            if dashed:
                from pptx.enum.dml import MSO_LINE_DASH_STYLE
                ser.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
            ser.smooth = False
        for ax, title in ((chart.value_axis, y_title), (chart.category_axis, x_title)):
            ax.minimum_scale = 0; ax.maximum_scale = 1
            ax.major_unit = 0.2
            ax.tick_labels.number_format = '0%'; ax.tick_labels.number_format_is_linked = False
            ax.tick_labels.font.size = Pt(font_size - 1)
            ax.has_title = True
            ax.axis_title.text_frame.text = title
            r = ax.axis_title.text_frame.paragraphs[0].runs[0]
            r.font.size = Pt(font_size); r.font.bold = False; r.font.color.rgb = GRAY
            ax.has_major_gridlines = ax is chart.value_axis
            if ax.has_major_gridlines:
                ax.major_gridlines.format.line.color.rgb = RGBColor(0xE7, 0xE7, 0xE7)
            ax.format.line.color.rgb = RGBColor(0xC2, 0xC2, 0xC2)
        if name:
            gf.name = name
        return chart

    def table(self, s, header, rows, x, y, w, col_widths, font_size=12, row_h=0.36, name=None,
              highlight_rows=()):
        shape = s.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(w),
                                   Inches(row_h * (len(rows) + 1)))
        tbl = shape.table
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
        for r in range(len(rows) + 1):
            tbl.rows[r].height = Inches(row_h)
            for c in range(len(header)):
                cell = tbl.cell(r, c)
                val = header[c] if r == 0 else rows[r - 1][c]
                cell.text = ""
                p = cell.text_frame.paragraphs[0]
                run = p.add_run(); run.text = str(val)
                run.font.size = Pt(font_size); run.font.name = BODY
                run.font.bold = r == 0 or (r - 1) in highlight_rows
                run.font.color.rgb = WHITE if r == 0 else INK
                if c > 0:
                    p.alignment = PP_ALIGN.CENTER
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                if r == 0:
                    cell.fill.fore_color.rgb = NAVY
                elif (r - 1) in highlight_rows:
                    cell.fill.fore_color.rgb = RGBColor(0xFD, 0xEB, 0xE1)
                else:
                    cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
        if name:
            shape.name = name
        return tbl

    def save(self, path):
        self.prs.save(str(path))
