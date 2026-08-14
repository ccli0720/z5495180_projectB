"""Build the English submission draft and Chinese companion draft as Word files."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FIGURES = ROOT / "results" / "figures"
APP = ROOT / "results" / "app"
TABLES = ROOT / "results" / "tables"

INK = RGBColor(31, 45, 61)
BLUE = RGBColor(46, 116, 181)
MUTED = RGBColor(92, 104, 116)
PALE = "F2F4F7"
MINT = "E7F5EF"
TABLE_WIDTH = 9360
TABLE_INDENT = 120


def set_run_font(run, name: str, size: float | None = None, *, bold=None,
                 italic=None, color: RGBColor | None = None, east_asia=None) -> None:
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.get_or_add_rFonts()
    run.font.name = name
    r_fonts.set(qn("w:ascii"), name)
    r_fonts.set(qn("w:hAnsi"), name)
    r_fonts.set(qn("w:eastAsia"), east_asia or name)
    if east_asia and east_asia != "Calibri":
        r_fonts.set(qn("w:hint"), "eastAsia")
        language = r_pr.find(qn("w:lang"))
        if language is None:
            language = OxmlElement("w:lang")
            r_pr.append(language)
        language.set(qn("w:eastAsia"), "zh-CN")
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths: list[int]) -> None:
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.first_child_found_in("w:tblW")
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.first_child_found_in("w:tblInd")
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(TABLE_INDENT))
    tbl_ind.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        for cell, width in zip(row.cells, widths, strict=True):
            tc_w = cell._tc.get_or_add_tcPr().first_child_found_in("w:tcW")
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    set_run_font(run, "Calibri", 9, color=MUTED)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    paragraph._p.append(fld)


def configure_document(doc: Document, language: str) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    body_font = "Calibri"
    east = "PingFang SC" if language == "zh" else "Calibri"
    normal = doc.styles["Normal"]
    normal.font.name = body_font
    normal._element.rPr.rFonts.set(qn("w:ascii"), body_font)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), body_font)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.08
    normal.paragraph_format.widow_control = True

    for style_name, size, before, after, color in (
        ("Heading 1", 16, 16, 8, BLUE),
        ("Heading 2", 13, 12, 6, BLUE),
        ("Heading 3", 11.5, 8, 4, INK),
    ):
        style = doc.styles[style_name]
        style.font.name = body_font
        style._element.rPr.rFonts.set(qn("w:ascii"), body_font)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), body_font)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), east)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    caption = doc.styles["Caption"]
    caption.font.name = body_font
    caption._element.rPr.rFonts.set(qn("w:ascii"), body_font)
    caption._element.rPr.rFonts.set(qn("w:hAnsi"), body_font)
    caption._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    caption.font.size = Pt(8.5)
    caption.font.italic = False
    caption.font.color.rgb = MUTED
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(8)
    caption.paragraph_format.line_spacing = 1.0

    header = section.header.paragraphs[0]
    header.text = "Lightrade | Investment Product Report" if language == "en" else "Lightrade｜投资产品研究报告中文稿"
    set_run_font(header.runs[0], body_font, 8.5, color=MUTED, east_asia=east)
    footer = section.footer.paragraphs[0]
    add_page_number(footer)


def add_cover(doc: Document, title: str, metadata: str, language: str) -> None:
    east = "PingFang SC" if language == "zh" else "Calibri"
    for _ in range(5):
        doc.add_paragraph()
    kicker = doc.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = kicker.add_run("FINTECH INVESTMENT PRODUCT REPORT" if language == "en" else "金融科技投资产品报告")
    set_run_font(r, "Calibri", 10, bold=True, color=BLUE, east_asia=east)
    kicker.paragraph_format.space_after = Pt(18)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    set_run_font(r, "Calibri", 27, bold=True, color=INK, east_asia=east)
    p.paragraph_format.space_after = Pt(14)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sub.add_run("Funds, sentiment and an investor-facing app" if language == "en" else "基金、新闻情绪与面向普通投资者的平台")
    set_run_font(sr, "Calibri", 14, color=MUTED, east_asia=east)
    sub.paragraph_format.space_after = Pt(30)
    mp = doc.add_paragraph()
    mp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    mr = mp.add_run(metadata)
    set_run_font(mr, "Calibri", 11, color=INK, east_asia=east)
    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    nr = note.add_run("Editable draft - verify interpretation in your own words before submission" if language == "en" else "可编辑草稿——提交前请用自己的理解逐段核对和改写")
    set_run_font(nr, "Calibri", 9.5, italic=True, color=MUTED, east_asia=east)
    doc.add_page_break()


def add_performance_table(doc: Document, language: str) -> None:
    with (TABLES / "performance_metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    caption_text = (
        "Table 1. Out-of-sample fund performance. Returns and volatility are annualised; drawdown is the maximum percentage decline from a running high-water mark. Equity and combined funds use 252 periods (4 Jan 2021-29 Dec 2023); crypto uses 365 (1 Jan 2021-31 Dec 2023). Risk-free rate and transaction costs are zero. Source: own calculations."
        if language == "en" else
        "表1：基金样本外表现。收益和波动均已年化，最大回撤为相对历史最高点的最深百分比跌幅。股票及混合基金使用252期（2021年1月4日至2023年12月29日），crypto使用365期（2021年1月1日至2023年12月31日）。无风险利率和交易成本均假设为0。来源：作者计算。"
    )
    cp = doc.add_paragraph(caption_text, style="Caption")
    cp.paragraph_format.keep_with_next = True
    headers = ["Fund", "Return", "Volatility", "Sharpe", "Max drawdown"] if language == "en" else ["基金", "收益", "波动", "Sharpe", "最大回撤"]
    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    widths = [3600, 1440, 1440, 1200, 1680]
    for i, value in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = value
        shade_cell(cell, MINT)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
        for run in cell.paragraphs[0].runs:
            set_run_font(run, "Calibri", 8, bold=True, color=INK, east_asia="PingFang SC" if language == "zh" else None)
    for item in rows:
        vals = [
            item["fund_name"],
            f"{100 * float(item['annualised_return']):.1f}%",
            f"{100 * float(item['annualised_volatility']):.1f}%",
            f"{float(item['sharpe_ratio']):.3f}",
            f"{100 * float(item['max_drawdown']):.1f}%",
        ]
        cells = table.add_row().cells
        for i, value in enumerate(vals):
            cells[i].text = value
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            for run in cells[i].paragraphs[0].runs:
                set_run_font(run, "Calibri", 7.6, color=INK, east_asia="PingFang SC" if language == "zh" else None)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    set_table_geometry(table, widths)
    doc.add_paragraph()


def add_fusion_table(doc: Document, language: str) -> None:
    with (TABLES / "fusion_comparison.csv").open(newline="", encoding="utf-8") as handle:
        source_rows = {row["metric"]: row for row in csv.DictReader(handle)}

    metric_specs = [
        ("annualised_return", "Annualised return", "年化收益", "percent"),
        ("annualised_volatility", "Annualised volatility", "年化波动率", "percent"),
        ("sharpe_ratio", "Sharpe ratio", "Sharpe ratio", "ratio"),
        ("max_drawdown", "Maximum drawdown", "最大回撤", "percent"),
        ("average_turnover", "Average turnover", "平均换手率", "percent"),
    ]
    caption_text = (
        "Table 2. Base versus sentiment-tilted Equity Risk Parity. The live comparison covers 4 Jan 2021-29 Dec 2023, assumes zero transaction costs, and uses the declared 25% tilt with a lagged 20-day VADER signal. Change equals sentiment fund minus base fund. Source: own calculations."
        if language == "en" else
        "表2：基础Equity Risk Parity与情绪倾斜基金比较。正式样本外比较期间为2021年1月4日至2023年12月29日，交易成本假设为0，并使用预先声明的25%倾斜及滞后20日VADER信号。变化等于情绪基金减基础基金。来源：作者计算。"
    )
    cp = doc.add_paragraph(caption_text, style="Caption")
    cp.paragraph_format.keep_with_next = True
    headers = (["Metric", "Base fund", "Sentiment fund", "Change"] if language == "en"
               else ["指标", "基础基金", "情绪基金", "变化"])
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    widths = [2880, 1920, 1920, 2640]
    east = "PingFang SC" if language == "zh" else None
    for i, value in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = value
        shade_cell(cell, MINT)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
        for run in cell.paragraphs[0].runs:
            set_run_font(run, "Calibri", 8, bold=True, color=INK, east_asia=east)

    for metric, en_label, zh_label, format_kind in metric_specs:
        item = source_rows[metric]
        base = float(item["base_value"])
        fused = float(item["fused_value"])
        difference = float(item["difference_fused_minus_base"])
        if format_kind == "percent":
            values = [f"{100 * base:.2f}%", f"{100 * fused:.2f}%", f"{100 * difference:+.2f} pp"]
        else:
            values = [f"{base:.3f}", f"{fused:.3f}", f"{difference:+.3f}"]
        cells = table.add_row().cells
        row_values = [en_label if language == "en" else zh_label, *values]
        for i, value in enumerate(row_values):
            cells[i].text = value
            cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            for run in cells[i].paragraphs[0].runs:
                set_run_font(run, "Calibri", 7.8, color=INK, east_asia=east)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    set_table_geometry(table, widths)
    doc.add_paragraph()


def add_figure(doc: Document, path: Path, caption: str, *, width=6.35, page_break=False) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    picture = p.add_run().add_picture(str(path), width=Inches(width))
    picture._inline.docPr.set("descr", caption)
    picture._inline.docPr.set("title", path.stem.replace("_", " "))
    cp = doc.add_paragraph(caption, style="Caption")
    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_app_figure(doc: Document, filename: str, caption: str, *, width=6.35, page_break=False) -> None:
    add_figure(doc, APP / filename, caption, width=width, page_break=page_break)


def force_chinese_font(doc: Document) -> None:
    """Use a broad Unicode font that Word and LibreOffice render consistently."""
    font = "Arial Unicode MS"

    def apply(paragraphs) -> None:
        for paragraph in paragraphs:
            for run in paragraph.runs:
                set_run_font(run, font, east_asia=font)

    apply(doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                apply(cell.paragraphs)
    for section in doc.sections:
        apply(section.header.paragraphs)
        apply(section.footer.paragraphs)


def parse_and_build(md_path: Path, out_path: Path, language: str) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    title = lines[0][2:].strip()
    metadata = lines[2].strip()
    doc = Document()
    configure_document(doc, language)
    add_cover(doc, title, metadata, language)

    appendix_started = False
    first_appendix_figure = False
    for raw in lines[3:]:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("## "):
            heading = line[3:]
            if ((language == "en" and heading.startswith("Appendix")) or
                    (language == "zh" and heading.startswith("附录"))):
                doc.add_page_break()
                appendix_started = True
                first_appendix_figure = True
            elif (language == "en" and heading == "References") or (language == "zh" and heading == "参考文献"):
                doc.add_page_break()
            doc.add_heading(heading, level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:], level=2)
        elif line == "[TABLE_PERFORMANCE]":
            add_performance_table(doc, language)
        elif line == "[TABLE_FUSION]":
            add_fusion_table(doc, language)
        elif line == "[FIGURE_APP_JOURNEY]":
            caption = (
                "Figure 1. Lightrade investor journey. The overview introduces the evidence and directs a beginner toward fund comparison; the full journey continues through fund details, allocation and market mood. Screenshot from the local Streamlit build."
                if language == "en" else
                "图1：Lightrade投资者旅程。首页先说明证据范围，并把初学者引导到基金比较；完整流程随后连接fact sheet、allocation和market mood。截图来自本地Streamlit版本。"
            )
            add_app_figure(doc, "app_01_overview.jpg", caption, width=5.35)
        elif line == "[FIGURE_APP_OVERVIEW]":
            add_app_figure(doc, "app_01_overview.jpg", "Figure B1. Start Here view." if language == "en" else "图B1：Start Here页面。")
        elif line == "[FIGURE_APP_COMPARE]":
            add_app_figure(doc, "app_02_compare_funds.jpg", "Figure B2. Choose a Fund view." if language == "en" else "图B2：Choose a Fund页面。")
        elif line == "[FIGURE_APP_ALLOCATE]":
            caption = (
                "Figure B3. Build My Plan with one fund. The selected fund receives a 100% weight, the plan remains valid, and the app still shows its underlying exposure."
                if language == "en" else
                "图B3：单基金Build My Plan页面。所选基金自动获得100%权重，计划保持有效，平台继续展示其底层风险暴露。"
            )
            add_app_figure(doc, "app_04_allocation_single_fund.png", caption, page_break=True)
        elif line == "[FIGURE_APP_SENTIMENT]":
            add_app_figure(doc, "app_05_sentiment.jpg", "Figure B4. Market Mood view." if language == "en" else "图B4：Market Mood页面。")
        elif line == "[FIGURE_BRIEFING]":
            caption = (
                "Figure 1. Market Mood Briefing. The implemented prototype pairs a historical mood date with one to three screened events, source links, matched-day moves and optional browser narration. It does not claim causation or predict returns."
                if language == "en" else
                "图1：Market Mood Briefing。已完成的原型把历史情绪日期与一至三条经过筛选的事件、原始链接、匹配日价格变化和可选浏览器语音连接；它不宣称因果关系，也不预测收益。"
            )
            add_app_figure(doc, "app_09_market_mood_briefing.png", caption, width=5.7)
        elif line == "[FIGURE_REWARDS]":
            caption = (
                "Figure 2. Responsible Rewards verified challenge. Each 20-point checkpoint requires an observed in-app action and a correct knowledge-check answer; only 100 points unlocks the illustrative 10% future subscription-fee discount."
                if language == "en" else
                "图2：Responsible Rewards双重验证challenge。每个20分checkpoint同时要求平台观察到实际操作并答对knowledge check；只有100分才解锁未来subscription fee的示范性10%折扣。"
            )
            add_app_figure(doc, "app_11_responsible_rewards_quiz.png", caption, width=5.7)
        elif line.startswith("[FIGURE:"):
            match = re.fullmatch(r"\[FIGURE:([^|]+)\|(.+)\]", line)
            if not match:
                raise ValueError(f"Malformed figure marker: {line}")
            filename, caption = match.groups()
            add_figure(doc, FIGURES / filename, caption,
                       page_break=appendix_started and not first_appendix_figure)
            first_appendix_figure = False
        else:
            p = doc.add_paragraph()
            p.paragraph_format.keep_together = False
            r = p.add_run(line)
            set_run_font(r, "Calibri", 10.5, color=INK, east_asia="PingFang SC" if language == "zh" else None)

    doc.core_properties.title = title
    doc.core_properties.subject = "Lightrade investment research report draft"
    doc.core_properties.author = "z5495180"
    doc.core_properties.keywords = "Lightrade, portfolio, sentiment, Streamlit"
    if language == "zh":
        force_chinese_font(doc)
    doc.save(out_path)


def main() -> None:
    parse_and_build(REPORT / "report_HD_draft_english.md",
                    REPORT / "report_HD_draft_english.docx", "en")
    print("Built the current HD-aligned English report draft.")


if __name__ == "__main__":
    main()
