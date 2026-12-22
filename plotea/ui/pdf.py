"""An analysis report laid out as an A4 PDF, its text kept as text.

Laid out in pixels of 1/96 inch whatever the screen: Qt otherwise measures
in the screen's own points, 72 to the inch on a Mac and 96 on Windows, and
the same report would not break into the same pages.
"""
from __future__ import annotations

from PyQt6.QtCore import (
    QBuffer,
    QIODevice,
    QMarginsF,
    QRectF,
    QSizeF,
    Qt,
    QUrl,
)
from PyQt6.QtGui import (
    QAbstractTextDocumentLayout,
    QFont,
    QImage,
    QPageLayout,
    QPageSize,
    QPainter,
    QPalette,
    QPdfWriter,
    QTextCursor,
    QTextDocument,
    QTextFormat,
)

from ..i18n import tr

DPI = 96
PAGE = QSizeF(210 / 25.4 * DPI, 297 / 25.4 * DPI)
MARGIN = 17 / 25.4 * DPI


def _keep_titles(document: QTextDocument, height: float):
    """Send a title left alone at the foot of a page to the next one, with
    what it announces. Each move shifts what follows: looked at again until
    nothing moves."""
    layout = document.documentLayout()
    for _ in range(200):
        block = document.begin()
        while block.isValid():
            after = block.next()
            if block.blockFormat().headingLevel() and after.isValid():
                here = layout.blockBoundingRect(block)
                then = layout.blockBoundingRect(after)
                # the first line that follows, not only the start of it
                foot = then.top() + min(then.height(), 30)
                if int(here.top() // height) != int(foot // height) \
                        and here.top() % height > 1:
                    break
            block = after
        else:
            return
        shape = block.blockFormat()
        shape.setPageBreakPolicy(
            QTextFormat.PageBreakFlag.PageBreak_AlwaysBefore)
        shape.setTopMargin(0)
        QTextCursor(block).setBlockFormat(shape)


def pdf_bytes(report) -> bytes:
    """`report` (core.analysis_report.Report) as a PDF file's content."""
    document = QTextDocument()
    document.setDocumentMargin(0)
    font = QFont("Arial")
    font.setPixelSize(12)
    document.setDefaultFont(font)
    for name, png in report.images.items():
        document.addResource(QTextDocument.ResourceType.ImageResource,
                             QUrl(name), QImage.fromData(png))
    width, height = PAGE.width() - 2 * MARGIN, PAGE.height() - 2 * MARGIN
    document.setPageSize(QSizeF(width, height))
    document.setHtml(report.printable())
    _keep_titles(document, height)

    # in memory: the file is then written in one go, or not at all
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    writer = QPdfWriter(buffer)
    writer.setResolution(1200)
    writer.setPageLayout(QPageLayout(
        QPageSize(QPageSize.PageSizeId.A4), QPageLayout.Orientation.Portrait,
        QMarginsF(0, 0, 0, 0)))
    writer.setTitle(report.title)
    writer.setCreator("Plotea")
    painter = QPainter()
    if not painter.begin(writer):
        raise OSError(tr("Le PDF n'a pas pu être préparé."))
    try:
        painter.scale(writer.resolution() / DPI, writer.resolution() / DPI)
        pages = document.pageCount()
        for page in range(pages):
            if page:
                writer.newPage()
            painter.save()
            painter.translate(MARGIN, MARGIN - page * height)
            part = QRectF(0, page * height, width, height)
            painter.setClipRect(part)
            context = QAbstractTextDocumentLayout.PaintContext()
            context.clip = part
            # the document's colours, not those of a dark interface
            context.palette.setColor(QPalette.ColorRole.Text,
                                     Qt.GlobalColor.black)
            document.documentLayout().draw(painter, context)
            painter.restore()
            foot = QFont(font)
            foot.setPixelSize(9)
            painter.setFont(foot)
            painter.setPen(Qt.GlobalColor.darkGray)
            line = QRectF(MARGIN, PAGE.height() - MARGIN + 8, width, 14)
            painter.drawText(line, Qt.AlignmentFlag.AlignLeft, report.title)
            painter.drawText(line, Qt.AlignmentFlag.AlignRight,
                             f"{page + 1} / {pages}")
    finally:
        painter.end()
    return bytes(buffer.data())
